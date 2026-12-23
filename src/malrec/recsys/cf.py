"""Population model learned from the sampled MAL lists.

Three signals, each computed on ratings centred by the rater's own mean (a
7 from someone who gives out 9s is a complaint, from someone who averages 5
it is praise):

  bias    b_i   how far above their own mean people rate item i
                (shrunk toward 0 when few people have rated it)
  knn           item-item similarity from real co-ratings: "people who rated
                j above their usual rated i above theirs too"
  mf            low-rank matrix factorisation of what is left after the bias

None of them needs the user to be in the training data. For any user - an
app user, or a sampled one held out for evaluation - `fold_in` derives their
position from their own ratings alone, which is what makes this useful for
someone with eleven ratings.
"""
from __future__ import annotations

import logging
import weakref
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

log = logging.getLogger(__name__)


@dataclass
class CFParams:
    min_item_raters: int = 15     # items rated by fewer are left to the content model
    bias_shrink: float = 10.0     # pseudo-raters pulling b_i toward 0
    sim_shrink: float = 25.0      # co-raters needed before a similarity is trusted
    knn_k: int = 60               # neighbours kept per item
    knn_shrink: float = 1.0       # damping in the kNN weighted average
    mf_rank: int = 32
    mf_reg: float = 8.0
    mf_iters: int = 12


# per model, its id -> position maps as lookup arrays (positions())
_luts: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def positions(model, attr: str, ids) -> np.ndarray:
    """`getattr(model, attr).get(x, -1)` for each id, through a lookup array
    built once per model and map - the same int64 positions as the dict
    lookup per id, without it."""
    per = _luts.setdefault(model, {})
    mapping = getattr(model, attr)
    hit = per.get(attr)
    if hit is None or hit[1] is not mapping:
        keys = np.fromiter(mapping.keys(), dtype=np.int64, count=len(mapping))
        lut = np.full(int(keys.max()) + 1 if len(keys) else 0, -1, dtype=np.int64)
        lut[keys] = np.fromiter(mapping.values(), dtype=np.int64, count=len(mapping))
        per[attr] = hit = (lut, mapping)
    lut = hit[0]
    a = np.asarray(ids, dtype=np.int64).reshape(-1)
    out = np.full(len(a), -1, dtype=np.int64)
    ok = (a >= 0) & (a < len(lut))
    out[ok] = lut[a[ok]]
    return out


def _pairs(user_ids: np.ndarray, item_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each (user, item) once, by user and item: as one integer a pair, a
    third of the memory of np.unique on rows."""
    span = int(item_ids.max(initial=0)) + 1
    key = np.unique(user_ids.astype(np.int64) * span + item_ids)
    return key // span, key % span


class PopulationModel:
    def __init__(self, params: CFParams | None = None):
        self.p = params or CFParams()
        self.items: np.ndarray = np.zeros(0, dtype=np.int64)   # index -> mal_id
        self.index: dict[int, int] = {}
        self.bias: np.ndarray = np.zeros(0)
        self.n_raters: np.ndarray = np.zeros(0, dtype=np.int64)
        self.sim: sp.csr_matrix | None = None                  # items x items, top-K
        self.occ: sp.csr_matrix | None = None                  # list co-occurrence, top-K
        self.V: np.ndarray = np.zeros((0, 0))                  # item factors
        self.ease: sp.csc_matrix | None = None                 # EASE weights, top-K per item
        self.ease_index: dict[int, int] = {}

    # ------------------------------------------------------------------ fit --

    def fit(self, user_ids: np.ndarray, item_ids: np.ndarray, scores: np.ndarray
            ) -> PopulationModel:
        p = self.p
        # keep items with enough raters to say anything
        uniq, counts = np.unique(item_ids, return_counts=True)
        keep = uniq[counts >= p.min_item_raters]
        mask = np.isin(item_ids, keep)
        u_raw, i_raw, r = user_ids[mask], item_ids[mask], scores[mask].astype(np.float64)
        self.items = keep
        self.index = {int(m): k for k, m in enumerate(keep)}
        u_uniq, u = np.unique(u_raw, return_inverse=True)
        i = np.searchsorted(keep, i_raw)
        n_u, n_i = len(u_uniq), len(keep)

        mu = np.bincount(u, weights=r, minlength=n_u) / np.maximum(np.bincount(u, minlength=n_u), 1)
        c = r - mu[u]
        self.n_raters = np.bincount(i, minlength=n_i)
        self.bias = np.bincount(i, weights=c, minlength=n_i) / (self.n_raters + p.bias_shrink)
        e = c - self.bias[i]

        E = sp.csr_matrix((e, (u, i)), shape=(n_u, n_i))
        self.sim = self._similarity(E, sp.csr_matrix((np.ones_like(e), (u, i)), shape=(n_u, n_i)))
        self.V = self._als(E, n_u, n_i)
        log.info("population model: %d users, %d items, %d ratings", n_u, n_i, len(r))
        return self

    def fit_occurrence(self, user_ids: np.ndarray, item_ids: np.ndarray) -> PopulationModel:
        """Which anime share *lists*, regardless of score.

        The rating signals answer "how much would they like it, given they
        watch it". They cannot answer "would they ever pick it up": a 1970s
        classic watched only by devotees has a glowing conditional rating, so
        ranking by it alone hands every newcomer the same list of devotee
        favourites. Co-occurrence of list entries - including plan-to-watch,
        dropped and unscored ones - measures whether a title sits in this
        user's viewing neighbourhood at all.
        """
        mask = np.isin(item_ids, self.items)
        us, ms = _pairs(user_ids[mask], item_ids[mask])
        u_uniq, u = np.unique(us, return_inverse=True)
        i = np.searchsorted(self.items, ms)
        del us, ms
        B = sp.csr_matrix((np.ones(len(u)), (u, i)), shape=(len(u_uniq), len(self.items)))
        self.occ = self._similarity(B, B)
        log.info("co-occurrence model: %d users, %d list entries", len(u_uniq), len(u))
        return self

    def fit_ease(self, user_ids: np.ndarray, item_ids: np.ndarray, min_users: int = 50,
                 lam: float = 400.0, top_k: int = 100, max_items: int = 16_000
                 ) -> PopulationModel:
        """EASE (Steck, WWW 2019) on list membership: B = I - P / diag(P) with
        P = (X'X + lam I)^-1, so a user's score for j is sum_i x_i B_ij. A
        closed-form item-item model and one of the strongest "what will they
        watch" baselines; used as a second relevance signal. Each item keeps
        only its `top_k` strongest incoming weights (dense B would be ~360 MB).
        """
        us, ms = _pairs(user_ids, item_ids)
        items, counts = np.unique(ms, return_counts=True)
        keep = items[counts >= min_users]
        if len(keep) > max_items:
            # the dense matrices grow with the square of this: the most-listed
            # `max_items` keep it near 1 GB each (float32) on a larger sample
            keep = np.sort(items[np.argsort(-counts, kind="stable")[:max_items]])
        m = np.isin(ms, keep)
        u = np.unique(us[m], return_inverse=True)[1]
        i = np.searchsorted(keep, ms[m])
        del us, ms, m
        X = sp.csr_matrix((np.ones(len(u), dtype=np.float32), (u, i)),
                          shape=(u.max() + 1, len(keep)))
        del u, i
        # Memory: each dense matrix is items^2 floats, so the Gram matrix is
        # inverted and turned into B in place, the top-K selection runs in
        # column blocks, and all of it is
        # float32 - plenty for a ridge-regularised inverse (lam = 400), half
        # the memory of float64.
        # X'X straight into a dense matrix, a block of columns at a time: as a
        # sparse product it held ~90M nonzeros on 3.5k users (3.5 GB peak).
        # The entries are co-occurrence counts, exact in float32.
        Xc, XT = X.tocsc(), X.T.tocsr()
        del X
        nk = len(keep)
        G = np.empty((nk, nk), dtype=np.float32, order="F")     # LAPACK's order: no copy
        for c0 in range(0, nk, 1024):
            G[:, c0:c0 + 1024] = XT @ Xc[:, c0:c0 + 1024].toarray()
        del Xc, XT
        G[np.diag_indices_from(G)] += lam
        # scipy's LAPACK inverse stays in float32 and, given a matrix in
        # Fortran order, works in its own memory (in C order it took three
        # copies: 1.5 GB more at 11,000 items);
        # numpy.linalg.inv computes float32 in float64 with extra copies (+3 GB
        # on 10k items, experiments/prof_popmem.py)
        from scipy.linalg import inv
        P = inv(G, overwrite_a=True, check_finite=False)
        del G
        d = np.diag(P).copy()
        P /= -d                          # B = -P / diag(P), column-wise
        P[np.diag_indices_from(P)] = 0.0
        n = P.shape[1]
        k = min(top_k, len(keep) - 1)
        rows_l, cols_l, vals_l = [], [], []
        for c0 in range(0, n, 1024):
            blk = P[:, c0:c0 + 1024]
            r = np.argpartition(-np.abs(blk), k, axis=0)[:k]
            cc = np.broadcast_to(np.arange(blk.shape[1]), r.shape)
            rows_l.append(r.ravel()); cols_l.append((cc + c0).ravel())
            vals_l.append(blk[r, cc].astype(np.float32).ravel())
        self.ease = sp.csc_matrix((np.concatenate(vals_l),
                                   (np.concatenate(rows_l), np.concatenate(cols_l))),
                                  shape=(n, n))
        del P
        self.ease_index = {int(x): n for n, x in enumerate(keep)}
        log.info("EASE: %d items, top-%d weights kept", len(keep), k)
        return self

    def fitted_sim(self) -> sp.csr_matrix:
        """The item-item similarity; only a fitted model has one."""
        if self.sim is None:
            raise RuntimeError("the population model has not been fitted")
        return self.sim

    def _similarity(self, E: sp.csr_matrix, B: sp.csr_matrix) -> sp.csr_matrix:
        """Shrunk cosine over co-raters, top-K per item, computed in blocks so
        the full items x items matrix is never materialised; the blocks on
        config.train_workers processes (recsys/parallel.py), joined in order."""
        from . import parallel
        p = self.p
        Ec, Bc = E.tocsc(), B.tocsc()
        norms = np.sqrt(np.asarray(Ec.multiply(Ec).sum(axis=0)).ravel()) + 1e-9
        n = Ec.indptr.size - 1            # columns of the CSC copy = items
        rows, cols, vals = [], [], []
        for r, c, v in parallel.run(_similarity_block, list(range(0, n, 512)),
                                    (Ec, Bc, norms, n, p.sim_shrink, p.knn_k)):
            rows.extend(r)
            cols.extend(c)
            vals.extend(v)
        return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))

    def _als(self, E: sp.csr_matrix, n_u: int, n_i: int) -> np.ndarray:
        """Alternating least squares on the bias-free residuals."""
        p = self.p
        # Each item's starting factors come from its own id, so a refit with
        # a few more users starts from the same place. (U needs no start: the
        # first sweep solves it from V.)
        U = np.zeros((n_u, p.mf_rank))
        V = np.stack([np.random.default_rng([0, int(m)]).normal(0, 0.1, p.mf_rank)
                      for m in self.items]) if n_i else np.zeros((0, p.mf_rank))
        Ecsr, Ecsc = E.tocsr(), E.tocsc()
        eye = p.mf_reg * np.eye(p.mf_rank)
        from . import parallel
        # each half-sweep's rows are independent: in spans, on
        # config.train_workers processes (recsys/parallel.py), the same solves
        for _ in range(p.mf_iters):
            U = _als_sweep(Ecsr, V, U, eye, parallel)
            V = _als_sweep(Ecsc, U, V, eye, parallel)
        return V

    # -------------------------------------------------------------- fold-in --

    def fold_in(self, ratings: dict[int, float], weights: dict[int, float] | None = None,
                listed: dict[int, float] | None = None) -> FoldIn:
        """Place a user who was never in the training data, from their ratings.
        `listed` is every entry on their list (any status) with its weight,
        for the co-occurrence relevance signal; defaults to the rated ones."""
        weights = weights or {}
        listed = listed if listed is not None else {m: weights.get(m, 1.0) for m in ratings}
        lid = [m for m in listed if m in self.index]
        L = np.array([self.index[m] for m in lid], dtype=np.int64)
        lw = np.array([listed[m] for m in lid], dtype=np.float64)
        ids = [m for m in ratings if m in self.index]
        all_w = np.array([weights.get(m, 1.0) for m in ratings])
        all_r = np.array([ratings[m] for m in ratings], dtype=np.float64)
        mu = float((all_w * all_r).sum() / max(all_w.sum(), 1e-9)) if len(all_r) else 7.0
        if not ids:
            return FoldIn(self, mu, np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0), None,
                          L, lw)
        J = np.array([self.index[m] for m in ids])
        w = np.array([weights.get(m, 1.0) for m in ids])
        d = np.array([ratings[m] for m in ids]) - mu - self.bias[J]
        Vj = self.V[J]
        pvec = np.linalg.solve((Vj.T * w) @ Vj + self.p.mf_reg * np.eye(self.p.mf_rank),
                               (Vj.T * w) @ d)
        return FoldIn(self, mu, J, d, w, pvec, L, lw)


@dataclass
class FoldIn:
    model: PopulationModel
    mu: float
    J: np.ndarray            # rated item indices known to the model
    d: np.ndarray            # their bias-free deviations
    w: np.ndarray            # their weights (recency)
    pvec: np.ndarray | None  # latent position
    L: np.ndarray | None = None     # every listed item index known to the model
    lw: np.ndarray | None = None    # their weights

    def signals(self, mal_ids: list[int]) -> dict[str, np.ndarray]:
        """Per-item bias, kNN deviation, MF deviation and kNN support for the
        requested items; zeros for items the population model does not know."""
        m = self.model
        n = len(mal_ids)
        idx = positions(m, "index", mal_ids)
        known = idx >= 0
        out = {k: np.zeros(n) for k in ("bias", "knn", "mf", "support", "known", "rel")}
        out["known"] = known.astype(float)
        if not known.any():
            return out
        ki = idx[known]
        out["bias"][known] = m.bias[ki]
        out["support"][known] = np.log1p(m.n_raters[ki])
        if len(self.J):
            S = m.fitted_sim()[ki][:, self.J]                       # candidates x rated
            num = S @ (self.w * self.d)
            den = np.abs(S) @ self.w
            out["knn"][known] = num / (den + m.p.knn_shrink)
            if self.pvec is not None:
                out["mf"][known] = m.V[ki] @ self.pvec
        if m.occ is not None and self.L is not None and self.lw is not None and len(self.L):
            # weighted mean co-occurrence with the user's list
            out["rel"][known] = (m.occ[ki][:, self.L] @ self.lw) / max(self.lw.sum(), 1e-9)
        return out

    def evidence(self, mal_ids: list[int]) -> np.ndarray:
        """How much of the user's own rating history speaks to each item:
        the recency-weighted similarity mass of their rated neighbours (the
        kNN denominator). 0 means the population prediction for it rests on
        other people's opinions alone - item bias and consensus, which for
        titles watched mostly by devotees is optimistic."""
        m = self.model
        out = np.zeros(len(mal_ids))
        if not len(self.J):
            return out
        idx = positions(m, "index", mal_ids)
        known = idx >= 0
        if known.any():
            out[known] = np.abs(m.fitted_sim()[idx[known]][:, self.J]) @ self.w
        return out

    def ease_scores(self, mal_ids: list[int]) -> np.ndarray | None:
        """EASE score of each item for this user's list (NaN if not modelled);
        None when the population model has no EASE part."""
        m = self.model
        E, idx = getattr(m, "ease", None), getattr(m, "ease_index", {})
        if E is None or self.L is None or self.lw is None:
            return None
        x = np.zeros(E.shape[0], dtype=np.float32)
        for j, w in zip(self.L.tolist(), self.lw.tolist()):
            k = idx.get(int(m.items[j]))
            if k is not None:
                x[k] = max(w, 0.0)
        s = E.T @ x
        out = np.full(len(mal_ids), np.nan)
        k = positions(m, "ease_index", mal_ids)
        ok = k >= 0
        out[ok] = s[k[ok]]
        return out


ALS_SPAN = 1024        # rows a worker solves at a time


def _als_sweep(M, F: np.ndarray, cur: np.ndarray, eye: np.ndarray, parallel) -> np.ndarray:
    """One half-sweep of PopulationModel._als: every row of `M` (CSR rows, or
    CSC columns) solved against the other side's factors `F`; a row without
    entries keeps its value in `cur`."""
    n = M.indptr.size - 1
    spans = [(a, min(a + ALS_SPAN, n)) for a in range(0, n, ALS_SPAN)]
    parts = parallel.run(_als_rows, spans, (M, F, cur, eye))
    return np.vstack(parts) if parts else cur.copy()


def _als_rows(state, span: tuple[int, int]) -> np.ndarray:
    M, F, cur, eye = state
    a0, a1 = span
    out = cur[a0:a1].copy()
    for k, row in enumerate(range(a0, a1)):
        a, b = M.indptr[row], M.indptr[row + 1]
        if a == b:
            continue
        Fj = F[M.indices[a:b]]
        out[k] = np.linalg.solve(Fj.T @ Fj + eye, Fj.T @ M.data[a:b])
    return out


def _similarity_block(state, start: int) -> tuple[list, list, list]:
    """PopulationModel._similarity for the items start .. start + 512."""
    Ec, Bc, norms, n, shrink, knn_k = state
    stop = min(start + 512, n)
    dot = (Ec[:, start:stop].T @ Ec).toarray()
    co = (Bc[:, start:stop].T @ Bc).toarray()
    s = dot / np.outer(norms[start:stop], norms) * (co / (co + shrink))
    s[np.arange(stop - start), np.arange(start, stop)] = 0.0   # no self-similarity
    k = min(knn_k, n - 1)
    top = np.argpartition(-s, k, axis=1)[:, :k]
    rows, cols, vals = [], [], []
    for r_off, idx in enumerate(top):
        v = s[r_off, idx]
        good = v > 0
        rows.extend([start + r_off] * int(good.sum()))
        cols.extend(idx[good].tolist())
        vals.extend(v[good].tolist())
    return rows, cols, vals


def knn_contributors(fold: FoldIn, mal_id: int, top: int = 3) -> list[tuple[int, float]]:
    """Which of the user's rated anime pushed this one up, via co-ratings.

    The kNN deviation is a weighted sum over the user's rated neighbours of
    the item; each term is that neighbour's contribution. Returned as
    (rated mal_id, contribution), positive contributions only - these are
    the honest "because you rated X" reasons.
    """
    m = fold.model
    i = m.index.get(mal_id)
    if i is None or not len(fold.J):
        return []
    sim = m.fitted_sim()
    a, b = sim.indptr[i], sim.indptr[i + 1]
    sims = dict(zip(sim.indices[a:b].tolist(), sim.data[a:b].tolist()))
    # the item's neighbours looked up among the rated, not every rated title
    # tested against its neighbours (2,500 per call on a long list, 1,400
    # calls a rebuild); ordered as the stable sort of the rated in list order
    # ordered them
    by_j = _rated_by_index(fold)
    terms = [(int(m.items[j]), sims[j] * w * d, pos)
             for j in sims for pos, w, d in by_j.get(j, ())]
    terms = [t for t in terms if t[1] > 0]
    terms.sort(key=lambda t: (-t[1], t[2]))
    return [(mid, v) for mid, v, _ in terms[:top]]


def _rated_by_index(fold: FoldIn) -> dict[int, list[tuple[int, float, float]]]:
    """The fold's rated items by model index: (position in J, weight,
    deviation), built once per fold."""
    hit = fold.__dict__.get("_by_j")
    if hit is None:
        hit = {}
        for pos, (j, w, d) in enumerate(zip(fold.J.tolist(), fold.w.tolist(), fold.d.tolist())):
            hit.setdefault(j, []).append((pos, w, d))
        fold.__dict__["_by_j"] = hit
    return hit
