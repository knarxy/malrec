"""Relevance from what people liked instead of what they listed (2026-11-06).

The order key's relevance - "is this title in the user's world" - is
co-occurrence and EASE on list membership: every entry counts, dropped and
plan-to-watch included, so it says what people pick up, not what they
like. What the tabs are for, and what the benchmark counts, is titles the
user goes on to watch *and* like. EASE fitted on liked entries only (rated
at least the rater's own mean), and fed the user's liked titles, models
that directly: "people who loved what you loved also loved this".

Arms per tab (same users, pool and rerank as production, exp_core.relist):
  prod       as served
  hand       the hand key without learned order or long-memory mix
  hand-L     the hand key with relevance from liked-EASE (in place of
             co-occurrence + EASE on membership)
  hand-LM    the hand key with relevance half membership, half liked-EASE
  L          liked-EASE alone
  predL<b>   z(predicted score) + b * z(liked-EASE)
  hand-G     the hand key with relevance from the community's recommendation
             graph (MAL and AniList "if you liked X": log(1 + votes) summed
             over the user's liked titles)
  hand-MG    half membership relevance, half the graph
  G, predG2  the graph alone; z(predicted) + 2 * z(graph)

  python -m experiments.exp_liked [--users 150] [--lam 400]
"""
from __future__ import annotations

import argparse
import datetime as dt
import pickle
import time

import numpy as np
import scipy.sparse as sp

from experiments import bench
from experiments.exp_core import metrics, relist, table, z
from malrec import rank
from malrec.db import query
from malrec.recsys import ltr, popularity
from malrec.recsys import pool as discovery_pool
from malrec.recsys.hybrid import split_user
from malrec.surfaces import SPECS

CFG = bench.CFG


def fit_liked_ease(entries, users, lam: float, min_users: int = 50, max_items: int = 12_000,
                   top_k: int = 100) -> tuple[sp.csc_matrix, dict[int, int]]:
    """EASE (Steck 2019) on the liked entries of `users`: rated at least the
    rater's own mean. Top-`top_k` weights per item kept, as cf.fit_ease."""
    u, m, sc = entries.columns(users)
    u, m, sc = u.astype(np.int64), m.astype(np.int64), sc.astype(np.float64)
    rated = sc > 0
    _, inv = np.unique(u[rated], return_inverse=True)
    mean = np.bincount(inv, weights=sc[rated]) / np.bincount(inv)
    liked = np.zeros(len(u), dtype=bool)
    liked[np.nonzero(rated)[0]] = sc[rated] >= mean[inv]
    pairs = np.unique(np.column_stack([u[liked], m[liked]]), axis=0)
    items, counts = np.unique(pairs[:, 1], return_counts=True)
    keep = items[counts >= min_users]
    if len(keep) > max_items:
        keep = np.sort(items[np.argsort(-counts, kind="stable")[:max_items]])
    sel = np.isin(pairs[:, 1], keep)
    ui = np.unique(pairs[sel, 0], return_inverse=True)[1]
    ii = np.searchsorted(keep, pairs[sel, 1])
    X = sp.csr_matrix((np.ones(len(ui), dtype=np.float32), (ui, ii)),
                      shape=(ui.max() + 1, len(keep)))
    # X'X a block of columns at a time, as cf.fit_ease (a sparse product
    # peaks at several GB)
    Xc, XT = X.tocsc(), X.T.tocsr()
    nk = len(keep)
    G = np.empty((nk, nk), dtype=np.float32)
    for c0 in range(0, nk, 1024):
        G[:, c0:c0 + 1024] = XT @ Xc[:, c0:c0 + 1024].toarray()
    del Xc, XT
    G[np.diag_indices_from(G)] += lam
    from scipy.linalg import inv as dense_inv
    P = dense_inv(G, overwrite_a=True, check_finite=False)
    del G
    d = np.diag(P).copy()
    P /= -d
    P[np.diag_indices_from(P)] = 0.0
    n = P.shape[1]
    k = min(top_k, n - 1)
    rows_l, cols_l, vals_l = [], [], []
    for c0 in range(0, n, 1024):
        blk = P[:, c0:c0 + 1024]
        r = np.argpartition(-np.abs(blk), k, axis=0)[:k]
        cc = np.broadcast_to(np.arange(blk.shape[1]), r.shape)
        rows_l.append(r.ravel())
        cols_l.append((cc + c0).ravel())
        vals_l.append(blk[r, cc].astype(np.float32).ravel())
    E = sp.csc_matrix((np.concatenate(vals_l), (np.concatenate(rows_l),
                                                 np.concatenate(cols_l))), shape=(n, n))
    print(f"liked-EASE: {X.shape[0]} users, {n} items, {X.nnz} liked entries, lam {lam}",
          flush=True)
    return E, {int(x): j for j, x in enumerate(keep)}


def main(max_eval: int, lam: float) -> None:
    t0 = time.time()
    bench.LIVE = pickle.loads(bench.FROZEN.read_bytes()) if bench.FROZEN.exists() else {}
    entries, static = bench.load_snapshot()
    store, derived = static["store"], static["derived"]
    bench.GROUPS = bench.groupings(store)
    bench.SNAP_DAY = dt.datetime.fromisoformat(static["created"]).date()
    bench.popularity_columns(store, bench.SNAP_DAY)
    rng = np.random.default_rng(bench.SEED)
    users = entries.users_with_scored(15)
    rng.shuffle(users)
    nA, nB = int(len(users) * 0.72), int(len(users) * 0.13)
    A, B, C = users[:nA], users[nA:nA + nB], users[nA + nB:]
    (pop, stacker), how = bench.population(entries, store, A, B)
    path = bench.DATA / f"liked-ease-{bench.code_hash()}-{lam:g}.pkl"
    if path.exists():
        E, eidx = pickle.loads(path.read_bytes())
    else:
        E, eidx = fit_liked_ease(entries, A, lam)
        path.write_bytes(pickle.dumps((E, eidx)))
    # the community's "if you liked X, try Y" (MAL and AniList recommendations):
    # W[x, y] = log(1 + votes), summed over both providers
    edges = bench.frozen("rec_edges", lambda: [
        (r["src"], r["dst"], r["votes"])
        for r in query("SELECT src, dst, votes FROM rec_edge WHERE votes > 0")])
    gid = {m: k for k, m in enumerate(sorted({x for e in edges for x in e[:2]}))}
    W = sp.csr_matrix((np.log1p([float(v) for _, _, v in edges]),
                       ([gid[a] for a, _, _ in edges], [gid[b] for _, b, _ in edges])),
                      shape=(len(gid), len(gid)))
    print(f"recommendation graph: {len(edges)} edges over {len(gid)} titles", flush=True)
    pool_all = bench.eligible(store, derived)
    gems_all = bench.eligible(store, derived, SPECS["hidden_gems"].min_scorers)
    rel = bench.frozen("relations", lambda: discovery_pool.relations(
        {m for m, r in store.rows.items() if r.get("format_class") == "main"},
        set(pool_all) | set(gems_all)))
    sequels = set(rel.chain)
    retells: dict[int, set[int]] = {}
    for src, dst in bench.frozen("retellings", bench.retellings):
        retells.setdefault(dst, set()).add(src)
    _, ma, _ = entries.columns(A)
    bench.PROP = (np.bincount(ma.astype(np.int64)) + 1.0) / (len(A) + 2.0)
    bench.RANKERS.clear()
    pools = {"safe_bets": (pool_all, None), "discover": (pool_all, pool_all),
             "hidden_gems": ([m for m in gems_all if bench.gem(store.rows[m])], None)}
    for tab in ltr.SURFACES:
        bench.RANKERS[tab], rhow = bench.order_ranker(entries, store, pop, stacker, B,
                                                      pools[tab][0], tab, pools[tab][1])
        how += f", {tab} order {rhow}"
    print(f"setup: {how} [{time.time() - t0:.0f}s]", flush=True)

    def genres(ids):
        return {g for m in ids for g in ((store.rows.get(m) or {}).get("mal_genres") or [])}

    def liked_scores(seen, weights: dict[int, float], ids: list[int]) -> np.ndarray:
        sc = [e for e in seen if e["score"] > 0]
        mean = float(np.mean([e["score"] for e in sc])) if sc else 7.0
        x = np.zeros(E.shape[0], dtype=np.float32)
        for e in sc:
            j = eidx.get(e["mal_id"])
            if j is not None and e["score"] >= mean:
                x[j] = max(weights.get(e["mal_id"], 1.0), 0.0)
        s = E.T @ x
        return np.array([s[eidx[i]] if i in eidx else np.nan for i in ids], dtype=float)

    def graph_scores(seen, weights: dict[int, float], ids: list[int]) -> np.ndarray:
        """How strongly the community recommends each title to fans of what
        the user liked: sum over their liked titles (rated at least their
        mean, recency-weighted) of log(1 + votes)."""
        sc = [e for e in seen if e["score"] > 0]
        mean = float(np.mean([e["score"] for e in sc])) if sc else 7.0
        x = np.zeros(W.shape[0], dtype=np.float64)
        for e in sc:
            j = gid.get(e["mal_id"])
            if j is not None and e["score"] >= mean:
                x[j] = max(weights.get(e["mal_id"], 1.0), 0.0)
        s_ = W.T @ x
        return np.array([s_[gid[i]] if i in gid else 0.0 for i in ids], dtype=float)

    def lists_for(seen, cutoff, listed, full_hist, liked, disliked, watched, cal) -> dict | None:
        sc, im, li = bench.examples(seen, cutoff)
        if len(sc) < 5:
            return None
        fam = genres(e["mal_id"] for e in seen)
        scorer = bench.make_scorer(pop, stacker, store, sc, im, li, cal)
        long_model = None
        if CFG.safe_bets_memory_mix > 0:
            sc2, im2, li2 = ltr.history_examples(seen, cutoff, float("inf"))
            long_model = bench.make_scorer(pop, stacker, store, sc2, im2, li2, cal)
        started = {e["mal_id"] for e in full_hist if e["status"] != "plan_to_watch"}
        skip = (listed | rel.exclusions(full_hist) | sequels
                | {x for m in started for x in retells.get(m, ())})
        rows = [bench.row_of(store, m) for m in pool_all if m not in skip]
        gems_rows = [bench.row_of(store, m) for m in gems_all
                     if m not in skip and bench.gem(store.rows[m])]
        profile = bench.profile_of(li, store)
        ages = rank.age_mix(seen, bench.year_of(store), cutoff.year)
        tails = {x for x in liked if (store.rows[x].get("mal_popularity") or 99999)
                 > popularity.GEMS_FROM}
        out: dict[str, dict] = {}

        def add(name, top):
            out[name] = metrics(top, liked, disliked, watched, tails, store)

        # production and the hand key
        _, sb = bench.ranked(scorer, rows, li, fam, store, history=seen, long_model=long_model,
                             cutoff=cutoff)
        sb_top = [c.mal_id for c in sb]
        add("sb prod", sb_top)
        taken = set(sb_top)
        _, d = bench.ranked(scorer, rows, li, fam, store, "discover", taken=taken, history=seen,
                            cutoff=cutoff)
        add("disc prod", [c.mal_id for c in d])
        _, g = bench.ranked(scorer, gems_rows, li, fam, store, "hidden_gems", history=seen,
                            cutoff=cutoff)
        add("gems prod", [c.mal_id for c in g])
        saved = dict(bench.RANKERS)
        bench.RANKERS.clear()
        real_rel = scorer.relevance
        try:
            for name, relf in (
                    ("hand", None),
                    ("hand-L", lambda ids: z(liked_scores(seen, li, ids))),
                    ("hand-LM", lambda ids: 0.5 * (z(liked_scores(seen, li, ids))
                                                   + real_rel(ids))),
                    ("hand-G", lambda ids: z(graph_scores(seen, li, ids))),
                    ("hand-MG", lambda ids: 0.5 * (z(graph_scores(seen, li, ids))
                                                   + real_rel(ids)))):
                if relf is not None:
                    scorer.relevance = relf
                _, a = bench.ranked(scorer, rows, li, fam, store, history=seen, cutoff=cutoff)
                add(f"sb {name}", [c.mal_id for c in a])
                _, a = bench.ranked(scorer, rows, li, fam, store, "discover", taken=taken,
                                    history=seen, cutoff=cutoff)
                add(f"disc {name}", [c.mal_id for c in a])
                _, a = bench.ranked(scorer, gems_rows, li, fam, store, "hidden_gems",
                                    history=seen, cutoff=cutoff)
                add(f"gems {name}", [c.mal_id for c in a])
                scorer.relevance = real_rel
        finally:
            scorer.relevance = real_rel
            bench.RANKERS.update(saved)
        # liked-EASE alone, and two-term keys with the predicted score
        real = rank.familiar_genres
        rank.familiar_genres = lambda _uid: fam
        try:
            pool = rank.score_candidates(None, scorer, rows, shortlist=len(rows), enrich=False,
                                         **ltr.surface_key("safe_bets"))
        finally:
            rank.familiar_genres = real
        ids = [c.mal_id for c in pool]
        shown = np.array([c.predicted for c in pool])
        mu, sd = float(shown.mean()), float(shown.std() or 1.0)
        zl = z(liked_scores(seen, li, ids))
        zg = z(graph_scores(seen, li, ids))
        zp = z(shown)
        keys = {"L": mu + sd * zl, **{f"predL{b:g}": mu + sd * (zp + b * zl) for b in (1, 2, 4)},
                "G": mu + sd * zg, "predG2": mu + sd * (zp + 2 * zg)}
        gem_set = {r["mal_id"] for r in gems_rows}
        for name, key in keys.items():
            kd = dict(zip(ids, key.tolist()))
            add(f"sb {name}", relist(pool, kd, "safe_bets", profile, ages))
            add(f"disc {name}", relist(pool, {i: k for i, k in kd.items() if i not in taken},
                                       "discover", profile, ages))
            add(f"gems {name}", relist(pool, {i: k for i, k in kd.items() if i in gem_set},
                                       "hidden_gems", profile, ages))
        return out

    results: dict[str, dict[str, dict]] = {}
    for budget in bench.BUDGETS:
        per: dict[str, dict] = {}
        urng = np.random.default_rng(bench.SEED + budget)
        for u in C:
            if len(per) >= max_eval:
                break
            es = entries[u]
            scored_all = [(e["mal_id"], float(e["score"]), e["at"]) for e in es if e["score"] > 0]
            _, test_s, cutoff = split_user(scored_all, urng)
            mean = float(np.mean([s for _, s, _ in scored_all]))
            test_ids = {m for m, _, _ in test_s}
            history = [e for e in es if e["mal_id"] not in test_ids and e["at"] < cutoff]
            if len(history) < budget:
                continue
            seen = [history[i] for i in urng.permutation(len(history))[:budget]]
            liked = {m for m, s, _ in test_s if s >= max(mean, 7.0)}
            dropped = {e["mal_id"] for e in es if e["status"] == "dropped" and e["at"] >= cutoff}
            disliked = {m for m, s, _ in test_s if s < mean - 1} | dropped
            r = lists_for(seen, cutoff, {e["mal_id"] for e in history}, history, liked, disliked,
                          test_ids | dropped, (1.0, 0.0))
            if r is not None:
                per[str(u)] = r
        results[f"sampled {budget}"] = per
        print(f"  sampled {budget}: {len(per)} users [{time.time() - t0:.0f}s]", flush=True)
        table(results)
    print(f"done [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=150)
    ap.add_argument("--lam", type=float, default=400.0)
    a = ap.parse_args()
    main(a.users, a.lam)
