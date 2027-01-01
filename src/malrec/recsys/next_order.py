"""A learned order for Up Next: which of the continuations on offer a user
starts first (experiments/bench.py measures it against the hand-set orders
of surfaces.continuation_order).

Every candidate is described by what the tab already knows about it - the
model's prediction and the prequel-anchored one, the user's score for the
prequel and how far it is from their mean, how raters typically move from
that prequel to it, how fresh it is and how long ago the prequel was
finished, its popularity and MAL score - and by the offer it sits in. A
LightGBM LambdaMART ranker learns from users at moments before the cutoff
which of their offered continuations they went on to begin (label 1) and
like (2) in the half year after.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

FEATURES = ("model", "final", "prequel_score", "prequel_rated", "prequel_lift", "delta",
            "fresh_days", "fresh_rank", "prequel_days", "prequel_rank", "log_members",
            "mal_mean", "n_offer", "log_list")
LGBM: dict[str, Any] = {
    "objective": "lambdarank", "n_estimators": 400, "learning_rate": 0.05, "num_leaves": 15,
    "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
    "random_state": 3, "verbose": -1,
    # the same model from the same data on any run (recsys/ltr.py LGBM)
    "deterministic": True, "force_col_wise": True}
LIKED, BEGAN = 2, 1


def features(cands: list[dict], user_mean: float, n_list: int, day: int) -> np.ndarray:
    """One row per candidate (dicts with model, final, pscore, delta, start -
    the day it began airing as an ordinal, 0 unknown - at, the prequel's
    finish as epoch seconds, members, mal_mean) for a user whose list has
    `n_list` entries, on the day with ordinal `day`."""
    n = len(cands)
    if not n:
        return np.zeros((0, len(FEATURES)), dtype=np.float32)
    now = (day - 719163) * 86400.0           # the ordinal as epoch seconds (1970-01-01)
    fresh = [day - c["start"] if c["start"] else 99999 for c in cands]
    ago = [max(now - c["at"], 0.0) / 86400.0 for c in cands]
    fresh_rank = np.argsort(np.argsort(fresh, kind="stable"), kind="stable")
    ago_rank = np.argsort(np.argsort(ago, kind="stable"), kind="stable")
    X = np.zeros((n, len(FEATURES)), dtype=np.float32)
    for k, c in enumerate(cands):
        rated = c["pscore"] > 0
        X[k] = [c["model"], c["final"], c["pscore"], float(rated),
                c["pscore"] - user_mean if rated else 0.0, c["delta"],
                math.log1p(max(fresh[k], 0)), fresh_rank[k] / max(n - 1, 1),
                math.log1p(ago[k]), ago_rank[k] / max(n - 1, 1),
                math.log1p(c["members"]), c["mal_mean"] or 7.0, math.log1p(n),
                math.log1p(n_list)]
    return X


@dataclass
class NextOrder:
    """The fitted rankers (config.ranker_members, read as their mean) and what
    they learned from; they read the FEATURES columns in meta["features"]."""
    models: list[str]
    meta: dict
    _boosters: Any = field(default=None, repr=False, compare=False)

    def score(self, X: np.ndarray) -> np.ndarray:
        if self._boosters is None:
            import lightgbm as lgb
            self._boosters = [lgb.Booster(model_str=m) for m in self.models]
        cols = [FEATURES.index(n) for n in self.meta.get("features", FEATURES)]
        # one thread: the same scores, and no OpenMP team (recsys/ltr.py OrderRanker)
        return np.mean([b.predict(X[:, cols], num_threads=1) for b in self._boosters], axis=0)


def fit(Xs: list[np.ndarray], ys: list[np.ndarray], users: list[int], seed: int = 3,
        drop: tuple[str, ...] = (), members: int | None = None) -> NextOrder:
    """LambdaMART on the queries (one per user and moment): `members`
    (config.ranker_members) rankers, each with another fifth of the users held
    out for early stopping on NDCG@5; without the FEATURES in `drop`."""
    import lightgbm as lgb

    from ..config import settings
    from .ltr import FOLDS, fold
    members = settings().ranker_members if members is None else members
    names = tuple(n for n in FEATURES if n not in drop)
    cols = [FEATURES.index(n) for n in names]
    Xs = [X[:, cols] for X in Xs]
    groups = [len(y) for y in ys]

    def take(idx):
        return (np.vstack([Xs[k] for k in idx]), np.concatenate([ys[k] for k in idx]),
                [groups[k] for k in idx])
    everyone = sorted(set(users))
    models, trees, gains = [], [], []
    for m in range(max(1, members)):
        val_u = {u for u in everyone if fold(u) == m % FOLDS}
        Xt, yt, gt = take([k for k, u in enumerate(users) if u not in val_u])
        Xv, yv, gv = take([k for k, u in enumerate(users) if u in val_u])
        ranker = lgb.LGBMRanker(**(LGBM | {"random_state": seed + m}))
        ranker.fit(Xt, yt, group=gt, eval_X=Xv, eval_y=yv, eval_group=[gv], eval_at=[5],
                   callbacks=[lgb.early_stopping(30, verbose=False)])
        models.append(ranker.booster_.model_to_string(num_iteration=ranker.best_iteration_))
        trees.append(int(ranker.best_iteration_ or 0))
        gain = ranker.booster_.feature_importance("gain")
        gains.append(gain / (float(gain.sum()) or 1.0))
    meta = {"queries": len(ys), "users": len(everyone), "candidates": int(sum(groups)),
            "began": int(sum(int((y >= BEGAN).sum()) for y in ys)),
            "trees": trees, "features": list(names),
            "gain": {n: round(float(v), 4) for n, v in zip(names, np.mean(gains, axis=0))}}
    return NextOrder(models, meta)


# ------------------------------------------------------------- training --

WINDOW_DAYS = 182      # each training moment's half year of what came next
WINDOWS = 2            # moments: half a year and a year back
# what the served order leaves out: MAL's score is today's, which for a title
# that just began airing says how it was received after the moment it is
# meant to describe in training
SERVED_DROP: tuple[str, ...] = ("mal_mean",)


def windows(end) -> list[tuple]:
    """The training moments before `end`, newest first: (start, end) of the
    half year after each."""
    import datetime as dt
    step = dt.timedelta(days=WINDOW_DAYS)
    return [(end - (k + 1) * step, end - k * step) for k in range(WINDOWS)]


def queries(users: dict[int, list[dict]], end, offer_of, scorer_of, candidates_of, genres_of
            ) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    """One query per user and moment (windows(end)) whose offer held a
    continuation they began in the half year after: the offer's features
    and labels (LIKED if they also rated it at least max(mean, 7), BEGAN if
    they started it in any way but planning). `users`: entries (mal_id,
    score, status, at); offer_of(entries, listed, day) -> {title: (prequel,
    entry)} (pool.continuations); scorer_of(entries, moment) -> the user's
    model or None; candidates_of(scorer, offer, genres) -> the candidate
    dicts features() reads; genres_of(entries) -> their genres."""
    from . import parallel
    # each user on its own (no random draw), on config.train_workers processes
    # (recsys/parallel.py), taken in the users' order: the same queries
    Xs, ys, us = [], [], []
    for part in parallel.run(_user_queries, list(users.items()),
                             (end, offer_of, scorer_of, candidates_of, genres_of)):
        for X, y, u in part:
            Xs.append(X)
            ys.append(y)
            us.append(u)
    return Xs, ys, us


def _user_queries(state, item) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """queries() for one user: (features, labels, user) per moment."""
    end, offer_of, scorer_of, candidates_of, genres_of = state
    u, es = item
    out = []
    for w0, w1 in windows(end):
        hist = [e for e in es if e["at"] < w0]
        scored = [e["score"] for e in hist if e["score"] > 0]
        if len(scored) < 5:
            continue
        offer = offer_of(hist, {e["mal_id"] for e in hist}, w0.date())
        began = {e["mal_id"] for e in es if w0 <= e["at"] < w1
                 and e["status"] != "plan_to_watch"} & set(offer)
        if not began:
            continue
        mean = float(np.mean([e["score"] for e in es if e["score"] > 0 and e["at"] < w1]))
        liked = {e["mal_id"] for e in es if w0 <= e["at"] < w1
                 and e["score"] >= max(mean, 7.0)}
        scorer = scorer_of(hist, w0)
        if scorer is None:
            continue
        cands = candidates_of(scorer, offer, genres_of(hist))
        if len(cands) < 2:
            continue
        out.append((features(cands, float(np.mean(scored)), len(hist), w0.toordinal()),
                    np.array([LIKED if c["mal_id"] in liked and c["mal_id"] in began
                              else BEGAN if c["mal_id"] in began else 0 for c in cands]), u))
    return out


def candidate(m: int, offer: dict, predicted: float, row: dict, deltas: dict | None) -> dict:
    """What features() reads about one offered continuation: the model's
    calibrated `predicted`, for Up Next (`deltas`) half anchored on "your
    prequel's score plus how raters move" as served (surfaces._continuations)."""
    from ..surfaces import sequel_delta
    p, e = offer[m]
    delta = sequel_delta(deltas, p, m) if deltas is not None else 0.0
    final = 0.5 * predicted + 0.5 * (e["score"] + delta) if deltas is not None and e["score"] > 0 \
        else predicted
    sd = row.get("start_date")
    return {"mal_id": m, "franchise": row.get("franchise_id") or m, "final": final,
            "model": predicted, "at": e["at"].timestamp(), "members": row.get("members") or 0,
            "start": sd.toordinal() if sd else 0, "pscore": float(e["score"]), "delta": delta,
            "mal_mean": row.get("mal_mean")}


def train(gid: int, gm, lists: dict[int, list[dict]]) -> dict:
    """Train Up Next's learned order for population model `gm` (stored as
    `gid`) on `lists` (ltr.stacker_lists) and store it (order_ranker, surface
    next_up); the order next_up_order "learned" serves."""
    from . import ltr
    Xs, ys, us = model_queries(gm, lists)
    if len(ys) < 50:
        raise RuntimeError(f"Up Next's learned order: {len(ys)} queries, too few to train")
    ranker = fit(Xs, ys, us, drop=SERVED_DROP)
    ranker.meta |= {"settings": ltr.fingerprint(), "surface": "next_up"}
    return _store(gid, ranker)


def model_queries(gm, lists: dict[int, list[dict]], end=None
                  ) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    """queries() for `lists` (ltr.stacker_lists) with population model `gm`,
    as train() learns from them; the moments before `end` (now)."""
    import datetime as dt

    from ..config import settings
    from ..db import query
    from ..surfaces import sequel_deltas
    from . import ltr
    from .hybrid import fit_user
    from .pool import continuations, prequel_chains
    from .scorer import HybridScorer
    from .service import blend_mode, blend_opts, item_store
    cfg = settings()
    store = item_store()
    rows = {r["mal_id"]: r for r in query(
        "SELECT a.mal_id, a.start_date, a.season_year, a.mal_mean,"
        " a.mal_num_list_users AS members, format_class(a.media_type) AS format_class,"
        " coalesce(f.franchise_id, a.mal_id) AS franchise_id"
        " FROM anime a LEFT JOIN franchise f ON f.mal_id = a.mal_id")}
    main = {m for m, r in rows.items() if r["format_class"] == "main"}
    pairs: dict[int, set[int]] = {}
    pre: dict[int, set[int]] = {}
    for r in query("SELECT src, dst, relation_type FROM relation"
                   " WHERE relation_type IN ('sequel', 'prequel')"):
        if r["relation_type"] == "prequel":
            pre.setdefault(r["src"], set()).add(r["dst"])
        elif r["dst"] in main:
            pairs.setdefault(r["src"], set()).add(r["dst"])
    chain = prequel_chains(pre, main, {m for v in pairs.values() for m in v})
    deltas = sequel_deltas()

    def scorer_of(hist, w0):
        sc, im, li = ltr.history_examples(hist, w0)
        if len(sc) < 5:
            return None
        um = fit_user(gm.pop, gm.stacker, store, sc, im, mode=blend_mode(len(sc)),
                      **blend_opts(), listed=li)
        return HybridScorer(um, cfg.model_mode, {}, {}, (1.0, 0.0),
                            {e.mal_id: e.score for e in sc}, {})

    def candidates_of(scorer, offer, _genres):
        ids = list(offer)
        pred = scorer.calibrate(scorer.predict_ids(ids))
        return [candidate(m, offer, float(p), rows.get(m) or {}, deltas)
                for m, p in zip(ids, pred)]

    return queries(lists, end or dt.datetime.now(dt.UTC),
                   lambda hist, listed, day: continuations(hist, listed, day, rows, pairs, chain),
                   scorer_of, candidates_of, lambda hist: set())


def _store(gid: int, ranker: NextOrder) -> dict:
    import pickle

    from psycopg.types.json import Jsonb

    from ..db import conn, returned
    with conn() as c, c.cursor() as cur:
        cur.execute("INSERT INTO order_ranker (global_model_id, surface, meta, artifact)"
                    " VALUES (%s, 'next_up', %s, %s) RETURNING id",
                    (gid, Jsonb(ranker.meta), pickle.dumps({
                        # model_str: what the code before 2027-01 reads
                        "models": ranker.models, "model_str": ranker.models[0],
                        "meta": ranker.meta})))
        rid = returned(cur)["id"]
        cur.execute("DELETE FROM order_ranker WHERE global_model_id=%s AND surface='next_up'"
                    " AND id NOT IN (SELECT id FROM order_ranker WHERE global_model_id=%s"
                    "  AND surface='next_up' ORDER BY id DESC LIMIT 2)", (gid, gid))
        c.commit()
    return {"id": rid, "global_model_id": gid, **ranker.meta}


_loaded: dict[str, Any] = {"id": None, "ranker": None}


def active() -> NextOrder | None:
    """The newest Up Next order of the active population model trained
    under the current ranking settings (ltr.fingerprint), if any."""
    import pickle

    from ..db import one, require_one
    from .ltr import _CURRENT, fingerprint
    r = one(_CURRENT, (fingerprint(), "next_up"))
    if r is None:
        return None
    if _loaded["id"] != r["id"]:
        d = pickle.loads(bytes(require_one("SELECT artifact FROM order_ranker WHERE id=%s",
                                           (r["id"],))["artifact"]))
        _loaded.update(id=r["id"], ranker=NextOrder(d.get("models") or [d["model_str"]], d["meta"]))
    return _loaded["ranker"]
