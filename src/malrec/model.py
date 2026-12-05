"""Taste model: learn the user's scoring function from their own ratings.

Two estimators are available. Ridge is the default because with ~150 ratings
and ~400 mostly-sparse features it is better behaved than a tree ensemble and
trains instantly; LightGBM is offered for users with much longer lists, and
`train` can pick whichever the evaluation harness scores higher.
"""
from __future__ import annotations

import io
import logging
import os
import pickle
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
from sklearn.linear_model import Ridge

from .config import settings
from .db import conn, one, returned, scalar
from .features import Vocabulary, training_set, vectorise

if TYPE_CHECKING:
    from .recsys.scorer import HybridScorer

log = logging.getLogger(__name__)

RIDGE_ALPHAS = (10.0, 30.0, 100.0, 300.0, 1000.0)


@dataclass
class TasteModel:
    estimator: Any                        # a fitted sklearn Ridge or LightGBM regressor
    vocab: Vocabulary
    algo: str
    params: dict
    metrics: dict
    baseline: float                       # recency-weighted personal mean
    calibration: tuple[float, float] = (1.0, 0.0)   # slope, intercept

    def predict(self, rows: list[dict]) -> np.ndarray:
        """Raw model output. Use this for ranking."""
        if not rows:
            return np.zeros(0)
        return self.estimator.predict(vectorise(rows, self.vocab))

    def predict_score(self, rows: list[dict]) -> np.ndarray:
        """Calibrated 1-10 estimate, for showing to a person.

        Ridge shrinks predictions toward the training mean, so the raw output
        is both biased and far too narrow: on this data it predicted a spread
        of 0.50 where the real spread was 1.27, and sat +0.64 high. A linear
        map fitted on the temporal holdout takes RMSE from 1.18 to 0.92, which
        is better than quoting the community score. Being monotonic it leaves
        the ranking untouched.
        """
        return self.calibrate(self.predict(rows))

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        a, b = self.calibration
        return np.clip(a * np.asarray(raw, dtype=float) + b, 1.0, 10.0)

    def dumps(self) -> bytes:
        buf = io.BytesIO()
        pickle.dump({"estimator": self.estimator, "vocab": self.vocab, "algo": self.algo,
                     "params": self.params, "metrics": self.metrics,
                     "baseline": self.baseline, "calibration": self.calibration}, buf)
        return buf.getvalue()

    @staticmethod
    def loads(blob: bytes) -> TasteModel:
        d = pickle.loads(blob)
        # artefacts stored before calibration existed
        d.setdefault("calibration", (1.0, 0.0))
        return TasteModel(**d)


#: What training and loading hand out: the hybrid scorer (every account
#: today), or the legacy per-user model (model_mode = "personal").
Model: TypeAlias = "TasteModel | HybridScorer"


def _fit_ridge(X, y, w, alpha: float) -> Ridge:
    return Ridge(alpha=alpha).fit(X, y, sample_weight=w)


def _fit_lgbm(X, y, w, **kw):
    import lightgbm as lgb
    params = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 15,
              "min_data_in_leaf": 8, "feature_fraction": 0.7, "bagging_fraction": 0.8,
              "bagging_freq": 1, "verbose": -1, "n_estimators": 300}
    params.update(kw)
    return lgb.LGBMRegressor(**params).fit(X, y, sample_weight=w)


def choose_alpha(X, y, w, alphas=RIDGE_ALPHAS, folds: int = 10) -> float:
    """Pick the ridge penalty by weighted CV error. Uses plain K-fold because
    this is a variance question, not the drift question the temporal holdout
    in eval.py answers.

    Ridge with an intercept and sample weights solves
    (A'A + a I) b = A'r with A = W^1/2 Xc, r = W^1/2 yc on weighted-centred
    data: per fold one Gram matrix, then a Cholesky factorisation per alpha.
    With at least as many ratings as columns the fold's Gram matrix is the
    whole list's less the held-out rows' and a rank-one centring term, all
    on data shifted to the list's weighted mean so nothing large cancels;
    with fewer, b = A'(A A' + a I)^-1 r from the fold's own A A'. Same folds,
    same errors as a sklearn fit per alpha and fold to rounding. The one
    eigendecomposition per fold this replaced was 7.5 s of a 2,755-entry
    list's 21 s rebuild; the same alpha in all 126 calls of every app
    account's rebuild (2026-11-16)."""
    from scipy.linalg import cho_factor, cho_solve
    from sklearn.model_selection import KFold
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
    y, w = np.asarray(y, dtype=float), np.asarray(w, dtype=float)
    p = X.shape[1]
    W_all = w.sum()
    x0, y0 = (w @ X) / W_all, (w @ y) / W_all
    Xs, ys = X - x0, y - y0
    Xw = Xs * w[:, None]
    whole: tuple | None = None             # the list's Gram matrix, A'r, sums
    err = np.zeros(len(alphas))
    n_folds = 0
    for tr, te in KFold(min(folds, len(y)), shuffle=True, random_state=0).split(X):
        dual = len(tr) < p
        A = None
        if dual:
            wt = w[tr]
            m = (wt @ Xs[tr]) / wt.sum()
            my = (wt @ ys[tr]) / wt.sum()
            s = np.sqrt(wt)
            A = (Xs[tr] - m) * s[:, None]
            G, rhs = A @ A.T, (ys[tr] - my) * s
        else:
            if whole is None:
                whole = (Xs.T @ Xw, Xw.T @ ys, Xw.sum(axis=0), w @ ys)
            G_all, c_all, sx_all, sy_all = whole
            we, Xe, Xwe = w[te], Xs[te], Xw[te]
            W = W_all - we.sum()
            m = (sx_all - Xwe.sum(axis=0)) / W
            my = (sy_all - we @ ys[te]) / W
            G = G_all - Xe.T @ Xwe - W * np.outer(m, m)
            rhs = c_all - Xwe.T @ ys[te] - W * m * my
        diag = np.diag_indices_from(G)
        Xte = Xs[te] - m
        for k, a in enumerate(alphas):
            M = G.copy()
            M[diag] += a
            sol = cho_solve(cho_factor(M, overwrite_a=True, check_finite=False), rhs,
                            check_finite=False)
            res = Xte @ (A.T @ sol if A is not None else sol) + my - ys[te]
            err[k] += float(np.average(res ** 2, weights=w[te]))
        n_folds += 1
    # first of equals wins, as the loop over alphas used to decide
    return alphas[int(np.argmin(err / max(n_folds, 1)))]


def _hybrid_available() -> bool:
    if settings().model_mode == "personal":
        return False
    from .recsys.service import active_global
    return active_global() is not None


def _build_scorer(user_id: int, params: dict, metrics: dict, calibration):
    half_life = (params or {}).get("half_life")
    """Fit the user's hybrid model on their current list (well under a
    second) and wrap it so the ranking code can use it like a TasteModel."""
    from .db import query
    from .recsys.scorer import HybridScorer
    from .recsys.service import fit_for_user
    um = fit_for_user(user_id, half_life=half_life)
    if um is None:
        return None
    rated = query("""SELECT le.mal_id, le.score, a.title FROM list_entry le
                       JOIN anime a ON a.mal_id = le.mal_id
                      WHERE le.user_id=%s AND le.score>0""", (user_id,))
    cal = (metrics or {}).get("calibration") or {}
    list_cal = ((cal["top_slope"], cal["top_intercept"])
                if "top_slope" in cal else None)
    return HybridScorer(um, settings().model_mode, params, metrics, tuple(calibration),
                        {r["mal_id"]: float(r["score"]) for r in rated},
                        {r["mal_id"]: r["title"] for r in rated}, list_calibration=list_cal)


HALF_LIFE_CANDIDATES = (0.35, 0.5)
HALF_LIFE_MIN_RATED = 100


def choose_half_life(user_id: int) -> float:
    """Recency half-life for this user's personal model, from their own 8
    temporal splits. Measured (exp_signals --part mix/combo/final): 0.35 years
    lifts the reference profile's rank correlation 0.765 -> 0.780 (7 of 8
    splits), while held-out users lose 0.001-0.003 on average - so it is
    chosen per user, and only with enough history to decide; ties keep the
    configured default."""
    from .recsys.service import GATE_SPLITS, temporal_holdout
    default = settings().recency_half_life_years
    n = scalar("SELECT count(*) FROM list_entry WHERE user_id=%s AND score>0", (user_id,)) or 0
    if n < HALF_LIFE_MIN_RATED:
        return default
    best, best_rho = default, None
    for hl in sorted(set(HALF_LIFE_CANDIDATES) | {default}, key=lambda h: h != default):
        r = temporal_holdout(user_id, GATE_SPLITS, half_life=hl)
        rho = r.get("spearman")
        if rho is not None and (best_rho is None or rho > best_rho + 0.002):
            best, best_rho = hl, rho
    log.info("half-life for user %s: %s (rho %s)", user_id, best, best_rho)
    return best


def kept_half_life(user_id: int) -> float | None:
    """The half-life the user's last training chose, while their list has
    not outgrown that run (RETRAIN_GROWTH / RETRAIN_MIN_NEW). It describes
    how fast their taste drifts, which barely changes between runs, and the
    search costs 16 refits: for a list of ~2,500 ratings over 20 minutes."""
    row = one("SELECT id, params->>'half_life' AS hl FROM model_run WHERE user_id=%s"
              " AND params ? 'half_life' ORDER BY id DESC LIMIT 1", (user_id,))
    if row is None or row["hl"] is None or outgrown(user_id, row["id"]):
        return None
    return float(row["hl"])


def _uncertainty(user_id: int, preds, truth, cal: dict) -> dict | None:
    """Error quantiles behind the "likely 7-9" range: the user's own holdout
    errors when there are enough, else those of population users with a list
    this size (see malrec.uncertainty)."""
    from .recsys.service import active_global, size_quantiles
    from .uncertainty import residual_quantiles
    if len(preds) >= 40 and "rmse_raw" in cal:
        shown = np.clip(cal["slope"] * np.asarray(preds) + cal["intercept"], 1, 10)
        return {"q": residual_quantiles(shown, truth), "source": f"own, {len(preds)} ratings"}
    n = scalar("SELECT count(*) FROM list_entry WHERE user_id=%s AND score>0", (user_id,)) or 0
    gm = active_global()
    q = size_quantiles((gm.meta if gm else {}).get("size_calibration"), n)
    return {"q": q, "source": f"population, {n} ratings"} if q else None


# The own display calibration is fitted on the user's newest ratings. When
# that holdout carries no signal - a list imported in one go, its newest
# ratings nearly all the same score - the line squeezes every prediction to
# about one value and the ordering bonuses alone decide the lists (a new
# account: rho 0.03, slope 0.23, every pick shown 8.1-8.3). Below these the
# population line for the list size is used instead (experiments/
# exp_calgate.py, 400 sampled users: 4.8% are affected, and on their later
# ratings RMSE falls 1.47 -> 1.34).
OWN_CAL_MIN_RHO = 0.3
OWN_CAL_MIN_SLOPE = 0.5


def own_calibration_usable(metrics: dict, cal: dict) -> bool:
    """Whether the line fitted on the user's own holdout may be shown."""
    if "rmse_raw" not in cal:                 # nothing fitted (too short, or inverted)
        return False
    return (metrics.get("spearman", 1.0) >= OWN_CAL_MIN_RHO
            and cal.get("slope", 1.0) >= OWN_CAL_MIN_SLOPE)


def train_hybrid(user_id: int, persist: bool = True) -> tuple[HybridScorer, int | None]:
    """Evaluate on the user's own newest ratings, calibrate on those
    out-of-sample predictions, then fit on everything."""
    from .recsys.service import (
        active_global,
        calibration_from,
        size_calibration,
        temporal_holdout,
    )
    mode = settings().model_mode
    kept = kept_half_life(user_id)
    half_life = kept if kept is not None else choose_half_life(user_id)
    metrics = temporal_holdout(user_id, half_life=half_life)
    preds, truth = metrics.pop("_preds", []), metrics.pop("_truth", [])
    cal = calibration_from(preds, truth)
    rejected = None
    if "rmse_raw" in cal and not own_calibration_usable(metrics, cal):
        rejected = {"slope": cal["slope"], "spearman": metrics.get("spearman")}
        cal = {"slope": 1.0, "intercept": 0.0}
    if "rmse_raw" not in cal:
        # No usable holdout of their own (too new, one that would invert the
        # order, or one without signal - see OWN_CAL_MIN_*): use the map
        # measured on population users with a list this size.
        n = scalar("SELECT count(*) FROM list_entry WHERE user_id=%s AND score>0",
                   (user_id,)) or 0
        gm = active_global()
        table = (gm.meta if gm else {}).get("size_calibration")
        pc = size_calibration(table, n)
        if pc is not None:
            cal = {"slope": round(pc[0], 4), "intercept": round(pc[1], 4),
                   "source": f"population, {n} ratings"}
            if rejected:
                cal["own_rejected"] = rejected
            top = size_calibration(table, n, prefix="top_")
            if top is not None:
                cal |= {"top_slope": round(top[0], 4), "top_intercept": round(top[1], 4)}
    metrics = {**metrics, "calibration": cal, "uncertainty": _uncertainty(user_id, preds, truth, cal)}
    scorer = _build_scorer(user_id, {"half_life": half_life}, metrics,
                           (cal["slope"], cal["intercept"]))
    if scorer is None:
        raise ValueError(f"user {user_id} has no scored entries to learn from")
    um = scorer.um
    params = {"mode": mode, "half_life": half_life,
              "personal_share": round(float(um.lam), 3)
              if mode in ("blend", "sized") else None,
              "alpha": scorer.personal.alpha if scorer.personal is not None else None,
              "n_scored": sum(1 for v in scorer._scores.values() if v > 0)}
    scorer.params = params
    log.info("trained %s for user %s: %s", mode, user_id, metrics)
    run_id = None
    if persist:
        blob = pickle.dumps({"kind": "hybrid", "mode": mode, "params": params,
                             "metrics": metrics, "calibration": scorer.calibration})
        with conn() as c, c.cursor() as cur:
            from psycopg.types.json import Jsonb
            cur.execute(
                "INSERT INTO model_run (user_id, algo, params, metrics, feature_names,"
                " n_train, artifact) VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                (user_id, mode, Jsonb(params), Jsonb(metrics), [], params["n_scored"], blob))
            run_id = returned(cur)["id"]
            c.commit()
    return scorer, run_id


def train(user_id: int, algo: str = "ridge", persist: bool = True,
          half_life: float | None = None) -> tuple[Model, int | None]:
    if algo == "ridge" and half_life is None and _hybrid_available():
        return train_hybrid(user_id, persist=persist)
    X, y, w, vocab, _ = training_set(user_id, half_life=half_life)
    baseline = float(np.average(y, weights=w))

    if algo == "ridge":
        alpha = choose_alpha(X, y, w)
        est = _fit_ridge(X, y, w, alpha)
        params = {"alpha": alpha, "half_life": half_life or settings().recency_half_life_years}
    elif algo == "lgbm":
        est = _fit_lgbm(X, y, w)
        params = {"half_life": half_life or settings().recency_half_life_years}
    else:
        raise ValueError(f"unknown algo {algo!r}")

    from .eval import fit_calibration, temporal_holdout
    metrics = temporal_holdout(user_id, algo=algo, half_life=half_life)
    cal = fit_calibration(user_id, algo=algo, half_life=half_life)
    metrics = {**metrics, "calibration": cal}
    model = TasteModel(est, vocab, algo, params, metrics, baseline,
                       (cal["slope"], cal["intercept"]))
    log.info("trained %s for user %s: %s", algo, user_id, metrics)

    run_id = None
    if persist:
        with conn() as c, c.cursor() as cur:
            from psycopg.types.json import Jsonb
            cur.execute(
                "INSERT INTO model_run (user_id, algo, params, metrics, feature_names,"
                " n_train, artifact) VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                (user_id, algo, Jsonb(params), Jsonb(metrics), vocab.names, len(y),
                 model.dumps()),
            )
            run_id = returned(cur)["id"]
            c.commit()
    return model, run_id


def load_latest(user_id: int) -> tuple[Model, int] | tuple[None, None]:
    row = one(
        "SELECT id, artifact FROM model_run WHERE user_id=%s AND artifact IS NOT NULL"
        " ORDER BY trained_at DESC LIMIT 1",
        (user_id,),
    )
    if not row:
        return None, None
    d = pickle.loads(bytes(row["artifact"]))
    if isinstance(d, dict) and d.get("kind") == "hybrid":
        # The user model is refitted from the current list rather than stored:
        # it takes well under a second and can never go stale that way.
        if not _hybrid_available():
            return None, None
        scorer = _build_scorer(user_id, d["params"], d["metrics"], d["calibration"])
        return (scorer, row["id"]) if scorer is not None else (None, None)
    if _hybrid_available():
        return None, None        # legacy artefact; retrain on the current model
    return TasteModel.loads(bytes(row["artifact"])), row["id"]


# A cached model is fresh for _SCORER_TTL; up to _SCORER_MAX_AGE it is still
# served while a background thread refits it, and only past that (or once the
# list, the model run or the population model changed) does a request wait
# for the fit. Every 10 minutes the detail drawer's first request used to
# refit the model - seconds on a long list (2026-12-05).
_SCORER_TTL = 600.0
_SCORER_MAX_AGE = 1800.0
_scorers: OrderedDict[int, tuple[float, tuple | None, Model, int | None]] = OrderedDict()
_scorer_lock = threading.Lock()
_fitting: dict[int, threading.Event] = {}       # user -> set when their fit ends

_VERSION_SQL = """
    SELECT (SELECT max(id) FROM model_run WHERE user_id = %(u)s) AS run,
           (SELECT id FROM global_model WHERE active) AS pop,
           (SELECT count(*) FROM list_entry WHERE user_id = %(u)s) AS n,
           (SELECT max(updated_at) FROM list_entry WHERE user_id = %(u)s) AS at
"""


def cached_model(user_id: int) -> tuple[Model, int | None]:
    """load_or_train, remembered for a few minutes - for per-request work such
    as the "why this?" breakdown, where refitting on every click is waste.

    A cached model is used only while the user's list, latest model run and
    the active population model are unchanged (the worker retrains in another
    process), and at most `scorer_cache_size` users are kept, least recently
    used first out: each costs ~20 MB, and the cache used to grow with every
    user seen since the last restart. A user's model is fitted by one thread
    at a time; another request for it waits for that fit (_fit)."""
    import time
    v = one(_VERSION_SQL, {"u": user_id})
    key = (v["run"], v["pop"], v["n"], v["at"]) if v else None
    now = time.time()
    with _scorer_lock:
        hit = _scorers.get(user_id)
        if hit is not None and hit[1] == key and now - hit[0] < _SCORER_MAX_AGE:
            _scorers.move_to_end(user_id)
            if now - hit[0] >= _SCORER_TTL:
                _in_background(user_id, key)
            return hit[2], hit[3]
    return _fit(user_id, key)


def _fit(user_id: int, key: tuple | None, refresh: bool = False) -> tuple[Model, int | None]:
    """One fit per user at a time: a second caller waits for the first and
    takes its model when the version is the same. `refresh`: the cached
    one is only old - fit a new one even though it matches."""
    import time
    while True:
        with _scorer_lock:
            hit = _scorers.get(user_id)
            if (not refresh and hit is not None and hit[1] == key
                    and time.time() - hit[0] < _SCORER_MAX_AGE):
                _scorers.move_to_end(user_id)
                return hit[2], hit[3]
            ev = _fitting.get(user_id)
            if ev is None:
                ev = _fitting[user_id] = threading.Event()
                break
        ev.wait(120)
        refresh = False
    try:
        now = time.time()
        model, run_id = load_or_train(user_id)
        with _scorer_lock:
            _scorers[user_id] = (now, key, model, run_id)
            _scorers.move_to_end(user_id)
            for uid in [u for u, h in _scorers.items() if now - h[0] >= _SCORER_MAX_AGE]:
                del _scorers[uid]
            while len(_scorers) > max(1, settings().scorer_cache_size):
                _scorers.popitem(last=False)
        return model, run_id
    finally:
        with _scorer_lock:
            _fitting.pop(user_id, None)
        ev.set()


def _in_background(user_id: int, key: tuple | None) -> None:
    """Refit an old cached model off the request (called under _scorer_lock)."""
    if user_id in _fitting or not settings().model_warmup:
        return

    def run():
        try:
            _fit(user_id, key, refresh=True)
        except Exception:                           # the old model keeps serving
            log.exception("user %s: background refit failed", user_id)

    threading.Thread(target=run, daemon=True, name=f"refit-{user_id}").start()


def _after_fork() -> None:
    """A forked child gets a fresh lock and no fits in flight (see
    service._after_fork)."""
    global _scorer_lock
    _scorer_lock = threading.Lock()
    _fitting.clear()


os.register_at_fork(after_in_child=_after_fork)


def warm(user_id: int) -> None:
    """Have the user's model ready before they ask for it: from a background
    thread, as cached_model would - a list opened or a title rated now
    usually means a drawer opened next, and the first fit after a change
    takes seconds on a long list."""
    if not settings().model_warmup:
        return
    with _scorer_lock:
        if user_id in _fitting:
            return

    def run():
        try:
            cached_model(user_id)
        except Exception:
            log.debug("user %s: no model to warm", user_id, exc_info=True)

    threading.Thread(target=run, daemon=True, name=f"warm-{user_id}").start()


def invalidate_scorer(user_id: int) -> None:
    with _scorer_lock:
        _scorers.pop(user_id, None)


# The user model is refitted from the current list on every load, but what a
# full train chooses - calibration and likely ranges by list size, recency
# half-life - is kept from the run. Once a list has grown this much since,
# those choices are out of date (22 ratings calibrated as 11), so the next
# build retrains.
RETRAIN_GROWTH = 1.25
RETRAIN_MIN_NEW = 5


def outgrown(user_id: int, run_id: int | None) -> bool:
    if run_id is None:
        return False
    was = scalar("SELECT n_train FROM model_run WHERE id=%s", (run_id,)) or 0
    now = scalar("SELECT count(*) FROM list_entry WHERE user_id=%s AND score>0", (user_id,)) or 0
    return was > 0 and now >= max(was + RETRAIN_MIN_NEW, was * RETRAIN_GROWTH)


def load_or_train(user_id: int, algo: str = "ridge") -> tuple[Model, int | None]:
    model, run_id = load_latest(user_id)
    if model is None:
        return train(user_id, algo=algo)
    if outgrown(user_id, run_id):
        log.info("user %s: list outgrew model run %s, retraining", user_id, run_id)
        invalidate_scorer(user_id)
        return train(user_id, algo=algo)
    return model, run_id


def feature_importance(model: Model, top: int = 25) -> list[tuple[str, float]]:
    """What the model actually learned - used for the /explain endpoint and to
    sanity-check that a retrain has not gone sideways. Empty when there is
    no personal model: a short list whose blend gives it no weight (under
    ~40 ratings with the handover at 150) is never fitted one."""
    vocab, est = getattr(model, "vocab", None), getattr(model, "estimator", None)
    if vocab is None or est is None:
        return []
    names = vocab.names
    if hasattr(est, "coef_"):
        vals = np.asarray(est.coef_, dtype=float)
    elif hasattr(est, "feature_importances_"):
        vals = np.asarray(est.feature_importances_, dtype=float)
    else:
        return []
    order = np.argsort(-np.abs(vals))[:top]
    return [(names[i], float(vals[i])) for i in order if i < len(names)]
