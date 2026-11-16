"""A learned Safe Bets order (experiments/exp_ltr.py).

Safe Bets' order key (rank.order_terms) adds a dozen hand-weighted terms. A
LightGBM LambdaMART ranker learns how to combine them - and the raw signals
they are built from - across users: every (user, list size) is one query of
the key's top 600, labelled by what the user went on to rate. The served
key is a mix of the two orders, both put on the key's scale; with
`order_ranker_weight` 0.5 (the experiment's MIX) it beat the hand-tuned key
on recall@50 and hit@10 at every list size on the expanded sample
(2026-10-10), the reference profile's hit@10 +0.11.

The ranker belongs to one population model: its features are that model's
predictions, so it is trained on that model's stacker users (never in its
population) and used only while that model is active.
"""
from __future__ import annotations

import datetime as dt
import io
import logging
import math
import pickle
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..config import settings
from .backlog import backlog
from .hybrid import Example, fit_user, recency_weight, split_user, unit_hash, user_rng
from .series import weights as series_weights

if TYPE_CHECKING:
    from .cf import PopulationModel
    from .items import ItemStore
    from .pool import Relations

log = logging.getLogger(__name__)

BASE_FEATURES = ("shown", "rel_z", "pop_prior", "risk_long", "risk_disagree",
                 "risk_unfamiliar", "risk_acclaim", "pred_pop", "pred_personal", "pred_gap",
                 "personal_share", "log_n", "genre_fit", "mal_mean", "log_scorers",
                 "log_pop_rank", "year", "episodes", "novelty")
# what the user's own list says about long series (user_taste): with the
# title's length the ranker can learn who likes them, instead of one penalty
# for everyone. The same for acclaim and popularity, the orders' strongest
# inputs (MAL score had 30 % of Safe Bets' gain, 2026-11-01): how closely the
# user's ratings follow MAL's score (-0.22 to 0.82 across the app's accounts)
# and how mainstream their list is (its median title from #146 to #4,312 by
# popularity) - so a list that does not follow the consensus is not ordered
# as if it did.
TASTE_FEATURES = ("user_long_share", "user_long_lift", "user_long_drop",
                  "user_consensus", "user_mainstream")
CONSENSUS_PRIOR = (0.55, 20.0)   # the sample's median correlation, pseudo-ratings
MAINSTREAM_PRIOR = (2.95, 10.0)  # log10 of the sample's median list title (#884), pseudo-titles
# The same for release age (rank.age_mix): the title's age when the list is
# built - not its year, which put this season's shows past anything seen in
# training, so the ranker read "newest" as "best" - and how much of the
# user's watching, and how well rated, was of titles that old
AGE_FEATURES = ("age", "user_age_share", "user_age_lift")
FEATURES = (tuple(f for f in BASE_FEATURES if f != "year") + TASTE_FEATURES
            + AGE_FEATURES)
# The population model's parts apart (config.ranker_signal_features): the
# order sees the blended prediction (pred_pop) and the mixed relevance
# (rel_z), not what each part says - the kNN deviation from the user's rated
# neighbours and how much of their rating history speaks to the title at all,
# the latent factors', and co-occurrence and EASE each on its own.
SIGNAL_FEATURES = ("sig_knn", "sig_mf", "sig_evidence", "sig_cooc", "sig_ease")
# Popularity as it stood at the time (config.ranker_time_features, Activity):
# the title's share of the sample's watching before the moment, and in the
# TREND_DAYS before it.
TIME_FEATURES = ("pop_then", "trend_then")
TREND_DAYS = 182
LONG_PRIOR = 3.0      # pseudo-titles pulling a thin record toward "no opinion"
TRAIN_BUDGETS = (10, 25, 60, 150, 400)    # list sizes a training user is cut to
SHORTLIST = 600                            # the key's top this many are reordered
LIST_LIMIT = 60                            # a built tab's length (surfaces.build_all)
SEED = 3
LGBM: dict[str, Any] = {
    "objective": "lambdarank", "n_estimators": 600, "learning_rate": 0.03, "num_leaves": 15,
    "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
    "reg_lambda": 5.0, "label_gain": [0, 1, 3], "lambdarank_truncation_level": 60,
    "verbose": -1,
    # the same model from the same data on any run: LightGBM otherwise picks
    # column- or row-wise histograms by timing them, and sums across threads
    # in no fixed order - three runs on identical data gave three models
    # (2026-11-15, experiments/exp_speed.py)
    "deterministic": True, "force_col_wise": True}
LONG_FIT_TREES, LONG_FIT_PATIENCE = 2000, 100       # config.ranker_long_fit
# Popularity-corrected labels (order_ranker_ips > 0): a liked title counts
# (propensity / median) ** -ips, clipped to IPS_CLIP, so the ranker learns
# what is liked more than what is watched. Gains are carried as integer labels
# in IPS_STEPS-ths of a point (LightGBM's lambdarank takes no per-row weight).
IPS_CLIP = (0.25, 4.0)
IPS_STEPS = 4
IPS_MAX_LABEL = 48
# Age-balanced labels (ranker_age_balance > 0) for the tabs below: what people
# rate next is mostly what just aired, so plain labels teach "new" - at weight
# 0.75 Discover's learned order gained recall only on titles at most a year
# old and lost it on the older ones (2026-10-25). A liked title counts (the
# user's habit share of its age bucket / that bucket's share of their liked
# future titles) ** balance, clipped to AGE_CLIP: the habit the served age
# balance aims at (rank.age_mix), in the labels. Per tab: age_balance().
AGE_CLIP = (0.25, 4.0)
# the tabs that can carry a learned order, with the setting that turns each on
SURFACES = {"safe_bets": "order_ranker_weight", "discover": "discover_ranker_weight",
            "hidden_gems": "gems_ranker_weight"}


# the settings the ranker's features depend on (the user model's fit and the
# hand-tuned key's terms): a ranker trained under others is not used. Not the
# long-memory mix: training orders without that model (it moves the key by
# at most safe_bets_memory_cap)
FINGERPRINT_SETTINGS = (
    "recency_half_life_years", "recency_floor", "use_affinity_features", "content_staff",
    "content_audience", "content_staff_aff", "stack_extras", "level_trend", "chosen_blend_min",
    "blend_size_n0", "blend_lam_max", "ranking_share_n0", "disagreement_penalty",
    "unfamiliar_genre_penalty", "long_series_penalty", "acclaim_penalty", "acclaim_evidence_e0",
    "safe_bets_popularity", "relevance_ease",
    "model_mode", "implicit_weight", "implicit_offsets", "not_interested_offset",
    "not_interested_weight", "not_interested_foldin", "relevance_weight",
    "relevance_weight_personal", "safe_bets_key_risk", "order_ranker_ips",
    "series_weight_power", "blend_lam_min", "blend_holdout", "blend_criterion",
    "disagreement_scale", "ranker_age_balance", "safe_bets_age_balance", "gems_age_balance",
    "discover_ranker_ips", "ranker_dislike_gain", "ranker_signal_features",
    "ranker_aired_only", "ranker_time_features", "ranker_train_window_days",
    "ranker_train_windows", "ranker_long_fit", "ranker_skip_backlog")
# Settings added after rankers were stored, with the value that leaves the
# key as it was: at that value they stay out of the fingerprint, so adding one
# does not retire every stored ranker.
FINGERPRINT_NEUTRAL = {"series_weight_power": 0.0, "blend_lam_min": 0.0,
                       "blend_holdout": "newest", "blend_criterion": "mse",
                       "disagreement_scale": "raw", "ranker_age_balance": 0.0,
                       "safe_bets_age_balance": 0.0, "gems_age_balance": -1.0,
                       "discover_ranker_ips": -1.0, "ranker_dislike_gain": 0.0,
                       "ranker_signal_features": "", "ranker_aired_only": False,
                       "ranker_time_features": False, "ranker_train_window_days": 0,
                       "ranker_train_windows": 1, "ranker_long_fit": False,
                       "ranker_skip_backlog": 0}


def fingerprint() -> str:
    import hashlib
    import json
    cfg = settings()
    d = {k: getattr(cfg, k) for k in FINGERPRINT_SETTINGS
         if k not in FINGERPRINT_NEUTRAL or getattr(cfg, k) != FINGERPRINT_NEUTRAL[k]}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


def signal_tabs() -> frozenset[str]:
    """The tabs whose learned orders see SIGNAL_FEATURES
    (config.ranker_signal_features: tabs, comma-separated, or "all")."""
    v = settings().ranker_signal_features.strip()
    tabs = set(SURFACES) if v == "all" else {t.strip() for t in v.split(",") if t.strip()}
    if unknown := tabs - set(SURFACES):
        raise ValueError(f"ranker_signal_features: no tab {sorted(unknown)}")
    return frozenset(tabs)


def feature_names(surface: str) -> tuple[str, ...]:
    """What `surface`'s ranker trains on now: FEATURES, with SIGNAL_FEATURES
    (signal_tabs) and TIME_FEATURES when switched on. A stored ranker is read
    with its own list."""
    return (FEATURES + (SIGNAL_FEATURES if surface in signal_tabs() else ())
            + (TIME_FEATURES if settings().ranker_time_features else ()))


class Activity:
    """When the population sample watched each title - its entries not
    merely planned, at their finish or update time: a title's share of the
    sample's watching before a moment and in the TREND_DAYS before it
    (TIME_FEATURES). MAL's member count and score are today's: in training
    they tell which of a cutoff's recent shows became hits."""

    def __init__(self, mal_ids, times):
        m = np.asarray(mal_ids, dtype=np.int64)
        t = np.asarray(times, dtype=np.float64)
        order = np.lexsort((t, m))
        self._t = t[order]
        uniq, start, count = np.unique(m[order], return_index=True, return_counts=True)
        self._span = {int(x): (int(a), int(a + c)) for x, a, c in zip(uniq, start, count)}
        self._all = np.sort(t)

    def features(self, ids: list[int], at: float) -> dict[str, np.ndarray]:
        """TIME_FEATURES for `ids` at `at` (epoch seconds)."""
        lo = at - TREND_DAYS * 86400.0
        n_all = float(np.searchsorted(self._all, at))
        n_win = n_all - float(np.searchsorted(self._all, lo))
        before, recent = np.zeros(len(ids)), np.zeros(len(ids))
        for j, m in enumerate(ids):
            a, b = self._span.get(int(m), (0, 0))
            if b > a:
                seg = self._t[a:b]
                k = int(np.searchsorted(seg, at))
                before[j], recent[j] = k, k - int(np.searchsorted(seg, lo))
        return {"pop_then": np.log10((before + 0.5) / (n_all + 1.0)),
                "trend_then": np.log10((recent + 0.5) / (n_win + 1.0))}


class ActivityNow:
    """Activity at one moment from per-title counts - what serving needs, as
    lists are built now: the same TIME_FEATURES as Activity.features(ids, at)
    without holding every entry of the sample."""

    def __init__(self, counts: dict[int, tuple[int, int]]):
        self._counts = counts
        self._n_all = float(sum(b for b, _ in counts.values()))
        self._n_win = float(sum(r for _, r in counts.values()))

    def features(self, ids: list[int], at: float | None = None) -> dict[str, np.ndarray]:
        c = np.array([self._counts.get(int(m), (0, 0)) for m in ids], dtype=float).reshape(-1, 2)
        return {"pop_then": np.log10((c[:, 0] + 0.5) / (self._n_all + 1.0)),
                "trend_then": np.log10((c[:, 1] + 0.5) / (self._n_win + 1.0))}


ACTIVITY_SQL = """SELECT mal_id, extract(epoch FROM coalesce(finished_at::timestamptz,
                                                         updated_at))::float8
                    FROM cf_rating WHERE status <> 'plan_to_watch' AND updated_at IS NOT NULL"""
# per title: entries before the moment, and in the TREND_DAYS before it
ACTIVITY_NOW_SQL = f"""SELECT mal_id, count(*) FILTER (WHERE t < %(at)s) AS before,
                              count(*) FILTER (WHERE t >= %(lo)s AND t < %(at)s) AS recent
                         FROM ({ACTIVITY_SQL}) AS e(mal_id, t) GROUP BY mal_id"""
ACTIVITY_TTL = 6 * 3600.0
_activity: dict[str, Any] = {"value": None, "at": 0.0}


def sample_activity() -> Activity:
    """Activity of the population sample's lists (cf_rating), for training:
    each user's cutoff needs its own moment. Some 11 million entries: packed
    arrays, not lists of Python numbers."""
    from array import array

    from ..db import stream
    ms, ts = array("q"), array("d")
    for m, t in stream(ACTIVITY_SQL):
        ms.append(m)
        ts.append(t)
    return Activity(np.frombuffer(ms, dtype=np.int64), np.frombuffer(ts, dtype=np.float64))


def activity_now() -> ActivityNow:
    """The sample's activity as it stands, for serving: one aggregate query,
    kept ACTIVITY_TTL."""
    from ..db import query
    if _activity["value"] is None or time.time() - _activity["at"] > ACTIVITY_TTL:
        at = time.time()
        rows = query(ACTIVITY_NOW_SQL, {"at": at, "lo": at - TREND_DAYS * 86400.0})
        counts = {int(r["mal_id"]): (int(r["before"]), int(r["recent"])) for r in rows}
        _activity.update(value=ActivityNow(counts), at=at)
    return _activity["value"]


def surface_key(surface: str) -> dict:
    """How a tab's hand-built key is formed (shared by training and serving):
    the popularity prior and the share of the risk term."""
    cfg = settings()
    if surface == "safe_bets":
        return {"pop_prior": cfg.safe_bets_popularity, "risk_scale": cfg.safe_bets_key_risk}
    return {"pop_prior": 0.0, "risk_scale": 1.0}


def _z(v: np.ndarray) -> np.ndarray:
    sd = float(np.std(v))
    return (v - np.mean(v)) / sd if sd > 1e-9 else np.zeros_like(v)


@dataclass
class OrderRanker:
    model_str: str                 # LightGBM's text format
    meta: dict
    _booster: Any = field(default=None, repr=False, compare=False)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._booster is None:
            import lightgbm as lgb
            self._booster = lgb.Booster(model_str=self.model_str)
        # one thread: the same scores (each row is its own), a few hundred rows
        # at a time anyway, and no OpenMP team - which a forked process (the
        # benchmark's evaluation, recsys/parallel.py) could hang in
        return np.asarray(self._booster.predict(X, num_threads=1), dtype=float)

    def dumps(self) -> bytes:
        buf = io.BytesIO()
        pickle.dump({"model_str": self.model_str, "meta": self.meta}, buf)
        return buf.getvalue()

    @staticmethod
    def loads(blob: bytes) -> OrderRanker:
        d = pickle.loads(blob)
        return OrderRanker(d["model_str"], d["meta"])


@dataclass
class RankContext:
    """What the ranker needs about one user besides their model."""
    ranker: OrderRanker
    familiar: set[str] | None      # every genre on their list (rank.familiar_genres)
    profile: dict[str, float]      # their genre mix (surfaces.genre_profile)
    n_scored: int                  # ratings their model was fitted on
    weight: float                  # share of the learned order in the key
    taste: dict[str, float] = field(default_factory=dict)   # user_taste()
    ages: AgeTaste | None = None                             # age_taste()
    activity: Activity | ActivityNow | None = None           # for TIME_FEATURES
    at: float | None = None                                  # their moment (epoch seconds)


@dataclass
class AgeTaste:
    """What a list says about release age (AGE_FEATURES): per rank.AGE_EDGES
    bucket the share of started titles watched at that age and their rating
    lift over the user's mean, pulled toward 0 by LONG_PRIOR pseudo-titles;
    `ref_year` is the year candidates are aged from."""
    share: np.ndarray
    lift: np.ndarray
    ref_year: int


# ------------------------------------------------------------- features --

def user_taste(entries: list[dict], store: ItemStore) -> dict[str, float]:
    """TASTE_FEATURES from a list's entries (mal_id, score, status), over
    the titles the user actually started (plan-to-watch says nothing about
    what they watch): the share of long series among them - 0 for someone
    who does not watch them at all -, how much better or worse than their
    own mean they rate them, and the share of them dropped; the last two
    pulled toward 0 by LONG_PRIOR pseudo-titles, so two ratings say little."""
    from .scorer import is_long_series
    started = [e for e in entries if e["status"] != "plan_to_watch"]
    if not started:
        return dict.fromkeys(TASTE_FEATURES, 0.0) | {"user_consensus": CONSENSUS_PRIOR[0],
                                                     "user_mainstream": MAINSTREAM_PRIOR[0]}
    long_ = [e for e in started if is_long_series(store.rows.get(e["mal_id"]) or {})]
    scores = [float(e["score"]) for e in started if e["score"] > 0]
    mean = float(np.mean(scores)) if scores else 0.0
    lift = sum(float(e["score"]) - mean for e in long_ if e["score"] > 0)
    n_rated = sum(1 for e in long_ if e["score"] > 0)
    return {"user_long_share": len(long_) / len(started),
            "user_long_lift": lift / (n_rated + LONG_PRIOR),
            "user_long_drop": sum(e["status"] == "dropped" for e in long_)
                              / (len(long_) + LONG_PRIOR),
            **consensus_taste(started, store)}


def consensus_taste(started: list[dict], store: ItemStore) -> dict[str, float]:
    """user_consensus: the correlation of the user's scores with MAL's mean
    over their rated titles; user_mainstream: the mean log10 popularity rank
    of the titles they started. Both pulled toward the sample's typical value
    by CONSENSUS_PRIOR / MAINSTREAM_PRIOR, so a short list says little."""
    pairs = [(float(e["score"]), m) for e in started if e["score"] > 0
             and (m := (store.rows.get(e["mal_id"]) or {}).get("mal_mean"))]
    c0, k = CONSENSUS_PRIOR
    c = c0
    if len(pairs) >= 3:
        a = np.array(pairs, dtype=float)
        if a[:, 0].std() > 1e-9 and a[:, 1].std() > 1e-9:
            c = (len(a) * float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]) + k * c0) / (len(a) + k)
    pops = [math.log10(max(p, 1)) for e in started
            if (p := (store.rows.get(e["mal_id"]) or {}).get("mal_popularity"))]
    m0, km = MAINSTREAM_PRIOR
    return {"user_consensus": c,
            "user_mainstream": (sum(pops) + km * m0) / (len(pops) + km)}


def age_taste(entries: list[dict], store: ItemStore, ref_year: int) -> AgeTaste:
    """AgeTaste from a list's entries (mal_id, score, status, at)."""
    from ..rank import AGE_EDGES, age_bucket
    k = len(AGE_EDGES) + 1
    n, lift, rated = np.zeros(k), np.zeros(k), np.zeros(k)
    scores = [float(e["score"]) for e in entries if e["score"] > 0]
    mean = float(np.mean(scores)) if scores else 0.0
    for e in entries:
        y = (store.rows.get(e["mal_id"]) or {}).get("season_year")
        if e["status"] == "plan_to_watch" or y is None or e.get("at") is None:
            continue
        b = age_bucket(e["at"].year - y)
        n[b] += 1
        if e["score"] > 0:
            lift[b] += float(e["score"]) - mean
            rated[b] += 1
    return AgeTaste(n / n.sum() if n.sum() else n, lift / (rated + LONG_PRIOR), ref_year)


def features(model, terms, order: list[int], ids: list[int], ctx_familiar, profile,
             n_scored: int, store: ItemStore, taste: dict[str, float] | None = None,
             names: tuple[str, ...] = FEATURES, ages: AgeTaste | None = None,
             activity: Activity | ActivityNow | None = None,
             at: float | None = None) -> np.ndarray:
    """The `names` features for the rows at `order` of a pool; `terms` is the
    pool's rank.OrderTerms (before any learned shift).

    The ranker learns from users scored with the identity calibration (1, 0).
    A served account has its own line, which would move the calibrated score,
    the risk parts scaled by its slope and the popularity prior (in standard
    deviations of the key) off the scale the ranker was trained on (audit
    2026-10-23, P1-1); they are put back on that scale here, so training and
    serving see the same numbers for the same predictions."""
    from ..rank import novelty
    timed = any(n in TIME_FEATURES for n in names)
    if timed and (activity is None or at is None):
        raise ValueError("a ranker with TIME_FEATURES needs the sample's activity and a moment")
    sid = [ids[k] for k in order]
    parts = model.risk_parts(sid, ctx_familiar)
    a = float(model.calibration[0]) if getattr(model, "calibration", None) else 1.0
    a = a if a > 1e-6 else 1.0
    shown = np.clip(terms.raw, 1.0, 10.0)
    ok = terms.ok
    sd = float(np.std((terms.shown + terms.rel)[ok])) if ok.any() else 0.0
    pop_scale = float(np.std((shown + terms.rel)[ok])) / sd if sd > 1e-9 else 1.0
    st, pe = model.um.predict_parts(sid) if model.um.inner is not None else (
        model.um.predict(sid), np.full(len(sid), np.nan))
    taste = taste or {}
    sig = _signals(model, sid) if any(n in SIGNAL_FEATURES for n in names) else {}
    if activity is not None and at is not None and timed:
        sig |= activity.features(sid, at)
    from ..rank import AGE_EDGES
    # column by column, each value the expression a row of it used to take
    # (per title from the store's columns), cast to float32 as that row was
    X = np.zeros((len(sid), len(names)), dtype=np.float32)
    if not sid:
        return X
    pos = store.positions(sid)
    ko = np.asarray(order)
    has_pe = ~np.isnan(pe)
    rows = store.rows
    genres = [(rows.get(m) or {}).get("mal_genres") or [] for m in sid]
    col: dict[str, Any] = {
        "shown": shown[ko], "rel_z": terms.z[ko], "pop_prior": terms.pop[ko] * pop_scale,
        "risk_long": parts["long"], "risk_disagree": parts["disagree"] / a,
        "risk_unfamiliar": parts["unfamiliar"], "risk_acclaim": parts["acclaim"] / a,
        "pred_pop": st, "pred_personal": np.where(has_pe, pe, st),
        "pred_gap": np.where(has_pe, pe - st, 0.0), "personal_share": terms.lam,
        "log_n": math.log1p(n_scored),
        "genre_fit": np.array([sum(profile.get(g, 0.0) for g in gs) / max(len(gs), 1)
                               for gs in genres], dtype=np.float64),
        "mal_mean": store.column("ltr.mal_mean", lambda r: r.get("mal_mean") or 7.0)[pos],
        "log_scorers": store.column(
            "ltr.log_scorers", lambda r: math.log1p(r.get("mal_num_scoring_users") or 0))[pos],
        "log_pop_rank": store.column(
            "ltr.log_pop_rank", lambda r: math.log10(max(r.get("mal_popularity") or 99999, 1))
        )[pos],
        "year": store.column("ltr.year", lambda r: r.get("season_year") or 2010)[pos],
        "episodes": store.column("ltr.episodes", lambda r: r.get("num_episodes") or 0)[pos],
        "novelty": store.column("ltr.novelty", lambda r: novelty(r.get("mal_popularity")))[pos],
        **taste}
    if ages is not None:
        y = store.column("ltr.season_year", lambda r: math.nan if r.get("season_year") is None
                         else r["season_year"])[pos]
        has_y = ~np.isnan(y)
        age = np.where(has_y, ages.ref_year - y, math.nan)
        b = np.searchsorted(AGE_EDGES, np.maximum(np.where(has_y, age, 0.0), 0.0), side="right")
        col["age"] = age
        col["user_age_share"] = np.where(has_y, ages.share[b], 0.0)
        col["user_age_lift"] = np.where(has_y, ages.lift[b], 0.0)
    for n, v in sig.items():
        col[n] = v
    for i, n in enumerate(names):
        X[:, i] = col.get(n, 0.0)
    return X


def _signals(model, sid: list[int]) -> dict[str, np.ndarray]:
    """SIGNAL_FEATURES for the titles `sid` from the user's fold-in; the two
    relevance parts z-scored over them, as their raw scale grows with the list."""
    fold = model.um.fold
    s = fold.signals(sid)
    ease = fold.ease_scores(sid)
    ok = ease is not None and bool(np.isfinite(ease).any())
    return {"sig_knn": s["knn"], "sig_mf": s["mf"], "sig_evidence": np.log1p(fold.evidence(sid)),
            "sig_cooc": _z(s["rel"]),
            "sig_ease": _z(np.where(np.isnan(ease), np.nanmin(ease), ease)) if ok
            else np.zeros(len(sid))}


def aired_by(start: dt.date | None, season_year: int | None, day: dt.date) -> bool:
    """Whether a title had begun airing by `day`: by its start date, without
    one by its season year (an earlier year)."""
    if start is not None:
        return start <= day
    return season_year is not None and season_year < day.year


def shortlist(terms) -> list[int]:
    return [k for k in np.argsort(-terms.key) if terms.ok[k]][:SHORTLIST]


def learned_shift(model, terms, ids: list[int], ctx: RankContext, store: ItemStore) -> np.ndarray:
    """What to add to the key so it orders by the mix: the shortlist by
    mean + sd * ((1 - w) z(key) + w z(ranker)), on the key's own scale, and
    everything below the shortlist after it, in its old order."""
    shift = np.zeros(len(ids))
    order = shortlist(terms)
    if len(order) < 3:
        return shift
    key = terms.key[order]
    names = tuple(ctx.ranker.meta.get("features") or BASE_FEATURES)
    s = ctx.ranker.predict(features(model, terms, order, ids, ctx.familiar, ctx.profile,
                                    ctx.n_scored, store, ctx.taste, names, ctx.ages,
                                    ctx.activity, ctx.at))
    w = ctx.weight
    mixed = float(np.mean(key)) + float(np.std(key)) * ((1 - w) * _z(key) + w * _z(s))
    shift[order] = mixed - key
    rest = np.zeros(len(ids), dtype=bool)
    rest[terms.ok] = True
    rest[order] = False
    if rest.any():
        gap = float(mixed.min()) - 1e-3 - float(terms.key[rest].max())
        if gap < 0:
            shift[rest] = gap
    return shift


# ------------------------------------------------------------- training --

def history_examples(seen: list[dict], cutoff, half_life: float | None = None
                     ) -> tuple[list[Example], list[Example], dict[int, float]]:
    """A list's entries as a user model's input: ratings, implicit ratings
    from unscored statuses, and the recency-weighted listed titles
    (`half_life` inf: every entry weighted equally, the long-memory model)."""
    cfg = settings()

    share = series_weights(e["mal_id"] for e in seen)

    def w(e):
        return recency_weight(e["at"], cutoff, half_life) * share.get(e["mal_id"], 1.0)
    scored = [Example(e["mal_id"], float(e["score"]), w(e), e["at"])
              for e in seen if e["score"] > 0]
    if len(scored) < 3:
        return scored, [], {}
    m = float(np.average([x.score for x in scored], weights=[x.weight for x in scored]))
    implicit = [Example(e["mal_id"], float(min(max(m + cfg.implicit_offsets[e["status"]], 1), 10)),
                        cfg.implicit_weight * w(e), e["at"])
                for e in seen if e["score"] == 0 and e["status"] in cfg.implicit_offsets]
    return scored, implicit, {e["mal_id"]: w(e) for e in seen}


def genre_mix(listed: dict[int, float], store: ItemStore) -> dict[str, float]:
    """surfaces.genre_profile on in-memory data."""
    mix: dict[str, float] = {}
    for m, w in listed.items():
        gs = (store.rows.get(m) or {}).get("mal_genres") or []
        for g in gs:
            mix[g] = mix.get(g, 0.0) + w / len(gs)
    tot = sum(mix.values()) or 1.0
    return {g: v / tot for g, v in mix.items()}


def _labels(sid: list[int], test: dict[int, float], mean: float,
            ipw: dict[int, float] | None = None, dislike: float = 0.0,
            dropped: frozenset[int] | set[int] = frozenset()) -> np.ndarray:
    """0 / 1 (rated at least their mean, 7+) / 2 (mean + 1.5, 9+); with
    `ipw` (title -> inverse-propensity weight) the gain (1 or 3) times the
    weight, in IPS_STEPS-ths, as an integer label for an identity gain table.

    With `dislike` > 0 a title the user went on to rate more than a point
    under their mean, or to drop, ranks below one they never rated: grades
    0 (disliked) / 1 (no rating, or in between) / 2 / 3, gains 0 / dislike /
    1 + dislike / 3 + dislike (label_gain; the integer labels in IPS_STEPS-
    ths with `ipw`). The plain labels count a title watched and hated the
    same as one never watched, so nothing taught the order to avoid it."""
    hi, ok, bad = max(mean + 1.5, 9.0), max(mean, 7.0), mean - 1.0
    lv = [2 if test.get(m, 0) >= hi else 1 if test.get(m, 0) >= ok else 0 for m in sid]
    if dislike > 0:
        hated = [m in dropped or (m in test and test[m] < bad) for m in sid]
        if ipw is None:
            return np.array([0 if h else v + 1 for v, h in zip(lv, hated)], dtype=np.int32)
        gain = (0.0, 1.0, 3.0)
        return np.array([0 if h else _clip_label(round((dislike + gain[v] * ipw.get(m, 1.0))
                                                       * IPS_STEPS))
                         for v, h, m in zip(lv, hated, sid)], dtype=np.int32)
    if ipw is None:
        return np.array(lv, dtype=np.int32)
    gain = (0, 1, 3)
    return np.array([0 if v == 0 else _clip_label(round(gain[v] * ipw.get(m, 1.0) * IPS_STEPS))
                     for v, m in zip(lv, sid)], dtype=np.int32)


def _clip_label(x: int) -> int:
    """np.clip(x, 1, IPS_MAX_LABEL) for one integer."""
    return min(max(x, 1), IPS_MAX_LABEL)


def age_balance(surface: str) -> float:
    """A tab's ranker_age_balance: Discover's the setting itself, Hidden
    Gems' gems_age_balance unless that is negative, Safe Bets'
    safe_bets_age_balance."""
    cfg = settings()
    if surface == "safe_bets":
        return cfg.safe_bets_age_balance
    if surface == "hidden_gems" and cfg.gems_age_balance >= 0:
        return cfg.gems_age_balance
    return cfg.ranker_age_balance


def ranker_ips(surface: str) -> float:
    """A tab's popularity correction of its labels: Discover's own
    discover_ranker_ips unless that is negative, else order_ranker_ips."""
    cfg = settings()
    if surface == "discover" and cfg.discover_ranker_ips >= 0:
        return cfg.discover_ranker_ips
    return cfg.order_ranker_ips


def age_weights(test: dict[int, float], mean: float, ages: AgeTaste | None, store: ItemStore,
                power: float) -> dict[int, float]:
    """Per liked future title (rated at least max(mean, 7)): (the habit share
    of its age bucket at the cutoff / the share of the liked future titles in
    that bucket) ** power, clipped to AGE_CLIP. Empty without a dated habit."""
    from ..rank import age_bucket
    if ages is None or not ages.share.sum():
        return {}

    def bucket(m: int) -> int | None:
        y = (store.rows.get(m) or {}).get("season_year")
        return None if y is None else age_bucket(ages.ref_year - y)
    liked = {m: b for m, s in test.items() if s >= max(mean, 7.0)
             if (b := bucket(m)) is not None}
    if not liked:
        return {}
    share = np.bincount(list(liked.values()), minlength=len(ages.share)) / len(liked)
    w = {b: float(np.clip((ages.share[b] / share[b]) ** power, *AGE_CLIP))
         for b in set(liked.values())}
    return {m: w[b] for m, b in liked.items()}


def inverse_propensity(pop: PopulationModel, pool: list[int], power: float) -> dict[int, float]:
    """(propensity / median) ** -power per pool title, clipped to IPS_CLIP;
    propensity = the share of the population's raters who rated it."""
    n = np.array([pop.n_raters[pop.index[m]] if m in pop.index else 0 for m in pool], dtype=float)
    p = (n + 1.0) / (n.max() + 2.0)
    w = np.clip((p / np.median(p)) ** -power, *IPS_CLIP)
    return dict(zip(pool, w.tolist()))


def train(pop: PopulationModel, stacker, store: ItemStore, pool: list[int],
          users: dict[int, list[dict]], seed: int = SEED,
          names: tuple[str, ...] | None = None, surface: str = "safe_bets",
          taken_pool: list[int] | None = None, relations: Relations | None = None,
          taken_ranker: OrderRanker | None = None,
          started: dict[int, dt.date] | None = None,
          activity: Activity | None = None,
          windows: list[tuple[dt.datetime, dt.datetime]] | None = None) -> OrderRanker:
    """One tab's ranker (train_tabs): `pool` is its eligible pool, `taken_pool`
    Safe Bets' for Discover."""
    return train_tabs(pop, stacker, store, {surface: (pool, taken_pool)}, users, seed, names,
                      relations, taken_ranker, started, activity, windows)[surface]


def mix_weight(surface: str, n_scored: int) -> float:
    """The learned order's share of `surface` for a list of `n_scored`
    ratings: the tab's setting (SURFACES), all of it in Safe Bets below
    config.order_ranker_short."""
    cfg = settings()
    w = getattr(cfg, SURFACES[surface])
    if surface == "safe_bets" and w > 0 and n_scored < cfg.order_ranker_short:
        return 1.0
    return w


def train_windows(end: dt.datetime) -> list[tuple[dt.datetime, dt.datetime]] | None:
    """The training windows (start, end) for rankers learned at `end`, newest
    first: ranker_train_windows of ranker_train_window_days each, back to
    back. None: each user's own split."""
    cfg = settings()
    if cfg.ranker_train_window_days <= 0:
        return None
    step = dt.timedelta(days=cfg.ranker_train_window_days)
    return [(end - (k + 1) * step, end - k * step) for k in range(max(1, cfg.ranker_train_windows))]


@dataclass
class _Queries:
    """One tab's training queries, as train_tabs collects them."""
    pool: list[int]
    taken_pool: list[int] | None
    key: dict
    ips: float
    ipw: dict[int, float] | None
    age_p: float
    Xs: list = field(default_factory=list)
    ys: list = field(default_factory=list)
    groups: list = field(default_factory=list)
    qusers: list = field(default_factory=list)
    n_pos: int = 0              # liked titles among the queries' candidates
    n_empty: int = 0            # queries left out for want of scorable titles


def train_tabs(pop: PopulationModel, stacker, store: ItemStore,
               tabs: dict[str, tuple[list[int], list[int] | None]],
               users: dict[int, list[dict]], seed: int = SEED,
               names: tuple[str, ...] | None = None, relations: Relations | None = None,
               taken_ranker: OrderRanker | None = None,
               started: dict[int, dt.date] | None = None,
               activity: Activity | None = None,
               windows: list[tuple[dt.datetime, dt.datetime]] | None = None
               ) -> dict[str, OrderRanker]:
    """Fit the rankers of `tabs` (tab -> its eligible pool, and Safe Bets'
    pool for Discover). `users` are lists the population model never saw
    (entries with mal_id, score, status, at). Each user is split in time;
    their older entries, cut to two of TRAIN_BUDGETS, make the query, the
    newer ratings the labels. Split, budgets and the fitted user model do not
    depend on the tab, so all tabs learn in one pass: each model is fitted
    once and keeps its predictions for the next tab (scorer.predict_ids) -
    the same rankers as one tab at a time, in two thirds of the time.
    With `windows` (start, end; train_windows) every user is cut at a
    window's start instead and what they rated before its end is the future,
    a query in each window they rated >= 3 titles in: every query at one
    moment, as lists are served.

    A query is the pool less the user's whole list but the test titles;
    with config.ranker_aired_only only the titles that had begun airing by
    the cutoff (`started`: start dates), what a tab could have shown then.
    `activity` (the population sample's) feeds TIME_FEATURES at each cutoff.
    Discover starts where Safe Bets ends: with a taken pool (Safe Bets')
    the hand-built Safe Bets top LIST_LIMIT leaves each Discover query.

    With `relations` (config.ranker_train_as_served) the query is what
    production offers at the cutoff instead: the pool less the list as it
    stood then - entries added later stay in, a later drop is a negative like
    any unrated title - and less what that list keeps out of the tab
    (recsys/pool.py: prerequisites, Up Next's continuations); Discover's
    Safe Bets top is ordered as served, with `taken_ranker` mixed in at
    order_ranker_weight; and each user draws from a random stream of their
    own. Measured no better (2026-10-24), so not the default."""
    t0 = time.time()
    cfg = settings()
    tab_names = {tab: names or feature_names(tab) for tab in tabs}
    dislike = cfg.ranker_dislike_gain
    if cfg.ranker_aired_only and started is None:
        raise ValueError("ranker_aired_only: train_tabs needs the titles' start dates")
    qs = {}
    for tab, (pool, taken_pool) in tabs.items():
        ips_p = ranker_ips(tab)
        qs[tab] = _Queries(pool, taken_pool, surface_key(tab), ips_p,
                           inverse_propensity(pop, pool, ips_p) if ips_p > 0 else None,
                           age_balance(tab))
    candidates = {m for q in qs.values() for m in (*q.pool, *(q.taken_pool or ()))}
    years = {m: (store.rows.get(m) or {}).get("season_year") for m in candidates}
    shared_rng = np.random.default_rng(seed + 11)
    # Every random draw is made here, in the serial order; the queries are
    # built by _tab_queries, on config.train_workers processes
    # (recsys/parallel.py), and taken in this order - the same rankers on
    # any number of them.
    work: list[_Query] = []
    for u in sorted(users):
        es = users[u]
        # what the user logged in bulk is no label but a title they knew and did
        # not go on to watch (recsys/backlog.py, config.ranker_skip_backlog)
        logged = backlog(es, cfg.ranker_skip_backlog)
        scored_all = [(e["mal_id"], float(e["score"]), e["at"]) for e in es
                      if e["score"] > 0 and e["mal_id"] not in logged]
        if len(scored_all) < 20:
            continue
        # as served: a stream of the user's own, so their split and budgets
        # do not move when other users join or leave the training set
        trng = user_rng("ltr", seed, u) if relations is not None else shared_rng
        if windows is not None:
            cuts = [(w0, t) for w0, w1 in windows
                    if len(t := [x for x in scored_all if w0 <= x[2] < w1]) >= 3]
        else:
            _, test_s, cutoff = split_user(scored_all, trng)
            cuts = [(cutoff, test_s)]
        mean = float(np.mean([s for _, s, _ in scored_all]))
        for cutoff, test_s in cuts:
            test_ids = {m for m, _, _ in test_s}
            test = {m: s for m, s, _ in test_s}
            history = [e for e in es if e["mal_id"] not in test_ids and e["at"] < cutoff]
            dropped = {e["mal_id"] for e in es if e["status"] == "dropped" and e["at"] >= cutoff
                       and e["mal_id"] not in logged}
            if relations is not None:
                listed = {e["mal_id"] for e in history} | relations.exclusions(history)
            else:
                # the whole list but the test titles - and but what the user went
                # on to log in bulk: known already, a candidate they did not go
                # on to watch, as the benchmark and production meet it
                listed = {e["mal_id"] for e in es} - test_ids - {
                    e["mal_id"] for e in es if e["mal_id"] in logged and e["at"] >= cutoff}
            if started is not None and cfg.ranker_aired_only:
                # what a tab could have shown then: neither a candidate nor, in
                # the age shares of the liked future (age_weights), a like
                day = cutoff.date()
                listed = listed | {m for m in candidates
                                   if not aired_by(started.get(m), years.get(m), day)}
                test = {m: s for m, s in test.items()
                        if aired_by(started.get(m), (store.rows.get(m) or {}).get("season_year"),
                                    day)}
            for budget in trng.choice(TRAIN_BUDGETS, 2, replace=False):
                if len(history) < budget:
                    continue
                seen = [history[i] for i in trng.permutation(len(history))[:budget]]
                work.append(_Query(u, cutoff, int(budget), len(history), seen, listed, test,
                                   dropped, mean))
    from . import parallel
    state = _TabState(pop, stacker, store,
                      {tab: (q.pool, q.taken_pool, q.key, q.ipw, q.age_p) for tab, q in qs.items()},
                      tab_names, dislike, relations, taken_ranker, activity,
                      {m: _row(store, m) for m in candidates})
    # as served, Discover's queries predict with Safe Bets' ranker (LightGBM,
    # OpenMP), which a forked worker can hang in: those stay in this process
    for w, res in zip(work, parallel.run(_tab_queries, work, state,
                                         n=1 if relations is not None else None)):
        if res is None:
            continue
        for (tab, q), r in zip(qs.items(), res):
            if r is None:
                continue            # a query that grades every title alike teaches nothing
            if r[0] == "empty":
                # nothing to order (met once, training on windows)
                if not q.n_empty:
                    log.warning("order ranker (%s): user %s at %s, %d of %d entries, "
                                "%d candidates, %d scorable: no query", tab, w.user,
                                w.cutoff.date(), w.budget, w.n_history, r[1], r[2])
                q.n_empty += 1
                continue
            _, X, y, n_pos = r
            q.n_pos += n_pos
            q.Xs.append(X)
            q.ys.append(y)
            q.groups.append(len(y))
            q.qusers.append(w.user)
    return {tab: _fit_ranker(q, tab, tab_names[tab], dislike, relations is not None, t0)
            for tab, q in qs.items()}


@dataclass
class _Query:
    """One training query as train_tabs draws it: a user's list cut at
    `cutoff` to `seen`, and what came after."""
    user: int
    cutoff: dt.datetime
    budget: int
    n_history: int
    seen: list[dict]
    listed: set[int]
    test: dict[int, float]
    dropped: set[int]
    mean: float


@dataclass
class _TabState:
    """What every training query reads (train_tabs); a worker inherits it."""
    pop: PopulationModel
    stacker: Any
    store: ItemStore
    tabs: dict[str, tuple]          # tab -> pool, taken pool, key, ipw, age_p
    names: dict[str, tuple[str, ...]]
    dislike: float
    relations: Relations | None
    taken_ranker: OrderRanker | None
    activity: Activity | None
    rows: dict[int, dict]           # _row() of every candidate, read only


def _tab_queries(s: _TabState, w: _Query) -> list | None:
    """Query `w` of every tab: None if the list is too thin to fit; per tab
    None (it grades every title alike), ("empty", candidates, scorable) or
    ("ok", X, y, positives)."""
    from .. import rank
    from .scorer import HybridScorer
    from .service import blend_mode, blend_opts
    cfg = settings()
    store, seen, cutoff, listed = s.store, w.seen, w.cutoff, w.listed
    sc, im, li = history_examples(seen, cutoff)
    if len(sc) < 5:
        return None
    um = fit_user(s.pop, s.stacker, store, sc, im, mode=blend_mode(len(sc)),
                  blend_of="personal", **blend_opts(), listed=li)
    scorer = HybridScorer(um, cfg.model_mode, {}, {}, (1.0, 0.0),
                          {e.mal_id: e.score for e in sc}, {})
    fam = {g for e in seen for g in ((store.rows.get(e["mal_id"]) or {})
                                     .get("mal_genres") or [])}
    taste, ages = user_taste(seen, store), age_taste(seen, store, cutoff.year)
    profile = genre_mix(li, store)
    out: list = []
    sb_terms = None             # Safe Bets' own (ids, terms), for Discover's taken pool
    for tab, (pool, taken_pool, key, ipw, age_p) in s.tabs.items():
        q_rows = [s.rows[m] for m in pool if m not in listed]
        if taken_pool is not None:
            sb_rows = [s.rows[m] for m in taken_pool if m not in listed]
            sb_ctx = (RankContext(s.taken_ranker, fam, profile, len(sc),
                                  mix_weight("safe_bets", len(sc)), taste, ages,
                                  s.activity, cutoff.timestamp())
                      if s.relations is not None and s.taken_ranker is not None
                      and cfg.order_ranker_weight > 0 else None)
            sb_ids = [r["mal_id"] for r in sb_rows]
            if sb_ctx is None and sb_terms is not None and sb_terms[0] == sb_ids:
                sb = sb_terms[1]                # the very call Safe Bets' query made
            else:
                sb = rank.order_terms(scorer, sb_rows, familiar=fam, learned=sb_ctx,
                                      **surface_key("safe_bets"))
            gone = {sb_rows[k]["mal_id"] for k in np.argsort(-sb.key)[:LIST_LIMIT]}
            q_rows = [r for r in q_rows if r["mal_id"] not in gone]
        terms = rank.order_terms(scorer, q_rows, familiar=fam, **key)
        ids = [r["mal_id"] for r in q_rows]
        if tab == "safe_bets":
            sb_terms = (ids, terms)
        order = shortlist(terms)
        if len(order) < 3:
            out.append(("empty", len(q_rows), int(terms.ok.sum())))
            continue
        X = features(scorer, terms, order, ids, fam, profile, len(sc), store, taste,
                     s.names[tab], ages, s.activity, cutoff.timestamp())
        weights = ipw
        if age_p > 0:
            aw = age_weights(w.test, w.mean, ages, store, age_p)
            weights = {m: (ipw or {}).get(m, 1.0) * aw.get(m, 1.0)
                       for m in (ids[k] for k in order)}
        y = _labels([ids[k] for k in order], w.test, w.mean, weights, s.dislike, w.dropped)
        if y.min() == y.max():
            out.append(None)
            continue
        out.append(("ok", X, y,
                    sum(1 for k in order if w.test.get(ids[k], 0) >= max(w.mean, 7.0))))
    return out


def _fit_ranker(q: _Queries, surface: str, names: tuple[str, ...], dislike: float,
                served: bool, t0: float) -> OrderRanker:
    """LightGBM's lambdarank on one tab's queries, a fifth of the users kept
    for early stopping."""
    import lightgbm as lgb
    X, y = np.vstack(q.Xs), np.concatenate(q.ys)
    log.info("order ranker (%s): %d queries, %d candidates, %d positives, %d without "
             "scorable titles [%.0fs]", surface, len(q.groups), len(y), q.n_pos, q.n_empty,
             time.time() - t0)
    users_q = sorted(set(q.qusers))
    val_u = set(users_q[::5])
    tr = [k for k, u in enumerate(q.qusers) if u not in val_u]
    va = [k for k, u in enumerate(q.qusers) if u in val_u]
    ofs = np.cumsum([0] + q.groups)

    def take(idx):
        return (np.vstack([X[ofs[k]:ofs[k + 1]] for k in idx]),
                np.concatenate([y[ofs[k]:ofs[k + 1]] for k in idx]), [q.groups[k] for k in idx])
    Xt, yt, gt = take(tr)
    Xv, yv, gv = take(va)
    params = dict(LGBM)
    long_fit = settings().ranker_long_fit
    if long_fit:
        params["n_estimators"] = LONG_FIT_TREES
    if q.ipw is not None or q.age_p > 0:
        params["label_gain"] = [k / IPS_STEPS for k in range(IPS_MAX_LABEL + 1)]
    elif dislike > 0:
        params["label_gain"] = [0.0, dislike, 1.0 + dislike, 3.0 + dislike]
    ranker = lgb.LGBMRanker(**params)
    ranker.fit(Xt, yt, group=gt, eval_set=[(Xv, yv)], eval_group=[gv],
               eval_at=[50] if long_fit else [10, 50],
               callbacks=[lgb.early_stopping(LONG_FIT_PATIENCE if long_fit else 50,
                                             verbose=False)])
    log.info("order ranker (%s): %d trees", surface, int(ranker.best_iteration_ or 0))
    gain = ranker.booster_.feature_importance("gain")
    tot = float(gain.sum()) or 1.0
    meta = {"users": len(users_q), "queries": len(q.groups), "candidates": len(y),
            "positives": q.n_pos, "trees": int(ranker.best_iteration_ or 0),
            "gain": {n: round(float(v) / tot, 4) for n, v in zip(names, gain)},
            "features": list(names), "settings": fingerprint(), "surface": surface,
            "ips": q.ips, "age_balance": q.age_p, "dislike_gain": dislike,
            "pool": "production" if served else "eligible",
            "seconds": round(time.time() - t0, 1)}
    return OrderRanker(ranker.booster_.model_to_string(num_iteration=ranker.best_iteration_),
                       meta)


def _row(store: ItemStore, m: int) -> dict:
    r = store.rows[m]
    return {"mal_id": m, "title": r.get("title"), "franchise_id": r.get("franchise_id") or m,
            "mal_mean": r.get("mal_mean"), "mal_popularity": r.get("mal_popularity"),
            "known_franchise": False, "format_class": r.get("format_class")}


def safe_bets_pool(store: ItemStore, derived: frozenset[int] | set[int]) -> list[int]:
    """What eligible_candidates allows for Safe Bets, from the item store."""
    return surface_pool(store, derived, "safe_bets")


# ------------------------------------------------------------ database --

_cache: dict[str, tuple[int, OrderRanker]] = {}      # surface -> (id, ranker)
_missing_warned: set[str] = set()                    # tabs context_for has warned about


def stacker_lists(max_users: int = 2400) -> dict[int, list[dict]]:
    """The active population model's stacker users (the role hash of
    service.fit_global) with whole lists, at most `max_users`."""
    from ..db import query
    ids = [r["id"] for r in query(
        "SELECT id FROM cf_user WHERE state='done' AND n_scored >= 20 ORDER BY id")]
    ids = [u for u in ids if unit_hash("role", 0, u) < 0.15][:max_users]
    out: dict[int, list[dict]] = {u: [] for u in ids}
    for r in query("""
            SELECT r.user_id, r.mal_id, r.score, r.status,
                   coalesce(r.finished_at::timestamptz, r.updated_at) AS at
              FROM cf_rating r WHERE r.user_id = ANY(%s) AND r.updated_at IS NOT NULL
             ORDER BY r.user_id, 5, r.mal_id""", (ids,)):
        out[r["user_id"]].append({"mal_id": r["mal_id"], "score": r["score"],
                                  "status": r["status"], "at": r["at"]})
    return out


def surface_pool(store: ItemStore, derived: frozenset[int] | set[int], surface: str) -> list[int]:
    """What eligible_candidates allows for `surface`, from the item store
    (Hidden Gems: in its pool as well, recsys/popularity.py)."""
    from ..surfaces import SPECS
    n = SPECS[surface].min_scorers
    out = [m for m, r in store.rows.items()
           if (r.get("mal_num_scoring_users") or 0) >= n
           and r.get("format_class") == "main" and r.get("nsfw") in (None, "white")
           and r.get("status") != "not_yet_aired" and m not in derived]
    if surface == "hidden_gems":
        from ..config import settings
        from .popularity import gem_ids
        gems = gem_ids(settings().gems_popularity)
        out = [m for m in out if m in gems]
    return out


def train_for_active(max_users: int = 2400, surfaces: tuple[str, ...] = ("safe_bets",)
                     ) -> list[dict]:
    """Train rankers for the active population model's `surfaces` and store
    them: in one pass (train_tabs), or one tab at a time in the given order
    when trained as served, as Discover's queries then read Safe Bets' stored
    ranker."""
    from ..db import one, query
    from ..surfaces import derived_ids, sequel_ids
    from .pool import relations
    from .service import active_global, item_store
    row = one("SELECT id FROM global_model WHERE active")
    gm = active_global()
    if row is None or gm is None:
        raise RuntimeError("no active population model")
    store = item_store()
    users = stacker_lists(max_users)
    # what the tabs never show is no candidate to learn from: side stories,
    # recaps and, since 2026-11-06, every sequel (surfaces.known_story_ids) -
    # a third of the titles people went on to like, with the high MAL score
    # and co-occurrence of a story they already follow
    derived = derived_ids() | sequel_ids()
    tabs = {s: (surface_pool(store, derived, s),
                safe_bets_pool(store, derived) if s == "discover" else None) for s in surfaces}
    started = {r["mal_id"]: r["start_date"]
               for r in query("SELECT mal_id, start_date FROM anime WHERE start_date IS NOT NULL")}
    activity = sample_activity() if settings().ranker_time_features else None
    windows = train_windows(dt.datetime.now(dt.UTC))
    if not settings().ranker_train_as_served:
        return [_store_ranker(row["id"], s, r) for s, r in train_tabs(
            gm.pop, gm.stacker, store, tabs, users, started=started, activity=activity,
            windows=windows).items()]
    out = []
    main = {m for m, r in store.rows.items() if r.get("format_class") == "main"}
    for s, (pool, taken) in tabs.items():
        r = train(gm.pop, gm.stacker, store, pool, users, surface=s, taken_pool=taken,
                  relations=relations(main, set(pool) | set(taken or ())),
                  taken_ranker=active_ranker("safe_bets") if taken is not None else None,
                  started=started, activity=activity, windows=windows)
        out.append(_store_ranker(row["id"], s, r))
    return out


def _store_ranker(gid: int, surface: str, ranker: OrderRanker) -> dict:
    from psycopg.types.json import Jsonb

    from ..db import conn, returned
    with conn() as c, c.cursor() as cur:
        cur.execute("INSERT INTO order_ranker (global_model_id, surface, meta, artifact)"
                    " VALUES (%s,%s,%s,%s) RETURNING id",
                    (gid, surface, Jsonb(ranker.meta), ranker.dumps()))
        rid = returned(cur)["id"]
        # the newest two per population model and tab are plenty
        cur.execute("DELETE FROM order_ranker WHERE global_model_id=%s AND surface=%s"
                    " AND id NOT IN (SELECT id FROM order_ranker WHERE global_model_id=%s"
                    "  AND surface=%s ORDER BY id DESC LIMIT 2)",
                    (gid, surface, gid, surface))
        c.commit()
    log.info("order ranker %s (%s) for population model %s: %s", rid, surface, gid, ranker.meta)
    return {"id": rid, "global_model_id": gid, **ranker.meta}


_CURRENT = """SELECT id FROM order_ranker WHERE global_model_id =
                 (SELECT id FROM global_model WHERE active) AND meta->>'settings' = %s
                 AND surface = %s
               ORDER BY id DESC LIMIT 1"""


def enabled_surfaces() -> list[str]:
    """The tabs whose learned order is switched on."""
    cfg = settings()
    return [s for s, k in SURFACES.items() if getattr(cfg, k) > 0]


def has_ranker(surface: str = "safe_bets") -> bool:
    """Whether the active population model has a ranker for `surface`
    trained under the current ranking settings."""
    from ..db import one
    return one(_CURRENT, (fingerprint(), surface)) is not None


def active_ranker(surface: str = "safe_bets") -> OrderRanker | None:
    """The newest ranker of the active population model for `surface`,
    trained under the current ranking settings, if there is one."""
    from ..db import one, require_one
    row = one(_CURRENT, (fingerprint(), surface))
    if row is None:
        return None
    if _cache.get(surface, (None, None))[0] != row["id"]:
        blob = require_one("SELECT artifact FROM order_ranker WHERE id=%s", (row["id"],))
        _cache[surface] = (row["id"], OrderRanker.loads(bytes(blob["artifact"])))
    return _cache[surface][1]


def context_for(user_id: int, model, surface: str = "safe_bets") -> RankContext | None:
    """The ranker context for a user's build of `surface`, or None when that
    tab has no learned order (SURFACES), it is off, the model is not the
    hybrid one or the active population model has no ranker for it."""
    if surface not in SURFACES:
        return None
    w = getattr(settings(), SURFACES[surface])
    from .scorer import HybridScorer
    if w <= 0 or not isinstance(model, HybridScorer):
        return None
    ranker = active_ranker(surface)
    if ranker is None:
        if surface not in _missing_warned:
            # switched on but nothing to serve: the tab silently falls back to
            # its hand-built order until `malrec ranker train` has run (e.g.
            # after a setting in FINGERPRINT_SETTINGS changed)
            _missing_warned.add(surface)
            log.warning("%s: learned order switched on, but the active population model has"
                        " no ranker for the current settings (%s); hand-built order until"
                        " `malrec ranker train`", surface, fingerprint())
        return None

    from ..db import query
    from ..rank import familiar_genres
    from ..surfaces import genre_profile
    from .service import item_store
    entries = query("SELECT mal_id, score, status,"
                    " coalesce(finished_at::timestamptz, updated_at) AS at"
                    " FROM list_entry WHERE user_id=%s", (user_id,))
    store = item_store()
    now = dt.datetime.now(dt.UTC)
    timed = any(n in TIME_FEATURES for n in ranker.meta.get("features") or ())
    return RankContext(ranker, familiar_genres(user_id), genre_profile(user_id),
                       len(model._scores), mix_weight(surface, len(model._scores)),
                       user_taste(entries, store),
                       age_taste(entries, store, now.year),
                       activity_now() if timed else None, now.timestamp())
