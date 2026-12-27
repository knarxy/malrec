"""Adapter that lets the hybrid model drop into the existing ranking code.

rank.py and surfaces.py were written against TasteModel: `predict(rows)`,
`calibrate(raw)`, `metrics`, `params`. HybridScorer offers the same surface,
plus `explain()` - which replaces coefficient-only drivers with reasons that
come from the population layer too ("because you rated X", backed by real
co-ratings rather than a hand-curated recommendation list).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..rank import CONSENSUS_FEATURES, _label
from .cf import knn_contributors
from .hybrid import STACK_FEATURES, UserModel

# How each stack input reads to a person. Sign-dependent ones are resolved in
# _stack_label.
_STACK_LABELS = {
    "bias": "loved by those who've seen it",
    "knn": "similar to shows you rated highly",
    "knn_x_support": "similar to shows you rated highly",
    "mf": "fits your taste profile",
    "mal_c": "highly rated on MyAnimeList",
    "al_c": "highly rated on AniList",
}
# MAL lists demographics among the genres; they say who it is marketed to,
# not what it is, so they never make a title "unfamiliar".
DEMOGRAPHICS = frozenset({"Shounen", "Seinen", "Shoujo", "Josei", "Kids"})
LONG_EPISODES = 50


def is_long_series(row: dict, year: int | None = None) -> bool:
    """50+ episodes, or still airing three or more years after it began
    (MAL lists such a series with 0 episodes until it ends)."""
    import datetime as dt
    if (row.get("num_episodes") or 0) >= LONG_EPISODES:
        return True
    year = year or dt.datetime.now(dt.UTC).year
    return (not row.get("num_episodes") and row.get("status") == "currently_airing"
            and (row.get("season_year") or year) <= year - 3)


# Stack inputs that say nothing about this particular user.
_STACK_CONSENSUS = {"bias", "mal_c", "al_c", "pop", "drop", "polar"}

# Titles the two predictions' spreads are measured on for the disagreement
# risk (HybridScorer.disagreement): the most-scored main titles not rated by
# the user, at most this many.
DISAGREE_REF = 500


@dataclass(frozen=True)
class DisagreeRef:
    m_st: float
    s_st: float
    m_pe: float
    s_pe: float
    rho: float


def reference_titles(store) -> list[int]:
    """Main-format titles by MAL scorers, most first (cached on the store);
    the first DISAGREE_REF + a long list's rated titles are enough."""
    ref = getattr(store, "_disagree_titles", None)
    if ref is None:
        rows = store.rows
        ref = sorted((m for m, r in rows.items() if r.get("format_class") == "main"),
                     key=lambda m: -(rows[m].get("mal_num_scoring_users") or 0))
        ref = ref[:DISAGREE_REF * 8]
        store._disagree_titles = ref
    return ref


def _stack_label(name: str, value: float) -> str | None:
    if name == "pop":
        return "a popular title" if value < 0 else "under the radar"
    return _STACK_LABELS.get(name)


# Labels that name a reason in its favourable direction; a negative
# contribution under one of them reads as its opposite ("− fits your taste
# profile" would say the reverse of what it means).
_NEGATED = {
    "better liked by viewers with your taste": "less liked by viewers with your taste",
    "matches your tag profile": "tags unlike your favourites",
    "loved by those who've seen it": "mixed reception from those who've seen it",
    "highly rated on MyAnimeList": "modest MyAnimeList score",
    "highly rated on AniList": "modest AniList score",
    "recommended alongside shows you rate highly": "rarely recommended alongside your favourites",
}


# A reason in "Why this?" moves its side by at least this much: anything
# smaller is lost in the rounding of the score a card shows.
REASON_MIN = 0.05


def signed_label(label: str, value: float) -> str:
    return _NEGATED.get(label, label) if value < 0 else label


# The population's readings of the user's own ratings, as one reason
# (HybridScorer.taste_lift).
TASTE_INPUTS = ("knn", "knn_x_support", "mf")
TASTE_LIFT = "better liked by viewers with your taste"


class HybridScorer:
    kind = "hybrid"

    def __init__(self, um: UserModel, mode: str, params: dict, metrics: dict,
                 calibration: tuple[float, float], scores: dict[int, float],
                 titles: dict[int, str], list_calibration: tuple[float, float] | None = None):
        self.um = um
        self.algo = mode
        self.params = params
        self.metrics = metrics
        self.calibration = calibration
        # the number shown on list cards, for accounts calibrated from the
        # population (see service.fit_size_calibration); ranking never uses it
        self.list_calibration = list_calibration
        self.baseline = um.fold.mu
        self._scores = scores          # the user's own ratings, for "you rated X 9"
        self._titles = titles

    # ------------------------------------------------ TasteModel interface --

    def predict(self, rows: list[dict]) -> np.ndarray:
        return self.um.predict([r["mal_id"] for r in rows])

    def risk_penalty(self, ids: list[int], familiar: set[str] | None = None) -> np.ndarray:
        """Order-key penalty in display points for a pick the user's own
        history does not back up: the sum of risk_parts."""
        return sum(self.risk_parts(ids, familiar).values(), np.zeros(len(ids)))

    def risk_parts(self, ids: list[int], familiar: set[str] | None = None
                   ) -> dict[str, np.ndarray]:
        """The risk penalty by reason (experiments/exp_toplist.py).

        Scaled by the trust in the personal model (personal share /
        blend_lam_max), so thin lists, where it is weak, are left alone:
          disagree    disagreement_penalty per point the population layer is
                      more optimistic than the personal model
          unfamiliar  unfamiliar_genre_penalty for a genre absent from
                      `familiar` (the genres on the user's whole list)
          acclaim     acclaim_penalty per point of the personal model's lift
                      over the user's average rated title that comes from the
                      acclaim columns (MAL/AniList score, popularity,
                      favourites), fading as rated titles of the user's
                      vouch for it through co-ratings: e0 / (e0 + evidence)
        At every list size:
          long        long_series_penalty for 50+ episodes, or a series that
                      has been airing for three years or more (MAL gives those
                      0 episodes: Detective Conan, Crayon Shin-chan were thin
                      lists' Hidden Gems)
        """
        import datetime as dt

        from ..config import settings
        cfg = settings()
        zero = np.zeros(len(ids))
        out = {"long": zero, "disagree": zero, "unfamiliar": zero, "acclaim": zero}
        # the store only when a title's own facts are asked for, as before
        pos = (self.um.store.positions(ids) if cfg.unfamiliar_genre_penalty > 0
               or cfg.long_series_penalty > 0 else np.zeros(0, dtype=np.intp))
        if cfg.long_series_penalty > 0:
            # is_long_series per title, from the store's flags for this year
            out["long"] = cfg.long_series_penalty * self.um.store.long_series(
                dt.datetime.now(dt.UTC).year)[pos].astype(np.float64)
        if self.um.mode not in ("sized", "blend") or self.um.inner is None:
            return out
        trust = min(1.0, float(self.um.lam) / max(cfg.blend_lam_max, 1e-6))
        if trust <= 0:
            return out
        slope = float(self.calibration[0])
        if cfg.disagreement_penalty > 0:
            st, pe = self.um.predict_parts(ids)
            gap = np.nan_to_num(np.maximum(self.disagreement(st, pe, cfg.disagreement_scale),
                                           0.0), nan=0.0)
            out["disagree"] = trust * cfg.disagreement_penalty * slope * gap
        if cfg.unfamiliar_genre_penalty > 0 and familiar is not None:
            # a genre (not a demographic) absent from `familiar`
            store = self.um.store
            genres, n = store.content().genres, len(store.rows)
            fam = frozenset(familiar)
            out["unfamiliar"] = trust * cfg.unfamiliar_genre_penalty * np.array([
                float(k < n and not genres[k] <= fam) for k in pos.tolist()])
        if cfg.acclaim_penalty > 0:
            lift = np.maximum(self.acclaim_lift(ids), 0.0)
            e0 = cfg.acclaim_evidence_e0
            fade = e0 / (e0 + self.um.fold.evidence(ids)) if e0 > 0 else 1.0
            out["acclaim"] = trust * cfg.acclaim_penalty * slope * lift * fade
        return out

    def disagreement(self, st: np.ndarray, pe: np.ndarray, scale: str) -> np.ndarray:
        """How much more optimistic the population layer is than the personal
        model, in the population's points (risk_parts keeps the positive part).
          raw    st - pe
          z      each in its own spread over reference titles (DisagreeRef):
                 (z(st) - z(pe)) * sd(st) - the ridge's predictions spread a
                 third as wide, so raw calls every title the population rates
                 high a disagreement (audit 2026-10-23, P1-10)
          resid  against what the personal model says on average at that
                 population z: (rho z(st) - z(pe)) * sd(st)"""
        if scale == "raw":
            return st - pe
        ref = self.disagree_ref()
        if ref is None:
            return np.zeros(len(st))
        zs, zp = (st - ref.m_st) / ref.s_st, (pe - ref.m_pe) / ref.s_pe
        if scale == "resid":
            zs = ref.rho * zs
        return (zs - zp) * ref.s_st

    def disagree_ref(self) -> DisagreeRef | None:
        """Both predictions on the DISAGREE_REF most-scored titles the user
        has not rated (cached): the same for every call, whatever ids it gets -
        the "Why this?" panel asks for one title, a list build for thousands.
        None without a personal model."""
        if getattr(self, "_disagree_ref", False) is False:
            self._disagree_ref = None
            st, pe = self.um.predict_parts(self._reference_ids())
            ok = ~(np.isnan(st) | np.isnan(pe))
            if ok.sum() >= 20 and st[ok].std() > 1e-6 and pe[ok].std() > 1e-6:
                st, pe = st[ok], pe[ok]
                self._disagree_ref = DisagreeRef(
                    float(st.mean()), float(st.std()), float(pe.mean()), float(pe.std()),
                    float(np.corrcoef(st, pe)[0, 1]))
        return self._disagree_ref

    def _reference_ids(self) -> list[int]:
        """The DISAGREE_REF most-scored titles the user has not rated."""
        rated = getattr(self, "_scores", {})
        return [m for m in reference_titles(self.um.store) if m not in rated][:DISAGREE_REF]

    def taste_lift(self, mal_id: int) -> float:
        """How much better viewers who rate like this user take the title than
        viewers do on average, in the population's points: its kNN and matrix
        factorisation terms, against what they come to on the well-known
        titles the user has not rated.

        Their zero is not neutral. Both start from how far the user's ratings
        lie from their mean plus the title's bias, and that mean already holds
        the good titles they mostly watch: the terms are negative on the
        median title for all 20 accounts, by 0.06 to 1.1 points (2026-12-27).
        Read from zero, two of three top picks were "outside your usual taste"
        or "unlike shows you rated highly". Only the reason is read this way:
        the stacker is fitted on the terms as they are."""
        j = [STACK_FEATURES.index(n) for n in TASTE_INPUTS]
        known = STACK_FEATURES.index("known")

        def terms(ids: list[int]) -> np.ndarray:
            S = self.um.stack_inputs(ids)
            return (S[:, j] @ self.um.stacker.coef_[j])[S[:, known] > 0]
        own = terms([mal_id])
        if not len(own):                # too few raters for either
            return 0.0
        usual = self.__dict__.get("_usual_taste")
        if usual is None:
            ref = terms(self._reference_ids())
            usual = self._usual_taste = float(np.median(ref)) if len(ref) else 0.0
        return float(own[0]) - usual

    def acclaim_lift(self, ids: list[int]) -> np.ndarray:
        """Per item, the part of the personal model's prediction above the
        user's average rated title that comes from the acclaim columns
        (CONSENSUS_FEATURES). Zero without a personal ridge."""
        out = np.zeros(len(ids))
        p = self.personal if getattr(self.um.inner, "ridge", None) is not None else None
        if p is None or p.vocab is None or p.ridge is None:
            return out
        names = list(p.vocab.names)
        coef = np.asarray(p.ridge.coef_, dtype=float)
        if getattr(self, "_acclaim_ref", None) is None:
            rated_ids = [m for m, v in self._scores.items() if v > 0]
            rated = p._known(rated_ids)
            self._acclaim_ref = (p._features_ids(rated, rated_ids).mean(0) if rated
                                 else None)
        known = p._known(ids)
        if self._acclaim_ref is None or not known:
            return out
        cons = np.array([n in CONSENSUS_FEATURES for n in names]
                        + [False] * (len(coef) - len(names)))
        D = (p._features_ids(known, ids) - self._acclaim_ref) * coef
        pos = {m: k for k, m in enumerate(ids)}
        for m, d in zip(known, D):
            out[pos[m]] = d[cons].sum()
        return out

    def predict_ids(self, ids: list[int]) -> np.ndarray:
        """The raw prediction per title, kept: a title's does not depend on
        what else is asked with it, and the tabs (Discover's Safe Bets list,
        the learned orders' training) ask for the same pool again and again."""
        known = self.__dict__.setdefault("_predicted", {})
        new = [m for m in dict.fromkeys(ids) if m not in known]
        if new:
            known.update(zip(new, self.um.predict(new).tolist()))
        return np.array([known[m] for m in ids], dtype=float)

    def calibrate(self, raw) -> np.ndarray:
        a, b = self.calibration
        return np.clip(a * np.asarray(raw, dtype=float) + b, 1.0, 10.0)

    def calibrate_list(self, raw) -> np.ndarray:
        """What a list card shows. Same order as calibrate()."""
        if self.list_calibration is None:
            return self.calibrate(raw)
        a, b = self.list_calibration
        return np.clip(a * np.asarray(raw, dtype=float) + b, 1.0, 10.0)

    def relevance(self, ids: list[int]) -> np.ndarray:
        return self.um.relevance(ids)

    def rows(self, ids: list[int]) -> list[dict]:
        src = self.um.inner if self.um.inner is not None else self.um
        return src.rows(ids)

    @property
    def personal_share(self) -> float:
        """Share of the prediction that comes from the personal model."""
        m = self.um.mode
        if m in ("blend", "sized"):
            return float(self.um.lam)
        return 0.0 if m == "stack" else 1.0

    @property
    def ranking_share(self) -> float:
        """The share the ranking dials work from (config.ranking_share_n0):
        the blend's personal share, or list size on a fixed curve."""
        from ..config import settings
        from .hybrid import size_weight
        n0 = settings().ranking_share_n0
        if n0 <= 0:
            return self.personal_share
        return size_weight(sum(1 for v in self._scores.values() if v > 0), n0, 15.0)

    @property
    def personal(self) -> UserModel | None:
        """The ridge-bearing part: itself, or the inner model of a blend."""
        um = self.um.inner if self.um.mode in ("blend", "sized") else self.um
        return um if um is not None and um.ridge is not None else None

    @property
    def estimator(self):
        p = self.personal
        return p.ridge if p is not None else None

    @property
    def vocab(self):
        p = self.personal
        return p.vocab if p is not None else None

    # ---------------------------------------------------------- explanation --

    def _side_contributions(self, ids: list[int], rows: list[dict]
                            ) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
        """Per item, label -> contribution within each side's own prediction,
        unweighted: (population stack, personal ridge). A side not in use
        gives empty dicts."""
        um = self.um
        lam = um.lam if um.mode in ("blend", "sized") else (0.0 if um.mode == "stack" else 1.0)
        stack_out: list[dict[str, float]] = [{} for _ in ids]
        pers_out: list[dict[str, float]] = [{} for _ in ids]
        if um.mode in ("blend", "sized", "stack"):
            S = um.stack_inputs(ids)
            C = S * um.stacker.coef_
            for k in range(len(ids)):
                for j, name in enumerate(STACK_FEATURES):
                    label = _stack_label(name, S[k, j])
                    if label:
                        stack_out[k][label] = stack_out[k].get(label, 0.0) + C[k, j]
        p = self.personal
        if p is not None and p.ridge is not None and p.vocab is not None and lam > 0:
            X = p._features(rows)
            coef = np.asarray(p.ridge.coef_, dtype=float)
            names = p.vocab.names
            C = X * coef
            for k in range(len(ids)):
                for j in np.nonzero(C[k])[0]:
                    label = _label(names[j], float(X[k, j]))
                    if label:
                        pers_out[k][label] = pers_out[k].get(label, 0.0) + C[k, j]
        return stack_out, pers_out

    def _contributions(self, ids: list[int], rows: list[dict]) -> list[dict[str, float]]:
        """Per item: label -> contribution to the final score, from both the
        population stack and the personal ridge, weighted by their share."""
        um = self.um
        lam = um.lam if um.mode in ("blend", "sized") else (0.0 if um.mode == "stack" else 1.0)
        share = 1.0 - lam if um.mode in ("blend", "sized") else 1.0
        stack, pers = self._side_contributions(ids, rows)
        out: list[dict[str, float]] = [{} for _ in ids]
        for k in range(len(ids)):
            for lbl, v in stack[k].items():
                out[k][lbl] = out[k].get(lbl, 0.0) + v * share
            for lbl, v in pers[k].items():
                out[k][lbl] = out[k].get(lbl, 0.0) + v * lam
        return out

    def explain(self, ids: list[int], novelty: list[float] | None = None,
                relevance: list[float] | None = None) -> list[list[dict]]:
        rows = self.rows(ids)
        by_id = {r["mal_id"]: r for r in rows}
        known = [m for m in ids if m in by_id]
        contribs = dict(zip(known, self._contributions(known, [by_id[m] for m in known])))

        # distinctive = above what the average candidate gets for that reason
        labels = {lbl for c in contribs.values() for lbl in c}
        mean = {lbl: float(np.mean([c.get(lbl, 0.0) for c in contribs.values()]))
                for lbl in labels} if contribs else {}
        consensus_labels = {_STACK_LABELS.get(n) for n in _STACK_CONSENSUS} | {
            _label(n) for n in CONSENSUS_FEATURES} | {"a popular title", "under the radar"}
        # `novelty` no longer decides the deep-cut flag (kept for the callers)
        from .popularity import deep_cut_ids
        deep = deep_cut_ids()

        out = []
        for k, m in enumerate(ids):
            reasons: list[dict] = []
            for rid, _ in knn_contributors(self.um.fold, m, top=3):
                sc = self._scores.get(rid)
                if sc is not None and sc > self.um.fold.mu:
                    reasons.append({"kind": "because_you_liked",
                                    "title": self._titles.get(rid, str(rid)), "your_score": sc})
            row = by_id.get(m)
            if row is not None:
                tags = [t for t, r in sorted(zip(row.get("tag_names") or [],
                                                 row.get("tag_ranks") or []),
                                             key=lambda x: -x[1]) if r >= 60][:4]
                if tags:
                    reasons.append({"kind": "tags", "tags": tags})
            c = contribs.get(m)
            if c:
                total = sum(abs(v) for v in c.values()) or 1.0
                acclaim = sum(abs(v) for lbl, v in c.items() if lbl in consensus_labels)
                items = sorted(((lbl, v - mean.get(lbl, 0.0), v) for lbl, v in c.items()),
                               key=lambda x: -x[1])
                picked = [{"label": lbl, "weight": round(float(v), 3),
                           "personal": lbl not in consensus_labels}
                          for lbl, dv, v in items if dv > 0.01][:4]
                # The relevance bonus shapes the order but is not part of the
                # predicted score, so it is reported separately - and only when
                # it was a real reason this title made the list.
                if relevance is not None and k < len(relevance) and relevance[k] > 0.25:
                    picked.insert(0, {"label": "common on lists like yours",
                                      "weight": round(float(relevance[k]), 3),
                                      "personal": True})
                    picked = picked[:4]
                if picked:
                    linked = any(r["kind"] == "because_you_liked" for r in reasons) or any(
                        i["label"] == "common on lists like yours" for i in picked)
                    reasons.append({"kind": "drivers", "items": picked,
                                    "personal_share": round(1 - acclaim / total, 3),
                                    "has_affinity": linked})
            # a deep cut by the Hidden Gems pool's rule, never what is airing
            # or just began (popularity.deep_cut_ids; raw popularity flagged
            # nearly every new show)
            if m in deep:
                reasons.append({"kind": "deep_cut"})
            out.append(reasons)
        return out


    def breakdown(self, mal_id: int, on_list: bool = True) -> dict | None:
        """Everything behind one prediction, for the "Why this?" panel:
        your average, what the population layer and the personal model each
        predict, what moves each and how they are weighted, the calibration
        to the shown score, and the rated titles that vouch for it through
        real co-ratings."""
        rows = self.rows([mal_id])
        if not rows:
            return None
        um = self.um
        raw = float(self.predict_ids([mal_id])[0])
        if math.isnan(raw):
            return None
        lam = self.personal_share
        stack = float(um.stack([mal_id])[0])
        personal = None
        p = self.personal
        if p is not None and lam > 0:
            personal = float(p._predict_known(rows)[0])
        liked = [{"mal_id": int(rid), "title": self._titles.get(rid, str(rid)),
                  "your_score": self._scores.get(rid), "weight": round(float(w), 3)}
                 for rid, w in knn_contributors(um.fold, mal_id, top=5)
                 if self._scores.get(rid) is not None]
        a, b = (self.list_calibration if on_list and self.list_calibration
                else self.calibration)
        # what the line was fitted on, for the panel's sentence: the user's own
        # newest ratings, or population users with a list this long
        # (train_hybrid; the list map is always the population's)
        fitted = (self.metrics or {}).get("calibration") or {}
        source = ("population" if (on_list and self.list_calibration) or "source" in fitted
                  else "own")

        def side(c: dict[str, float]) -> dict:
            its = sorted(((lbl, float(v)) for lbl, v in c.items() if abs(v) >= REASON_MIN),
                         key=lambda x: -abs(x[1]))
            return {"up": [{"label": lbl, "value": round(v, 3)} for lbl, v in its if v > 0][:4],
                    "down": [{"label": signed_label(lbl, v), "value": round(v, 3)}
                             for lbl, v in its if v < 0][:3]}
        st_c, pe_c = self._side_contributions([mal_id], rows)
        own = {_STACK_LABELS[n] for n in TASTE_INPUTS}
        crowd = {lbl: v for lbl, v in st_c[0].items() if lbl not in own}
        if st_c[0]:
            crowd[TASTE_LIFT] = self.taste_lift(mal_id)
        return {
            "your_mean": round(float(um.fold.mu), 2),
            "population": round(stack, 2),
            "personal": round(personal, 2) if personal is not None else None,
            "personal_share": round(lam, 3),
            # long lists: the share was tested on their newest ratings
            # (service.blend_mode), not set from list size
            "share_measured": um.mode == "blend",
            "raw": round(raw, 2),
            "calibration": {"slope": round(float(a), 3), "intercept": round(float(b), 3),
                            "source": source},
            "shown": round(float(np.clip(a * raw + b, 1.0, 10.0)), 2),
            "because_you_liked": liked,
            # each side's own reasons, in that side's points (the "two voices")
            "sides": {"population": side(crowd),
                      "personal": side(pe_c[0]) if personal is not None else None},
        }


def novelty_scale(shown: np.ndarray, ref_sd: float) -> float:
    """Shrink the novelty bonus when predictions are nearly flat.

    Novelty is meant to break near-ties between good candidates. When a model
    has little to go on its predictions barely differ, and a full-strength
    bonus then decides the ranking by itself - which is exactly how a Tokyo
    Revengers fan was once shown Precure. Scaling by the prediction spread,
    capped at 1, leaves a confident model untouched.
    """
    sd = float(np.nanstd(shown)) if len(shown) else 0.0
    if not math.isfinite(sd) or ref_sd <= 0:
        return 1.0
    return max(0.0, min(1.0, sd / ref_sd))
