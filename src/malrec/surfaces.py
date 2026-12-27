"""The recommendation surfaces the web app will render.

Each surface is the same pipeline with a different filter and a different
novelty/diversity trade-off, so they stay consistent with one another and with
the offline evaluation.

    discover        the default mix - best predicted fit, balanced novelty
    hidden_gems     high predicted fit that almost nobody has watched
    next_up         the next full season or film of something they finished
    side_stories    OVAs and specials from franchises they already know
    this_season     currently airing, ranked by fit
    safe_bets       highest predicted score, novelty ignored
    plan_to_watch   the user's own Plan to Watch, ranked by predicted fit
    coming_soon     announced seasons and films of franchises the user liked,
                    soonest first

Each surface keeps its scored shortlist (rec_candidate), so a filtered read
can re-rank it without refitting anything.

Every surface except `side_stories` is restricted to main formats. MAL labels
a 4-minute joke short and a full second season both as "sequel", so without
that split the continuations surface fills with specials and buries the thing
the user actually wants to watch next.
"""
from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from psycopg.types.json import Jsonb

from .config import settings
from .db import conn, query, scalar
from .model import Model, load_or_train
from .rank import (
    AgeMix,
    Candidate,
    age_mix,
    attach_reasons,
    liked_key,
    model_drivers,
    relevance_bonus,
    rerank,
    retrieve,
    score_candidates,
)
from .recsys.popularity import deep_cut_ids

log = logging.getLogger(__name__)

# in tab order: safe_bets is the primary list, discover picks up after it;
# This Season next to it (2026-12-05: it is a discovery tab too, and as the
# last of seven it was out of sight on a phone). Builds read only Safe Bets'
# and Up Next's rows, both built first (build_all), so the order is free.
SURFACES = ("safe_bets", "discover", "this_season", "hidden_gems", "next_up",
            "coming_soon", "plan_to_watch", "side_stories")


def shown_surfaces() -> tuple[str, ...]:
    """The tabs offered: SURFACES, without Hidden Gems while its titles fill
    every Nth slot of Discover (config.discover_gems_every)."""
    if settings().discover_gems_every > 0:
        return tuple(s for s in SURFACES if s != "hidden_gems")
    return SURFACES


def interleave(main: list, extra: list, skip: set[int], every: int, limit: int,
               key=lambda x: x) -> list:
    """`main` with every `every`-th slot taken by the next of `extra`; nothing
    whose key is in `skip`, nothing twice; either list fills in when the
    other runs out."""
    out: list = []
    used = set(skip)
    a, b = iter(main), iter(extra)
    while len(out) < limit:
        src = (b, a) if (len(out) + 1) % every == 0 else (a, b)
        nxt = next((x for x in src[0] if key(x) not in used), None)
        if nxt is None:
            nxt = next((x for x in src[1] if key(x) not in used), None)
        if nxt is None:
            break
        out.append(nxt)
        used.add(key(nxt))
    return out
# surfaces ordered by rerank(); a filtered read re-runs it on the shortlist
RERANKED = ("discover", "hidden_gems", "this_season", "safe_bets")
# held to the user's release-age mix (rank.age_mix); This Season is new by
# definition
AGED = ("safe_bets", "discover", "hidden_gems")
POOL_KEEP = 300         # shortlist kept per surface for re-ranking
BUILD_LIMIT = 60        # list length build_all() stores

# Format classes, as defined by format_class() in db/migrations/005_formats.sql:
#   main = tv / movie / ona,  side = ova / special / tv_special
MAIN = ["main"]
SIDE = ["side"]


@dataclass
class SurfaceSpec:
    name: str
    novelty_weight: float
    diversity_weight: float
    min_scorers: int
    description: str
    formats: list[str] = field(default_factory=lambda: list(MAIN))

    @property
    def novelty(self) -> float:
        """The weight the rerank gives novelty: Discover's and Hidden Gems'
        discovery dials from config (discover_novelty_weight,
        gems_novelty_weight), the rest the spec's own."""
        from .config import settings
        if self.name == "discover":
            return settings().discover_novelty_weight
        if self.name == "hidden_gems":
            return settings().gems_novelty_weight
        return self.novelty_weight


SPECS = {
    "discover": SurfaceSpec(
        "discover", 1.0, 0.07, 2000,
        "Beyond the safe bets: strong fits, balancing how well they match your "
        "taste against how likely you are to have heard of them already."),
    "hidden_gems": SurfaceSpec(
        "hidden_gems", 2.2, 0.05, 300,
        "Strong predicted fit among titles with a small audience."),
    "safe_bets": SurfaceSpec(
        "safe_bets", 0.0, 0.10, 2000,
        "Strong fits you have probably heard of. Ordered by predicted score, adjusted "
        "for your whole history and for how common a title is on lists like yours."),
    "next_up": SurfaceSpec(
        "next_up", 0.0, 0.0, 0,
        "The next full season or film of something you finished and liked."),
    "side_stories": SurfaceSpec(
        "side_stories", 0.0, 0.0, 0,
        "OVAs, specials and shorts from franchises you already know.",
        formats=list(SIDE)),
    "this_season": SurfaceSpec(
        "this_season", 0.5, 0.08, 100,
        "Currently airing, ranked by how well it fits you."),
    "coming_soon": SurfaceSpec(
        "coming_soon", 0.0, 0.0, 0,
        "Announced seasons and films of franchises you rated highly, soonest first."),
    "plan_to_watch": SurfaceSpec(
        "plan_to_watch", 0.0, 0.0, 0,
        "Your own Plan to Watch, ordered by how much we expect you to like each title.",
        formats=["main", "side"]),
}


def _current_season(today: dt.date | None = None) -> tuple[int, str]:
    d = today or dt.datetime.now(dt.UTC).date()
    return d.year, {1: "winter", 2: "spring", 3: "summer", 4: "fall"}[(d.month - 1) // 3 + 1]


def _user_mean(user_id: int) -> float:
    return float(scalar("SELECT user_mean(%s, %s::real)",
                        (user_id, settings().recency_half_life_years)) or 7.0)


# `next_up` bypasses the normal candidate pool: eligible_candidates deliberately
# excludes anything whose prerequisites are unmet, and a sequel to a finished
# show has its prerequisites met by definition, so it lands here instead of
# competing with genuine discoveries in `discover`. One row per title: a sequel
# of two finished titles (the season before it and a film) is anchored on the
# main-format one, then on the one rated higher - it used to be whichever row
# came last (audit 2026-10-23, P1-13).
NEXT_UP_SQL = """
    SELECT DISTINCT ON (a.mal_id)
           a.mal_id, a.title, coalesce(f.franchise_id, a.mal_id) AS franchise_id,
           a.mal_mean, a.mal_popularity, a.start_date, a.mal_num_list_users AS members,
           prev.title AS after_title, prev_le.score AS after_score, prev.mal_id AS after_id,
           coalesce(prev_le.finished_at::timestamptz, prev_le.updated_at, now()) AS after_at
      FROM relation r            -- (src, dst, 'sequel'): dst is src's sequel; 'side_story' likewise
      JOIN list_entry prev_le ON prev_le.mal_id = r.src AND prev_le.user_id = %(uid)s
      JOIN anime prev ON prev.mal_id = r.src
      JOIN anime a ON a.mal_id = r.dst
      LEFT JOIN franchise f ON f.mal_id = a.mal_id
     WHERE r.relation_type = ANY(%(rels)s)
       AND prev_le.status = 'completed'
       -- finished without a score counts as liked enough (as the implicit
       -- rows do): the discovery tabs leave every sequel to this one
       AND (prev_le.score >= %(min_score)s OR prev_le.score = 0)
       AND NOT EXISTS (SELECT 1 FROM list_entry le
                        WHERE le.user_id = %(uid)s AND le.mal_id = a.mal_id)
       AND NOT EXISTS (SELECT 1 FROM feedback fb
                        WHERE fb.user_id = %(uid)s AND fb.mal_id = a.mal_id
                          AND fb.action IN ('not_interested','hidden','seen_it'))
       AND coalesce(a.status,'') <> 'not_yet_aired'
       -- a side story counts whatever MAL calls its format (the Lord of
       -- Mysteries specials are an "ONA"); a sequel only in the asked formats
       AND (format_class(a.media_type) = ANY(%(formats)s) OR r.relation_type = 'side_story')
       AND prereqs_satisfied(%(uid)s, a.mal_id)
     ORDER BY a.mal_id, format_class(prev.media_type) = 'main' DESC, prev_le.score DESC,
              prev.mal_id
"""


def _continuations(user_id: int, model: Model, limit: int,
                   format_classes: list[str]) -> list[Candidate]:
    """Shared by next_up (main formats) and side_stories (side formats)."""
    mu = _user_mean(user_id)
    rels = ["sequel"] if format_classes == MAIN else ["sequel", "side_story"]
    rows = query(NEXT_UP_SQL, {"uid": user_id, "min_score": max(round(mu) - 1, 6),
                               "formats": format_classes, "rels": rels})
    if not rows:
        return []
    cands = score_candidates(user_id, model, rows, shortlist=limit * 4)
    by_id = {r["mal_id"]: r for r in rows}
    deltas = sequel_deltas() if format_classes == MAIN else None
    model_pred = {c.mal_id: c.predicted for c in cands}     # before the anchor
    for c in cands:
        src = by_id.get(c.mal_id, {})
        if deltas is not None and src.get("after_score"):
            # half the model, half "your score for the previous season plus how
            # raters of both typically move" (experiments/exp_sequel.py: RMSE
            # 1.187 -> 1.052, rho .749 -> .800 on 3,000 held-out sequels)
            delta = sequel_delta(deltas, src["after_id"], c.mal_id)
            c.predicted = anchored(c.predicted, src["after_score"], delta)
            if c.shown is not None:
                c.shown = anchored(c.shown, src["after_score"], delta)
        c.final = c.predicted
        c.reasons = [{"kind": "continues", "title": src.get("after_title"),
                      "your_score": src.get("after_score")}]
    rule = (settings().next_up_order if format_classes == MAIN
            else settings().side_stories_order)
    today = dt.datetime.now(dt.UTC).date()
    order = None
    if rule == "learned" and format_classes == MAIN:
        order = _learned_continuations(user_id, cands, by_id, model_pred, deltas, mu, today)
    if order is None:
        # the hand-set orders; "learned" without a trained ranker falls back to
        # the fresh one it was measured against
        order = continuation_order(
            [c.final for c in cands], [by_id.get(c.mal_id, {}).get("start_date") for c in cands],
            "fresh" if rule == "learned" else rule, today)
    cands = [cands[k] for k in order]
    # one per franchise: the one the order puts first
    seen, out = set(), []
    for c in cands:
        if c.franchise_id in seen:
            continue
        seen.add(c.franchise_id)
        out.append(c)
    return out[:limit]


def _learned_continuations(user_id: int, cands: list[Candidate], by_id: dict,
                           model_pred: dict[int, float], deltas: dict | None, mu: float,
                           today: dt.date) -> list[int] | None:
    """Up Next's learned order (recsys/next_order.py) over the scored
    candidates, or None while the active population model has none."""
    from .recsys import next_order
    ranker = next_order.active()
    if ranker is None or not cands:
        return None
    offer = {c.mal_id: (by_id[c.mal_id]["after_id"],
                        {"score": by_id[c.mal_id]["after_score"] or 0,
                         "at": by_id[c.mal_id]["after_at"]}) for c in cands}
    feats = [next_order.candidate(c.mal_id, offer, model_pred[c.mal_id], by_id[c.mal_id], deltas)
             for c in cands]
    n_list = int(scalar("SELECT count(*) FROM list_entry WHERE user_id = %s", (user_id,)) or 0)
    s = ranker.score(next_order.features(feats, mu, n_list, today.toordinal()))
    return [int(k) for k in np.argsort(-s, kind="stable")]


FRESH_DAYS = 365.0      # how fast a continuation's freshness fades ("fresh")


def continuation_order(final: list[float], start: list, rule: str, today: dt.date) -> list[int]:
    """The order Up Next or Side Stories shows its titles in (positions into
    `final`): by the prediction (served); the newest first (newest); the
    two averaged by rank (blend); or the prediction plus a point for a title
    that began airing `today`, fading over FRESH_DAYS (fresh). Who goes on
    with a story mostly starts the season that just came out: newest-first
    put 60 % of the continuations users began next in Up Next's first 5,
    against 40 % served (experiments/bench.py, un_T, 2026-11-08)."""
    import math
    n = len(final)
    served = sorted(range(n), key=lambda k: -final[k])
    if rule == "served":
        return served

    def day(k):
        return start[k].toordinal() if start[k] else 0
    newest = sorted(range(n), key=lambda k: (-day(k), -final[k]))
    if rule == "newest":
        return newest
    if rule == "blend":
        rs = {k: i for i, k in enumerate(served)}
        rn = {k: i for i, k in enumerate(newest)}
        return sorted(range(n), key=lambda k: (rs[k] + rn[k], -final[k]))
    if rule == "fresh":
        t = today.toordinal()
        return sorted(range(n), key=lambda k: -(final[k] + (
            math.exp(-max(t - day(k), 0) / FRESH_DAYS) if start[k] else 0.0)))
    raise ValueError(f"unknown continuation order {rule!r}")


SEQUEL_SHRINK = 20.0
_deltas: dict = {"at": 0.0, "value": None}

# sequel_delta: per main-format prequel -> sequel pair the score change over
# the sampled users who rated both (db/migrations/033_aggregates.sql,
# refreshed nightly by `malrec aggregates`); computed here it took 38 s
DELTAS_SQL = "SELECT p, s, total, n FROM sequel_delta"


def sequel_deltas() -> dict:
    """{(prequel, sequel): (sum of r_s - r_p, count)} over the sampled users,
    plus the global mean delta; cached for a day."""
    import time
    if _deltas["value"] is None or time.time() - _deltas["at"] > 86400:
        rows = query(DELTAS_SQL)
        pairs = {(r["p"], r["s"]): (r["total"], r["n"]) for r in rows}
        tot = sum(v[0] for v in pairs.values())
        n = sum(v[1] for v in pairs.values()) or 1
        _deltas.update(at=time.time(), value={"pairs": pairs, "global": tot / n})
    return _deltas["value"]


def sequel_delta(deltas: dict, prequel: int, sequel: int) -> float:
    """How raters typically move from prequel to sequel, shrunk toward the
    global mean delta by SEQUEL_SHRINK pseudo-pairs."""
    total, n = deltas["pairs"].get((prequel, sequel), (0.0, 0))
    return (total + SEQUEL_SHRINK * deltas["global"]) / (n + SEQUEL_SHRINK)


def anchored(prediction: float, score: float, delta: float) -> float:
    """Up Next's prediction: half the model's, half the user's score for the
    part before plus how raters of both typically move."""
    return 0.5 * prediction + 0.5 * (float(score) + delta)


# the part before a title that the user has scored, whatever its status: a
# sequel's before a side story's parent, then the one Up Next would anchor on
PREVIOUS_SQL = """
    SELECT prev.mal_id, prev.title, prev.title_en, le.score AS your_score,
           r.relation_type AS relation
      FROM relation r
      JOIN list_entry le ON le.mal_id = r.src AND le.user_id = %s AND le.score > 0
      JOIN anime prev ON prev.mal_id = r.src
     WHERE r.dst = %s AND r.relation_type IN ('sequel', 'side_story')
     ORDER BY r.relation_type = 'sequel' DESC, format_class(prev.media_type) = 'main' DESC,
              le.score DESC, prev.mal_id
     LIMIT 1
"""


def previous_part(user_id: int, mal_id: int) -> dict | None:
    """What the user gave the part before, for "Why this?"."""
    rows = query(PREVIOUS_SQL, (user_id, mal_id))
    return rows[0] if rows else None


def explain_anchor(shown: float, previous: dict | None, reasons: list[dict] | None,
                   mal_id: int) -> dict | None:
    """The step from the model's shown score to an Up Next card's, or None
    where the card has none: only the part it says it continues counts, and
    only with a score."""
    cont = next((x for x in reasons or [] if x.get("kind") == "continues"), None)
    if previous is None or cont is None or not cont.get("your_score") \
            or cont.get("title") != previous["title"]:
        return None
    delta = sequel_delta(sequel_deltas(), previous["mal_id"], mal_id)
    return {"delta": round(delta, 2),
            "shown": round(anchored(shown, previous["your_score"], delta), 2)}


AIRING_WINDOW = "7 months"

THIS_SEASON_SQL = """
    SELECT c.mal_id, c.franchise_id, c.title, c.mal_mean, c.mal_popularity
      FROM eligible_candidates(%s, %s, false) c
      JOIN anime a ON a.mal_id = c.mal_id
     WHERE format_class(a.media_type) = ANY(%s)
       AND ((a.season_year = %s AND a.season = %s)
            OR (a.status = 'currently_airing'
                AND a.start_date >= current_date - %s::interval))
     ORDER BY c.mal_id
"""

# eligible_candidates once for a whole build, at the lowest scorer bar of the
# tabs that draw on it, with what each tab filters on; the tabs take their
# rows from it with the conditions of their own queries (Eligible)
ELIGIBLE_SQL = """
    SELECT c.mal_id, c.franchise_id, c.title, c.mal_mean, c.mal_popularity,
           c.known_franchise, c.format_class,
           coalesce(a.mal_num_scoring_users, 0) AS scorers,
           coalesce((a.season_year = %(year)s AND a.season = %(season)s)
                    OR (a.status = 'currently_airing'
                        AND a.start_date >= current_date - %(window)s::interval),
                    false) AS airing
      FROM eligible_candidates(%(uid)s, %(min_scorers)s, false) c
      JOIN anime a ON a.mal_id = c.mal_id
     ORDER BY c.mal_id
"""
# This Season's later seasons of a series the user has not reached (owner,
# 2026-12-05: "that helps discovering too, even if one then starts with the
# first season"; only in this tab): the airing titles eligible_candidates
# leaves out because a main-format prequel is not completed - 24 to 37 per
# account then - with the earliest such prequel, where the series starts for
# them (not one marked seen, which counts as watched here, nor a recap or
# compilation, derived_ids). Not when the user dropped a title of the chain. The same base rules as
# eligible_candidates (036) and the season window of THIS_SEASON_SQL.
SEASON_SEQUELS_SQL = """
    WITH RECURSIVE base AS (
        SELECT a.mal_id, a.title, a.mal_mean, a.mal_popularity
          FROM anime a
         WHERE ((a.season_year = %(year)s AND a.season = %(season)s)
                OR (a.status = 'currently_airing'
                    AND a.start_date >= current_date - %(window)s::interval))
           AND format_class(a.media_type) = ANY(%(formats)s)
           AND coalesce(a.mal_num_scoring_users, 0) >= %(min_scorers)s
           AND (coalesce(a.status, '') <> 'not_yet_aired' OR a.start_date <= current_date)
           AND (a.nsfw IS NULL OR a.nsfw = 'white')
           AND NOT EXISTS (SELECT 1 FROM list_entry le
                            WHERE le.user_id = %(uid)s AND le.mal_id = a.mal_id)
           AND NOT EXISTS (SELECT 1 FROM feedback fb
                            WHERE fb.user_id = %(uid)s AND fb.mal_id = a.mal_id
                              AND fb.action IN ('not_interested', 'hidden', 'seen_it'))
    ),
    chain AS (
        SELECT b.mal_id AS target, r.dst AS mal_id, 1 AS depth
          FROM base b JOIN relation r ON r.src = b.mal_id
         WHERE r.relation_type = 'prequel' AND r.dst <> b.mal_id
        UNION
        SELECT c.target, r.dst, c.depth + 1
          FROM chain c
          JOIN relation r ON r.src = c.mal_id AND r.relation_type = 'prequel'
         WHERE c.depth < 12 AND r.dst <> c.target
    ),
    missing AS (
        SELECT DISTINCT c.target, c.mal_id, le.status,
               EXISTS (SELECT 1 FROM feedback fb
                        WHERE fb.user_id = %(uid)s AND fb.mal_id = c.mal_id
                          AND fb.action = 'seen_it')
               OR EXISTS (SELECT 1 FROM relation r
                           WHERE r.src = c.mal_id
                             AND r.relation_type IN ('parent_story', 'full_story')) AS skip
          FROM chain c
          JOIN anime a ON a.mal_id = c.mal_id
          LEFT JOIN list_entry le ON le.user_id = %(uid)s AND le.mal_id = c.mal_id
         WHERE le.status IS DISTINCT FROM 'completed'
           AND format_class(a.media_type) = 'main'
    )
    SELECT b.mal_id, coalesce(f.franchise_id, b.mal_id) AS franchise_id, b.title,
           b.mal_mean, b.mal_popularity, s.mal_id AS start_id, s.title AS start_title,
           s.mal_mean AS start_mean, s.mal_popularity AS start_popularity
      FROM base b
      LEFT JOIN franchise f ON f.mal_id = b.mal_id
      LEFT JOIN LATERAL (
          SELECT a.mal_id, a.title, a.mal_mean, a.mal_popularity
            FROM missing m JOIN anime a ON a.mal_id = m.mal_id
           WHERE m.target = b.mal_id AND NOT m.skip
           ORDER BY a.start_date NULLS LAST, a.mal_id
           LIMIT 1) s ON true
     WHERE EXISTS (SELECT 1 FROM missing m WHERE m.target = b.mal_id)
       AND NOT EXISTS (SELECT 1 FROM missing m
                        WHERE m.target = b.mal_id AND m.status = 'dropped')
     ORDER BY b.mal_id
"""
RETRIEVE_KEYS = ("mal_id", "franchise_id", "title", "mal_mean", "mal_popularity",
                 "known_franchise", "format_class")              # rank.RETRIEVE_SQL's
SEASON_KEYS = RETRIEVE_KEYS[:5]                                 # THIS_SEASON_SQL's
POOLED = ("safe_bets", "discover", "hidden_gems", "this_season")


class Eligible:
    """A build's candidates (eligible_candidates), read once: it ran four
    times, its prerequisite chain walked per title each time - 1.5 s of a
    262-entry list's 3.4 s rebuild (2026-11-16). retrieve() and
    this_season() return the rows rank.retrieve and THIS_SEASON_SQL would,
    in their order (all three by mal_id)."""

    def __init__(self, user_id: int):
        self.user_id = user_id
        self._rows: list[dict] | None = None

    def rows(self) -> list[dict]:
        if self._rows is None:
            year, season = _current_season()
            self._rows = query(ELIGIBLE_SQL, {
                "uid": self.user_id, "year": year, "season": season, "window": AIRING_WINDOW,
                "min_scorers": min(SPECS[s].min_scorers for s in POOLED)})
        return self._rows

    def retrieve(self, min_scorers: int, formats: list[str] | None) -> list[dict]:
        rows = [{k: r[k] for k in RETRIEVE_KEYS} for r in self.rows()
                if r["scorers"] >= min_scorers and (formats is None or r["format_class"] in formats)]
        log.info("retrieved %d eligible candidates", len(rows))
        return rows

    def this_season(self, min_scorers: int, formats: list[str]) -> list[dict]:
        return [{k: r[k] for k in SEASON_KEYS} for r in self.rows()
                if r["airing"] and r["scorers"] >= min_scorers and r["format_class"] in formats]


def _this_season(user_id: int, model: Model, spec: SurfaceSpec, limit: int,
                 eligible: Eligible | None = None
                 ) -> tuple[list[Candidate], list[Candidate], list[Candidate], dict[int, dict]]:
    """This season's titles plus anything still airing that began within
    AIRING_WINDOW - a second cour carries over the season boundary, and in a
    season's first weeks few new shows have the ratings to qualify yet
    (2026-10-03: three days into fall the tab held one title while 41 summer
    shows were still airing). The window keeps out decade-long runners.

    And the airing later seasons of a series the user has not reached
    (season_sequels): each in the place of where the series starts for them,
    scored as that title. The last return maps such a title to the airing one
    it stands for (as_sequels puts it back after the reasons)."""
    year, season = _current_season()
    if eligible is not None:
        rows = eligible.this_season(spec.min_scorers, spec.formats)
    else:
        rows = query(THIS_SEASON_SQL, (user_id, spec.min_scorers, spec.formats, year, season,
                                       AIRING_WINDOW))
    drop, gone = derived_ids(), dismissed_franchises(user_id)
    rows = [r for r in rows if r["mal_id"] not in drop and r["franchise_id"] not in gone]
    rows, alias = season_sequels(user_id, spec, rows, drop, gone, year, season)
    if not rows:
        return [], [], [], {}
    pool = score_candidates(user_id, model, rows, shortlist=limit * 4)
    seen: list[Candidate] = []
    return pool, rerank(pool, spec.novelty, spec.diversity_weight, limit,
                        considered=seen, profile=genre_profile(user_id),
                        adjust=passed_over(user_id)), seen, alias


def season_sequels(user_id: int, spec: SurfaceSpec, rows: list[dict], drop: frozenset[int],
                   gone: set[int], year: int, season: str) -> tuple[list[dict], dict[int, dict]]:
    """`rows` plus This Season's airing later seasons (SEASON_SEQUELS_SQL).
    Each is scored as the title the series starts with for this user: the
    model's prediction for a third season is what someone who watched the
    first two would give it - only those rate it - not what this user would
    make of the series. One per starting title (the best known), none whose
    start is airing itself or already in `rows`; a sequel with nothing left
    to start from (the rest marked seen) is an ordinary row."""
    have = {r["mal_id"] for r in rows}
    found = query(SEASON_SEQUELS_SQL, {"uid": user_id, "year": year, "season": season,
                                       "window": AIRING_WINDOW, "formats": spec.formats,
                                       "min_scorers": spec.min_scorers})
    alias: dict[int, dict] = {}
    extra: list[dict] = []
    for r in sorted(found, key=lambda r: (r["mal_popularity"] or 99_999, r["mal_id"])):
        if r["mal_id"] in drop or r["mal_id"] in have or r["franchise_id"] in gone:
            continue
        start = r["start_id"]
        if start is None:
            extra.append({k: r[k] for k in SEASON_KEYS})
            have.add(r["mal_id"])
        elif start not in have and start not in alias:
            alias[start] = r
            extra.append({"mal_id": start, "franchise_id": r["franchise_id"],
                          "title": r["start_title"], "mal_mean": r["start_mean"],
                          "mal_popularity": r["start_popularity"]})
    return rows + extra, alias


def as_sequels(cands: list[Candidate], alias: dict[int, dict]) -> None:
    """The airing title back in the place of the one it was scored as
    (season_sequels), in place, with where the series starts as its first
    reason; score, order terms and the other reasons stay the start's."""
    for c in cands:
        r = alias.get(c.mal_id)
        if r is None or any(x.get("kind") == "starts_with" for x in c.reasons):
            continue
        c.reasons.insert(0, {"kind": "starts_with", "mal_id": c.mal_id, "title": c.title})
        c.mal_id, c.title = r["mal_id"], r["title"]


_derived: dict = {"at": 0.0, "ids": frozenset()}


def derived_ids() -> frozenset[int]:
    """Side stories and recaps: titles MAL lists with a parent story, or as a
    summary of a fuller one ("full_story"). The discovery tabs leave them out
    - a side story belongs in Side Stories, next to what it adds to, and a
    recap either spoils a series the user has not seen or repeats one they
    have. (2026-10-03: "Lord of Mysteries Specials" led Hidden Gems, and
    Attack on Titan's compilation film sat in it for someone who had not
    seen the final season.) Cached for a day."""
    import time
    if not _derived["ids"] or time.time() - _derived["at"] > 86400:
        _derived.update(at=time.time(), ids=frozenset(r["src"] for r in query(
            "SELECT DISTINCT src FROM relation"
            " WHERE relation_type IN ('parent_story', 'full_story')")))
    return _derived["ids"]


_english: dict = {"at": 0.0, "names": {}}


def add_title_en(named: Iterable[dict]) -> None:
    """The English title next to every reason's title, in place, as the cards
    carry it (the app shows title_en where there is one): a stored reason
    names a title the way MAL's main title does, in romaji. By that title, as
    not every reason has the id; one that several entries share with
    different English names stays as it is. Cached for a day - looked up per
    list it took 0.16 s."""
    import time
    if not _english["names"] or time.time() - _english["at"] > 86400:
        _english.update(at=time.time(), names={r["title"]: r["title_en"] for r in query(
            "SELECT title, min(title_en) AS title_en FROM anime GROUP BY title"
            " HAVING count(title_en) = count(*) AND count(DISTINCT title_en) = 1")})
    for x in named:
        if x.get("title"):
            x["title_en"] = _english["names"].get(x["title"])


_sequels: dict = {"at": 0.0, "ids": frozenset()}

# Every title with a main-format prequel, however many steps back and
# through any format (as prerequisites() walks): what Up Next is for.
SEQUELS_SQL = """
    WITH RECURSIVE chain AS (
        SELECT r.src AS title, r.dst AS pre, 1 AS depth
          FROM relation r
         WHERE r.relation_type = 'prequel' AND r.dst <> r.src
        UNION
        SELECT c.title, r.dst, c.depth + 1
          FROM chain c
          JOIN relation r ON r.src = c.pre AND r.relation_type = 'prequel'
         WHERE c.depth < 12 AND r.dst <> c.title)
    SELECT DISTINCT c.title AS mal_id
      FROM chain c JOIN anime p ON p.mal_id = c.pre
     WHERE format_class(p.media_type) = 'main'
"""

# A film, OVA or special that MAL lists as another version of a title the
# user has started: the same story told again (Code Geass I, the Berserk
# films, Gintama's arc films, Evangelion's Rebuild). A remake as a series
# (Trigun Stampede, the new Spice and Wolf) stays: that is a new watch.
RETOLD_SQL = """
    SELECT DISTINCT r.src AS mal_id
      FROM relation r
      JOIN anime a ON a.mal_id = r.src
      JOIN list_entry le ON le.mal_id = r.dst AND le.user_id = %s
                        AND le.status <> 'plan_to_watch'
     WHERE r.relation_type = 'alternative_version'
       AND a.media_type IN ('movie', 'special', 'tv_special', 'ova')
"""


def known_story_ids(user_id: int) -> frozenset[int]:
    """What Safe Bets, Discover and Hidden Gems leave out as more of a story
    the user knows rather than a discovery: every sequel - with its prequels
    completed it belongs to Up Next, which shows the next one, and one whose
    prequel the user rated low is no pick at all - and the film retellings of
    what they have started. On 2026-11-06 these held 8 % of the three tabs'
    top 20s (Uma Musume's second and third seasons, Bleach's last arc, Code
    Geass I, Berserk's Memorial Edition...). Prequel films (Jujutsu Kaisen 0)
    stay: no other tab shows them. The sequel set is cached for a day."""
    return sequel_ids() | {r["mal_id"] for r in query(RETOLD_SQL, (user_id,))}


def sequel_ids() -> frozenset[int]:
    """Every title with a main-format prequel (SEQUELS_SQL), cached for a
    day: no discovery tab shows them, so their learned orders do not learn
    from them either (recsys/ltr.py train_for_active)."""
    import time
    if not _sequels["ids"] or time.time() - _sequels["at"] > 86400:
        _sequels.update(at=time.time(), ids=frozenset(r["mal_id"] for r in query(SEQUELS_SQL)))
    return _sequels["ids"]


# A card the user has had on screen on many days and still not touched -
# not added, rated or turned down - is one they have decided against for now:
# on 2026-11-06 the reference profile's Safe Bets had led with the same eight
# titles for four weeks (Angel Beats! seen on 21 days), with 6 of 98 titles
# ever seen acted on. Each such title loses up to passed_over_penalty points
# of its order key, so the top of a tab turns over ("impression
# discounting"); it is an ordering effect only - nothing is learned about
# the user's taste from it, and it fades as the days leave the window.
# Not in Safe Bets, and far gentler than at first (2026-11-15, the owner):
# the best predicted picks stay on top until they are acted on, and the
# discovery tabs turn over slowly - from ten days on screen, at most 0.3
# points (passed_over_penalty), where three days and a full point had the
# lists reshuffle every day.
PASSED_TABS = tuple(t for t in RERANKED if t != "safe_bets")
PASSED_GRACE = 10       # days on screen before it starts to count
PASSED_SCALE = 7.0      # then 1 - exp(-(days - grace) / scale) of the penalty
PASSED_WINDOW = 90      # days of views that count

PASSED_SQL = """
    SELECT mal_id, count(DISTINCT day) AS days
      FROM app_event
     WHERE user_id = %s AND kind = 'card_seen' AND surface = ANY(%s)
       AND day >= current_date - %s
     GROUP BY mal_id
    HAVING count(DISTINCT day) > %s
"""


def passed_over(user_id: int) -> dict[int, float]:
    """Order-key adjustment (negative points) per title the user has seen on
    more than PASSED_GRACE days in PASSED_TABS without acting on it; a title
    they acted on has left those tabs, so every one still there counts.
    Empty when passed_over_penalty is 0. For PASSED_TABS only: Safe Bets
    keeps its order."""
    import math
    pen = settings().passed_over_penalty
    if pen <= 0:
        return {}
    rows = query(PASSED_SQL, (user_id, list(PASSED_TABS), PASSED_WINDOW, PASSED_GRACE))
    return {r["mal_id"]: -pen * (1.0 - math.exp(-(r["days"] - PASSED_GRACE) / PASSED_SCALE))
            for r in rows}


def dismissed_franchises(user_id: int) -> set[int]:
    """Franchises of titles marked "Not for me", unless something of the
    franchise is on the user's list (then it was the one title, not the
    franchise, they turned down)."""
    if not settings().not_interested_franchise:
        return set()
    return {r["f"] for r in query(
        """SELECT DISTINCT coalesce(fr.franchise_id, fb.mal_id) AS f
             FROM feedback fb LEFT JOIN franchise fr ON fr.mal_id = fb.mal_id
            WHERE fb.user_id = %(u)s AND fb.action = 'not_interested'
              AND NOT EXISTS (
                  SELECT 1 FROM list_entry le JOIN franchise f2 ON f2.mal_id = le.mal_id
                   WHERE le.user_id = %(u)s
                     AND f2.franchise_id = coalesce(fr.franchise_id, fb.mal_id))""",
        {"u": user_id})}


def continuation_ids(user_id: int) -> set[int]:
    """What next_up shows (build_all builds it first): the discovery lists
    leave these to it, so a continuation appears once, with its
    prequel-anchored prediction. Only what it actually shows - a second
    sequel in the same franchise stays eligible elsewhere."""
    return {r["mal_id"] for r in query(
        "SELECT mal_id FROM recommendation WHERE user_id=%s AND surface='next_up'", (user_id,))}


def _gem_rows(user_id: int, skip: set[int], gone: set[int],
              eligible: Eligible | None = None) -> list[dict]:
    """Hidden Gems' candidates: eligible from its lower scorer bar, in its
    pool (recsys/popularity.py), less `skip` and dismissed franchises."""
    from .recsys.popularity import gem_ids
    spec = SPECS["hidden_gems"]
    gems = gem_ids(settings().gems_popularity)
    rows = (eligible.retrieve(spec.min_scorers, spec.formats) if eligible is not None else
            retrieve(user_id, min_scorers=spec.min_scorers, media_types=spec.formats))
    return [r for r in rows
            if r["mal_id"] in gems and r["mal_id"] not in skip
            and r["franchise_id"] not in gone]


def _hidden_gems(user_id: int, model: Model, spec: SurfaceSpec, limit: int,
                 eligible: Eligible | None = None
                 ) -> tuple[list[Candidate], list[Candidate], list[Candidate]]:
    skip = continuation_ids(user_id) | derived_ids() | known_story_ids(user_id)
    rows = _gem_rows(user_id, skip, dismissed_franchises(user_id), eligible)
    from .recsys.ltr import context_for
    pool = score_candidates(user_id, model, rows, shortlist=settings().shortlist_size,
                            learned=context_for(user_id, model, "hidden_gems"))
    seen: list[Candidate] = []
    return pool, rerank(pool, spec.novelty, spec.diversity_weight, limit,
                        considered=seen, profile=genre_profile(user_id),
                        ages=user_age_mix(user_id),
                        adjust=passed_over(user_id)), seen


PTW_SQL = """
    SELECT a.mal_id, a.title, coalesce(f.franchise_id, a.mal_id) AS franchise_id,
           a.mal_mean, a.mal_popularity
      FROM list_entry le JOIN anime a ON a.mal_id = le.mal_id
      LEFT JOIN franchise f ON f.mal_id = a.mal_id
     WHERE le.user_id = %s AND le.status = 'plan_to_watch'
"""


# Not yet aired, main format, in a franchise where the user's best score is at
# least their own mean. Franchise, not direct sequel, because the announced
# title is often two steps from what they watched (a film between seasons).
COMING_SQL = """
    SELECT a.mal_id, a.title, coalesce(f.franchise_id, a.mal_id) AS franchise_id,
           a.mal_mean, a.mal_popularity, a.start_date, a.season_year, a.season,
           best.title AS after_title, best.score AS after_score
      FROM anime a
      JOIN franchise f ON f.mal_id = a.mal_id
      JOIN LATERAL (
            SELECT b.title, le.score
              FROM franchise f2
              JOIN list_entry le ON le.mal_id = f2.mal_id AND le.user_id = %(uid)s
              JOIN anime b ON b.mal_id = f2.mal_id
             WHERE f2.franchise_id = f.franchise_id AND le.score > 0
             ORDER BY le.score DESC, b.mal_popularity NULLS LAST LIMIT 1) best ON true
     WHERE a.status = 'not_yet_aired'
       AND format_class(a.media_type) = 'main'
       AND best.score >= %(min_score)s
       AND NOT EXISTS (SELECT 1 FROM list_entry le
                        WHERE le.user_id = %(uid)s AND le.mal_id = a.mal_id
                          AND le.status <> 'plan_to_watch')
       AND NOT EXISTS (SELECT 1 FROM feedback fb
                        WHERE fb.user_id = %(uid)s AND fb.mal_id = a.mal_id
                          AND fb.action IN ('not_interested','hidden','seen_it'))
"""


def _coming_soon(user_id: int, model: Model, limit: int) -> list[Candidate]:
    mu = _user_mean(user_id)
    rows = query(COMING_SQL, {"uid": user_id, "min_score": max(round(mu), 7)})
    if not rows:
        return []
    by_id = {r["mal_id"]: r for r in rows}
    cands = score_candidates(user_id, model, rows, shortlist=len(rows), enrich=False)
    far = dt.date(9999, 1, 1)
    for c in cands:
        r = by_id[c.mal_id]
        c.final = c.predicted
        c.reasons = [{"kind": "coming",
                      "date": r["start_date"].isoformat() if r["start_date"] else None},
                     {"kind": "continues", "title": r["after_title"],
                      "your_score": r["after_score"]}]
    # soonest first; undated announcements last, better-liked franchises first
    cands.sort(key=lambda c: (by_id[c.mal_id]["start_date"] or far,
                              -by_id[c.mal_id]["after_score"], -c.predicted))
    return cands[:limit]


def _plan_to_watch(user_id: int, model: Model, limit: int) -> list[Candidate]:
    """Their own queue, by predicted fit alone: relevance and novelty answer
    "would they pick it up", which a queued title already has."""
    rows = query(PTW_SQL, (user_id,))
    if not rows:
        return []
    cands = score_candidates(user_id, model, rows, shortlist=len(rows), enrich=False)
    for c in cands:
        c.final = c.predicted
    cands.sort(key=lambda c: -c.predicted)
    return cands[:limit]


def genre_profile(user_id: int, exclude: list[str] | tuple = ()) -> dict[str, float]:
    """The user's genre mix: every listed title's genres, recency-weighted,
    each title's weight split over its genres. Genres the viewer has hidden
    with a filter are left out, so the balance does not try to add them."""
    from .recsys.service import user_listed
    listed = user_listed(user_id)
    if not listed:
        return {}
    rows = query("SELECT mal_id, mal_genres FROM anime WHERE mal_id = ANY(%s)", (list(listed),))
    mix: dict[str, float] = {}
    for r in rows:
        gs = [g for g in (r["mal_genres"] or []) if g not in exclude]
        for g in gs:
            mix[g] = mix.get(g, 0.0) + listed[r["mal_id"]] / len(gs)
    tot = sum(mix.values()) or 1.0
    return {g: v / tot for g, v in mix.items()}


def user_age_mix(user_id: int, years: dict[int, int | None] | None = None) -> AgeMix | None:
    """rank.age_mix of the user's list, ages counted from this year. A
    candidate's release year comes from `years` (a read's stored shortlist)
    or the item store (a build)."""
    entries = query("SELECT le.mal_id, le.status, a.season_year,"
                    "       coalesce(le.finished_at::timestamptz, le.updated_at) AS at"
                    "  FROM list_entry le JOIN anime a USING (mal_id) WHERE le.user_id = %s",
                    (user_id,))
    known = {e["mal_id"]: e["season_year"] for e in entries}
    if years is None:
        from .recsys.service import item_store
        rows = item_store().rows

        def year_of(m: int) -> int | None:
            return known[m] if m in known else (rows.get(m) or {}).get("season_year")
    else:
        def year_of(m: int) -> int | None:
            return known[m] if m in known else years.get(m)
    return age_mix(entries, year_of, dt.datetime.now(dt.UTC).year)


def long_memory_model(user_id: int, model):
    """The user's hybrid model refitted with every rating weighted equally,
    for Safe Bets' ordering. None for the legacy per-user model."""
    if not hasattr(model, "predict_ids"):
        return None
    from .model import _build_scorer
    return _build_scorer(user_id, {"half_life": float("inf")}, model.metrics,
                         model.calibration)


def build_surface(user_id: int, surface: str = "discover", limit: int = 50,
                  model: Model | None = None, run_id: int | None = None,
                  persist: bool = True, log: bool = True,
                  eligible: Eligible | None = None) -> list[Candidate]:
    """One tab built and (`persist`) stored. `eligible`: the build's
    candidates read once for all its tabs (build_all); without it this tab
    reads its own."""
    if surface not in SPECS:
        raise ValueError(f"unknown surface {surface!r}; expected one of {sorted(SPECS)}")
    spec = SPECS[surface]
    if model is None:
        model, run_id = load_or_train(user_id)

    pool: list[Candidate] | None = None
    seen: list[Candidate] = []
    alias: dict[int, dict] = {}
    if surface == "next_up":
        cands = _continuations(user_id, model, limit, MAIN)
    elif surface == "side_stories":
        cands = _continuations(user_id, model, limit, SIDE)
    elif surface == "plan_to_watch":
        cands = _plan_to_watch(user_id, model, max(limit, 500))
    elif surface == "coming_soon":
        cands = _coming_soon(user_id, model, max(limit, 200))
    elif surface == "this_season":
        pool, cands, seen, alias = _this_season(user_id, model, spec, limit, eligible)
    elif surface == "hidden_gems":
        pool, cands, seen = _hidden_gems(user_id, model, spec, limit, eligible)
    else:
        skip = continuation_ids(user_id) | derived_ids() | known_story_ids(user_id)
        gone = dismissed_franchises(user_id)
        found = (eligible.retrieve(spec.min_scorers, spec.formats) if eligible is not None else
                 retrieve(user_id, min_scorers=spec.min_scorers, media_types=spec.formats))
        rows = [r for r in found if r["mal_id"] not in skip and r["franchise_id"] not in gone]
        long_model, mix = None, 0.0
        if surface == "safe_bets" and settings().safe_bets_memory_mix > 0:
            long_model = long_memory_model(user_id, model)
            mix = settings().safe_bets_memory_mix if long_model is not None else 0.0
        taken: set[int] = set()
        if surface == "discover":
            # Both rank the same pool the same way, so without this 16-19 of
            # the top 20 were shared. Safe Bets keeps the sure things;
            # Discover starts where it ends.
            taken = {r["mal_id"] for r in query(
                "SELECT mal_id FROM recommendation WHERE user_id=%s AND surface='safe_bets'",
                (user_id,))}
            rows = [r for r in rows if r["mal_id"] not in taken]
        from .recsys.ltr import context_for, surface_key
        learned = context_for(user_id, model, surface)
        pool = score_candidates(user_id, model, rows, long_model=long_model, mix=mix,
                                learned=learned, **surface_key(surface), **liked_key(surface))
        cands = rerank(pool, spec.novelty, spec.diversity_weight, limit,
                       considered=seen, profile=genre_profile(user_id),
                       ages=user_age_mix(user_id),
                       adjust=passed_over(user_id) if surface in PASSED_TABS else {})
        every = settings().discover_gems_every
        if surface == "discover" and every > 0:
            # one discovery tab: every Nth slot from Hidden Gems' own list,
            # kept under its name for filtered reads (read_ranked) but logged
            # as shown only here
            gems = build_surface(user_id, "hidden_gems", limit=limit, model=model,
                                 run_id=run_id, persist=persist, log=False, eligible=eligible)
            deep = deep_cut_ids()
            for g in gems:
                if g.mal_id in deep and not any(r.get("kind") == "deep_cut" for r in g.reasons):
                    g.reasons.append({"kind": "deep_cut"})
            cands = interleave(cands, gems, taken, every, limit, key=lambda c: c.mal_id)

    # What is kept for re-ranking: the best of the scored pool, plus anything
    # that made the default list from further down.
    kept = cands
    nov_scale = 1.0
    if pool is not None:
        # the head of the pool, plus everything the build's rerank looked at
        # (its genres shaped the diversity penalties of what came after)
        head = {c.mal_id for c in pool[:POOL_KEEP]}
        kept = pool[:POOL_KEEP] + [c for c in {x.mal_id: x for x in seen}.values()
                                   if c.mal_id not in head]
        # what rerank() applied, which depends on the whole pool
        from .recsys.scorer import novelty_scale
        nov_scale = novelty_scale(np.array([c.predicted for c in pool]),
                                  settings().novelty_ref_sd) if pool else 1.0

    from .recsys.scorer import HybridScorer
    if surface not in ("next_up", "side_stories", "coming_soon"):
        attach_reasons(user_id, kept, _user_mean(user_id), model)
        if alias:
            # the same objects in both (rerank returns the pool's candidates)
            as_sequels(list({id(c): c for c in kept + cands}.values()), alias)
    elif isinstance(model, HybridScorer):
        # continuations already carry their own "continues X" reason; add the
        # model breakdown so the ordering within them is explainable too
        extra = model.explain([c.mal_id for c in cands], [c.novelty for c in cands],
                              [c.relevance for c in cands])
        for c, reasons in zip(cands, extra):
            c.reasons.extend(r for r in reasons if r["kind"] in ("drivers", "tags"))
        from .rank import attach_evidence
        attach_evidence(user_id, cands)
    else:
        for c in cands:
            drivers = model_drivers(model, c.row) if c.row else None
            if drivers:
                c.reasons.append(drivers)
    if persist:
        save(user_id, surface, cands, run_id, kept, nov_scale, limit, log=log)
    return cands


SAVE_LOCK = 4_271_102       # pg_advisory_xact_lock(SAVE_LOCK, user): one save per user at a time


def save(user_id: int, surface: str, cands: list[Candidate], run_id: int | None,
         kept: list[Candidate] | None = None, nov_scale: float = 1.0,
         build_limit: int = BUILD_LIMIT, log: bool = True) -> None:
    pool = kept
    kept = cands if kept is None else kept
    with conn() as c, c.cursor() as cur:
        # a cron rebuild and the worker's may save the same user's tab at
        # once: both deleted, then the second insert hit the primary key
        # (audit 2026-10-23, ING-13); they now take turns
        cur.execute("SELECT pg_advisory_xact_lock(%s, %s)", (SAVE_LOCK, user_id))
        cur.execute("DELETE FROM recommendation WHERE user_id=%s AND surface=%s",
                    (user_id, surface))
        cur.executemany(
            "INSERT INTO recommendation (user_id, surface, mal_id, rank, predicted_score,"
            " final_score, novelty, reasons, model_run_id)"
            " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            [(user_id, surface, c_.mal_id, i,
              c_.shown if c_.shown is not None else c_.predicted, c_.final, c_.novelty,
              Jsonb(c_.reasons), run_id) for i, c_ in enumerate(cands, 1)],
        )
        cur.execute("DELETE FROM rec_candidate WHERE user_id=%s AND surface=%s",
                    (user_id, surface))
        cur.executemany(
            "INSERT INTO rec_candidate (user_id, surface, mal_id, franchise_id, predicted,"
            " relevance_z, personal_share, novelty, base_rank, reasons, novelty_scale,"
            " build_limit, shown, bonus, pop_bonus, risk, learned, liked)"
            " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            [(user_id, surface, c_.mal_id, c_.franchise_id, c_.predicted, c_.relevance_z,
              c_.personal_share, c_.novelty, i, Jsonb(c_.reasons), float(nov_scale),
              len(cands) if pool is None else build_limit, c_.shown, c_.bonus, c_.pop_bonus,
              c_.risk, c_.learned, c_.liked)
             for i, c_ in enumerate(kept, 1)],
        )
        # the impression log behind `malrec learn-weights`: what a tab shows
        if log:
            cur.executemany(
                "INSERT INTO rec_log (user_id, surface, mal_id, rank, predicted, relevance_z,"
                " novelty, personal_share) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                [(user_id, surface, c_.mal_id, i, c_.predicted, c_.relevance_z, c_.novelty,
                  c_.personal_share) for i, c_ in enumerate(cands[:50], 1)],
            )
        c.commit()


def build_all(user_id: int, limit: int = BUILD_LIMIT) -> dict[str, int]:
    """Every surface, then which list it was built from (refresh.stale)."""
    from .db import execute
    from .refresh import fingerprint
    built_from = fingerprint(user_id)
    model, run_id = load_or_train(user_id)
    eligible = Eligible(user_id)
    out = {}
    # next_up first (the discovery lists leave its titles to it), then
    # safe_bets before discover (which starts where safe_bets ends)
    # (Hidden Gems inside Discover is built by Discover's build)
    for s in ("next_up",) + tuple(x for x in shown_surfaces() if x != "next_up"):
        out[s] = len(build_surface(user_id, s, limit=limit, model=model, run_id=run_id,
                                   eligible=eligible))
    execute("UPDATE app_user SET built_from = %s WHERE id = %s", (built_from, user_id))
    return out


READ_SQL = """
    SELECT r.rank, r.mal_id, a.title, a.title_en, a.media_type, a.num_episodes,
           a.season_year, a.season, a.mal_mean, a.mal_popularity, a.mal_num_list_users,
           a.picture_medium, a.picture_large, a.synopsis, a.mal_genres, a.mal_studios,
           r.predicted_score, r.final_score, r.novelty, r.reasons, r.generated_at,
           le.status AS list_status, le.score AS list_score
      FROM recommendation r JOIN anime a ON a.mal_id = r.mal_id
      LEFT JOIN list_entry le ON le.user_id = r.user_id AND le.mal_id = r.mal_id
     WHERE r.user_id = %s AND r.surface = %s
     ORDER BY r.rank
     LIMIT %s OFFSET %s
"""


def read_surface(user_id: int, surface: str, limit: int = 30, offset: int = 0) -> list[dict]:
    return with_likely(user_id, query(READ_SQL, (user_id, surface, limit, offset)))


def with_likely(user_id: int, items: list[dict]) -> list[dict]:
    """Adds the likely rating range and the chance of a 9+ to each item, and
    reads the stored reasons as of today (current_reasons)."""
    from .uncertainty import band, user_quantiles
    q = user_quantiles(user_id)
    deep = deep_cut_ids()
    for it in items:
        it["likely"] = band(it.get("predicted_score"), q)
        if "reasons" in it:
            it["reasons"] = current_reasons(it["reasons"], it["mal_id"], deep)
    return items


# ---------------------------------------------------------------- re-ranking --

CAND_SQL = """
    SELECT c.mal_id, c.franchise_id, c.predicted, c.relevance_z, c.personal_share,
           c.novelty, c.base_rank, c.reasons, c.generated_at, c.novelty_scale, c.build_limit, c.shown, c.bonus,
           a.title, a.title_en, a.media_type, a.num_episodes, a.season_year, a.season,
           a.mal_mean, a.mal_popularity, a.mal_num_list_users, a.picture_medium,
           a.picture_large, a.synopsis, a.mal_genres, a.mal_studios,
           le.status AS list_status, le.score AS list_score
      FROM rec_candidate c JOIN anime a ON a.mal_id = c.mal_id
      LEFT JOIN list_entry le ON le.user_id = c.user_id AND le.mal_id = c.mal_id
     WHERE c.user_id = %s AND c.surface = %s
     ORDER BY c.base_rank
"""


@dataclass
class Filters:
    """What the viewer narrowed the list to. Empty means everything."""
    media_types: list[str] = field(default_factory=list)   # tv, movie, ona, ova, ...
    eps_min: int | None = None
    eps_max: int | None = None
    year_min: int | None = None
    year_max: int | None = None
    exclude_genres: list[str] = field(default_factory=list)

    def active(self) -> bool:
        return bool(self.media_types or self.exclude_genres) or any(
            v is not None for v in (self.eps_min, self.eps_max, self.year_min, self.year_max))

    def keep(self, r: dict) -> bool:
        if self.media_types and (r.get("media_type") or "") not in self.media_types:
            return False
        eps = r.get("num_episodes")
        # a film is one "episode"; episode filters are about series length
        if r.get("media_type") != "movie" and eps:
            if self.eps_min is not None and eps < self.eps_min:
                return False
            if self.eps_max is not None and eps > self.eps_max:
                return False
        y = r.get("season_year")
        if y is not None:
            if self.year_min is not None and y < self.year_min:
                return False
            if self.year_max is not None and y > self.year_max:
                return False
        return not (set(self.exclude_genres) & set(r.get("mal_genres") or []))


class _Share:
    def __init__(self, lam: float):
        self.personal_share = lam


# Other tabs may show a title Safe Bets also lists (Hidden Gems most of
# all): leaving them out lost more good picks than it saved (exp_toplist.py
# round 10), so the card says it is in Safe Bets too. Safe Bets, the primary
# list, carries no such tag.
def mark_shared(user_id: int, surface: str, items: list[dict]) -> list[dict]:
    """Tag each item Safe Bets also lists with also_in='safe_bets'."""
    if surface == "safe_bets" or not items:
        return items
    ids = {r["mal_id"] for r in query(
        "SELECT mal_id FROM recommendation WHERE user_id=%s AND surface='safe_bets'"
        " AND mal_id = ANY(%s)", (user_id, [it["mal_id"] for it in items]))}
    for it in items:
        if it["mal_id"] in ids:
            it["also_in"] = "safe_bets"
    return items


def mark_begun(user_id: int, items: list[dict]) -> None:
    """Say of each "starts with" reason whether the user is already into the
    series, in place: the part it names is being watched or on hold, or the
    one before it is finished. The card then says "continue with". Read with
    the card, as the list may have changed since the build."""
    starts = [x for it in items for x in it.get("reasons") or [] if x.get("kind") == "starts_with"]
    if not starts:
        return
    begun = {r["mal_id"] for r in query("""
        SELECT s.mal_id FROM unnest(%(ids)s::int[]) AS s(mal_id)
         WHERE EXISTS (SELECT 1 FROM list_entry le
                        WHERE le.user_id = %(uid)s AND le.mal_id = s.mal_id
                          AND le.status IN ('watching', 'on_hold'))
            OR EXISTS (SELECT 1 FROM relation r
                         JOIN list_entry le ON le.user_id = %(uid)s AND le.mal_id = r.dst
                        WHERE r.src = s.mal_id AND r.relation_type = 'prequel'
                          AND le.status = 'completed')""",
        {"uid": user_id, "ids": [x["mal_id"] for x in starts]})}
    for x in starts:
        x["begun"] = x["mal_id"] in begun


def _readable(rows: list[dict], surface: str, filters: Filters) -> list[dict]:
    """A stored shortlist less what is on the list now (Plan to Watch: only
    what is planned) and what the filters leave out."""
    if surface != "plan_to_watch":
        rows = [r for r in rows if r["list_status"] is None]
    else:
        rows = [r for r in rows if r["list_status"] == "plan_to_watch"]
    return [r for r in rows if filters.keep(r)]


def _reranked(user_id: int, surface: str, rows: list[dict], filters: Filters,
              upto: int) -> list[tuple[dict, float]]:
    """A RERANKED surface's stored shortlist re-ranked as the build did:
    (row, final key), at least `upto` long where the rows allow."""
    if not rows:
        return []
    spec = SPECS[surface]
    by_id = {r["mal_id"]: r for r in rows}
    cands = []
    for r in rows:
        rel = float(relevance_bonus(_Share(r["personal_share"]),
                                    np.array([r["relevance_z"]]))[0])
        cands.append(Candidate(
            mal_id=r["mal_id"], title=r["title"], franchise_id=r["franchise_id"],
            predicted=r["predicted"], novelty=r["novelty"], final=r["predicted"] + rel,
            relevance=rel, relevance_z=r["relevance_z"],
            personal_share=r["personal_share"], bonus=r["bonus"] or 0.0,
            row={"mal_genres": r["mal_genres"]}))
    ages = (user_age_mix(user_id, {r["mal_id"]: r["season_year"] for r in rows})
            if surface in AGED else None)
    # same novelty scale and cut-off as the build, so an unfiltered read
    # reproduces the stored list exactly
    scale = rows[0]["novelty_scale"]
    ranked = rerank(cands, spec.novelty * scale, spec.diversity_weight,
                    limit=max(upto, rows[0]["build_limit"]), scale_novelty=False,
                    profile=genre_profile(user_id, filters.exclude_genres), ages=ages,
                    adjust=passed_over(user_id) if surface in PASSED_TABS else {})
    return [(by_id[c.mal_id], c.final) for c in ranked]


def current_reasons(reasons: list[dict] | None, mal_id: int,
                    deep: frozenset[int]) -> list[dict] | None:
    """A stored card's reasons as of today: the deep-cut flag only while the
    title is one (popularity.deep_cut_ids) - a list built before the rule
    changed, or a gem that has since begun airing a new season, says so no
    longer without a rebuild."""
    if not reasons or mal_id in deep:
        return reasons
    return [x for x in reasons if x.get("kind") != "deep_cut"]


def read_ranked(user_id: int, surface: str, limit: int = 30, offset: int = 0,
                filters: Filters | None = None) -> list[dict]:
    """The surface narrowed by filters, re-ranked the way it was built.

    Titles that have since landed on the list drop out of every other tab at
    the next load - planned ones too, which move to the Plan to Watch tab.
    """
    rows = query(CAND_SQL, (user_id, surface))
    if not rows:
        items = read_surface(user_id, surface, limit, offset)
        return items if surface == "plan_to_watch" else [
            it for it in items if it.get("list_status") is None]
    filters = filters or Filters()
    rows = _readable(rows, surface, filters)
    if not rows:            # the filters (or the user's list) left nothing of the shortlist
        return []
    every = settings().discover_gems_every
    if surface == "discover" and every > 0:
        # one discovery tab: re-ranked as built, Discover's and Hidden Gems'
        # shortlists each on its own, every Nth slot from the latter
        gems = _reranked(user_id, "hidden_gems",
                         _readable(query(CAND_SQL, (user_id, "hidden_gems")), "hidden_gems",
                                   filters), filters, offset + limit)
        deep = deep_cut_ids()
        for r, _ in gems:
            if (r["mal_id"] in deep
                    and not any(x.get("kind") == "deep_cut" for x in (r["reasons"] or []))):
                r["reasons"] = [*(r["reasons"] or []), {"kind": "deep_cut"}]
        taken = {r["mal_id"] for r in query(
            "SELECT mal_id FROM recommendation WHERE user_id=%s AND surface='safe_bets'",
            (user_id,))}
        ordered = interleave(_reranked(user_id, surface, rows, filters, offset + limit), gems,
                             taken, every, max(offset + limit, rows[0]["build_limit"]),
                             key=lambda t: t[0]["mal_id"])
    elif surface in RERANKED:
        ordered = _reranked(user_id, surface, rows, filters, offset + limit)
    else:
        ordered = [(r, r["predicted"]) for r in rows]
    out = []
    for i, (r, final) in enumerate(ordered[offset:offset + limit], offset + 1):
        out.append({"rank": i, "mal_id": r["mal_id"], "title": r["title"],
                    "title_en": r["title_en"], "media_type": r["media_type"],
                    "num_episodes": r["num_episodes"], "season_year": r["season_year"],
                    "season": r["season"], "mal_mean": r["mal_mean"],
                    "mal_popularity": r["mal_popularity"],
                    "mal_num_list_users": r["mal_num_list_users"],
                    "picture_medium": r["picture_medium"], "picture_large": r["picture_large"],
                    "synopsis": r["synopsis"], "mal_genres": r["mal_genres"],
                    "mal_studios": r["mal_studios"],
                    "predicted_score": r["shown"] if r["shown"] is not None else r["predicted"],
                    "final_score": float(final), "novelty": r["novelty"],
                    "reasons": r["reasons"], "generated_at": r["generated_at"],
                    "list_status": r["list_status"], "list_score": r["list_score"]})
    return with_likely(user_id, out)
