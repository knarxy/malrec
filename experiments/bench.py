"""The benchmark every ranking change is checked against (make bench).

Same protocol as the experiments, but frozen and run through the production
code, so a difference between two runs can only come from a code change:

  data      one snapshot of the sampled public lists, the item catalogue and
            the reference profile's list (`--snapshot`, kept on the server
            under experiments/bench/data, never in git). The live database
            keeps changing; the benchmark does not.
  population model
            fitted on 72 % of the snapshot's users, its stacker on 13 %; the
            rest are evaluated and never seen by anything fitted. Cached by a
            hash of the population code (cf.py, hybrid.py, items.py) - a run
            after a ranking change takes minutes, a change to the population
            layer refits it (about 15 minutes).
  per user  production all the way: recsys.hybrid.fit_user with the
            configured blend, recsys.scorer.HybridScorer, rank.score_candidates
            (relevance, popularity prior, risk) and rank.rerank (novelty,
            genre balance) - the Safe Bets build minus the database, with
            the long-memory model (safe_bets_memory_mix) and each tab's
            learned order when configured, as served. Pool: what
            eligible_candidates allows (not on the list at the cutoff, main
            format, not NSFW, >= 2000 scorers, aired, prerequisites
            completed), side stories, recaps and Up Next's continuations left
            out (recsys/pool.py), and since 2026-11-06 every sequel and the
            film retellings of what the user started (surfaces.known_story_ids).
            Entries added after the cutoff stay in it:
            a title dropped later is a miss the top 10 can show (bad10).

Groups: held-out users given 25 / 150 / 400 of their list entries before
the cutoff, and the reference profile (settings.malrec_user) over 8
temporal splits. Candidates, and the liked titles to find, are those that
had begun airing by the cutoff (AIRED_ONLY).

The cutoff is one for everyone (ASOF, --asof DAYS before the snapshot, 182
by default since 2026-11-08): the population model, the stacker, the
learned orders and MAL's member and scorer counts (as_of_popularity) know
only what came before it, and a held-out user's ratings after it are the
future - as production stands at any moment. --asof 0 splits each user
instead (the newest 20 % of their ratings the future), which put the median
user's cutoff 3.9 years before the snapshot, with today's popularity, score
and co-watching. Runs compare only with runs at the same cutoff.

Metrics, per user (paired between runs):
  rho / rmse   rank correlation and error of the shown score on the future
               ratings
  r50          share of liked future titles (>= max(own mean, 7)) in the
               Safe Bets top 50
  ips50        the same with each liked title weighted by 1 / the share of
               fit lists it is on, so following popularity alone scores
               little
  hit10        share of the top 10 they went on to like
  bad10        share of the top 10 they rated a point under their mean or
               dropped
  like50       of the top 50 titles the user went on to rate or drop, the
               share they liked: how often a pick lands once it is watched,
               which recall cannot tell from how often it is watched at all
  lauc / lndcg Safe Bets' order among the candidates the user went on to
               rate or drop: the chance a liked one stands before one not
               liked, and the nDCG of that condensed list (liked_order) -
               whether the tab's order follows what they will like
  sbrho20      rank correlation of Safe Bets' first 20 with the scores on
               their cards (described)
  r50new / r50old
               r50 for the liked titles at most a year old at the cutoff and
               for the older ones (described: recall alone rewards a list
               for drifting to the new season)
  any_r50 / any_r50new / any_r50old
               r50 of the three tabs' first 50 together: unchanged when a
               title only moves from one tab to another (described)
  disc_* / gems_*
               the same four for the Discover and Hidden Gems lists (Discover
               without the Safe Bets list, as production builds it; Hidden Gems
               from its pool rule, recsys/popularity.py gems_popularity)
  hit10p / r50p (and disc_, gems_, any_)
               hit10 and r50 on the liked titles that are not this season's
               or the last one's (SEASON_DAYS): what a list finds beyond
               what the This Season tab shows anyway (described)
  q50 (and disc_, gems_, any_)
               share of the titles the user went on to put on Plan to Watch
               in the first 50: wanted, whatever became of them (described)
and per group: overlap (mean Jaccard of two users' top 20 - lower is more
personal) and pop# (median MAL popularity rank of the top 20).

With --whole N a further group reads N held-out users on their whole list
before the cutoff (WHOLE_USERS): how production meets a list. The sampled
groups show the model a random 25 / 150 / 400 entries of a list and take
the rest out of the candidates as known.

The gate (audit 2026-10-23, P1-9): only the PRIMARY metrics of the sampled
groups decide, as one family of paired tests with Holm's correction at
ALPHA - a run that compared forty metrics at two standard errors each failed
by chance about once in two. "better"/"WORSE" is a change that survives the
correction; "better?"/"worse?" one beyond two standard errors that does not,
or any change of a metric that is only described; otherwise "noise" (or
"same" when nothing moved). A WORSE, or a reference profile whose rho loses
on more splits than it wins, fails the run (exit 1). Each tab's recall of
the older liked titles (r50old) is in the family too: recall alone rewards
a list for drifting to the new season - a learned order at weight 0.75
passed every other primary metric that way (2026-10-25). Discover is gated
on its IPS recall instead of its plain recall (2026-11-06): it is the tab
for what a user would like but not come across on their own, and plain
recall counts a hit on the season's most popular show like a find.

Since 2026-12-05 each tab is gated by what it is for (the owner: Safe Bets
by "liked", Discover by "found"): Safe Bets by lauc / lndcg / bad10, its
finding (hit10, r50, r50old) and the two shown tabs' together (any2_r50) as
non-inferiority GUARDS - a change clearly below -margin * base (the upper
end of its 2-se interval under it) fails the run. Discover and Hidden Gems
are gated as before.

  python -m experiments.bench --snapshot        freeze the data (once)
  python -m experiments.bench                   run, compare with baseline.json
  python -m experiments.bench --save-baseline   run and make it the baseline
  python -m experiments.bench --freeze          the live tables as the first frozen
                                                run read them (an experiment's arms)
  python -m experiments.bench --freeze --tag x- --arm a:safe_bets_liked=1 --arm ...
                                                serving-only arms from the same fits,
                                                bench/x-<arm>.json each (ARMS)

Where a run's time goes (2026-12-05, 40 users a group, sampled across the
workers): two thirds in the user models' fits (fit_user; half of it
model.choose_alpha's Cholesky factorisations - LAPACK - and the numpy around
them), 29 % in building the three tabs, the rest in Up Next and the
metrics. An arm costs the tab builds only.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import itertools
import json
import os
import pickle
import resource
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from malrec import rank
from malrec.config import settings
from malrec.eval import spearman
from malrec.recsys import backlog, ltr, next_order, parallel, popularity
from malrec.recsys import pool as discovery_pool
from malrec.recsys.cf import CFParams, PopulationModel
from malrec.recsys.hybrid import fit_stacker, fit_user, split_user, unit_hash
from malrec.recsys.scorer import HybridScorer
from malrec.recsys.service import blend_mode, blend_opts
from malrec.surfaces import AGED, SPECS

HERE = Path(__file__).resolve().parent / "bench"
DATA = HERE / "data"
BASELINE = HERE / "baseline.json"
LATEST = HERE / "latest.json"
SRC = Path(__file__).resolve().parents[1] / "src" / "malrec"
POP_CODE = ("recsys/cf.py", "recsys/hybrid.py", "recsys/items.py", "recsys/series.py")

SEED = 3
BUDGETS = (25, 150, 400)
REF_SPLITS = (25, 30, 35, 40, 45, 50, 55, 60)
LIMIT = 60
STATUS = ("watching", "completed", "on_hold", "dropped", "plan_to_watch")
# what the gate decides on (per sampled group): the shown score's order, and
# each tab's recall and top-10 hits, plus Safe Bets' misses
# - and since 2026-11-06 Discover by its purpose: the liked titles it finds
# weighted by how few lists they are on (disc_ips50), not plain recall,
# which rewards a list for drifting to the popular titles Safe Bets is for
# - and since 2026-12-05 each tab by what it is for (the owner: Safe Bets by
# "liked", Discover by "found"): Safe Bets by how its order lands among the
# titles the user went on to rate or drop (lauc, lndcg) and its misses
# (bad10); its finding (hit10, r50, r50old) and the two shown tabs' together
# (any2_r50) are guards, allowed to give up at most GUARDS' share of the base
PRIMARY = ("rho", "lauc", "lndcg", "bad10", "disc_ips50", "disc_hit10", "gems_r50",
           "gems_hit10", "disc_r50old", "gems_r50old")
# Non-inferiority (per sampled group, and on whole lists): the change may not
# be clearly below -margin * base - upper end of its 2-se interval under it,
# "INFERIOR", fails the run; "within" when the lower end is above it,
# "unclear" otherwise. Safe Bets may find a tenth less once Discover is the
# tab for finding; the shown tabs together hardly less.
GUARDS = {"hit10": 0.10, "r50": 0.10, "r50old": 0.10, "any2_r50": 0.03}
OBJECTIVE = "safe_bets liked, discover found (2026-12-05)"
ALPHA = 0.05
# Candidates and the likes to find are the titles that had begun airing by a
# user's cutoff, as a tab could only show those then (since 2026-11-07; before,
# 41 % of the liked future titles had not aired at the cutoff - 73 % of the
# new ones - and still counted, with the popularity they reached later).
AIRED_ONLY = True
ASOF_DAYS: int | None = None        # --asof (0 / None: each user's own split)
# --unread: only held-out users the baseline has not evaluated. Every run reads
# the same first 300 a group, so a setting chosen on them may fit them; its
# numbers compare with its own arms, not with the baseline's.
UNREAD = False
# --part K/N: only these held-out users, a fixed split by their id. The best of
# many arms on one draw is partly luck: choose on 1/2, confirm on 2/2.
PART: tuple[int, int] | None = None
# At one cutoff, what users went on to watch leaves out what they logged in
# bulk (recsys/backlog.py: undated, on a day with this many of their entries):
# seen long ago, logged later, so no find. 0: everything rated after it counts.
BACKLOG_EVAL = backlog.BACKLOG_DAY
ASOF: dt.datetime | None = None     # the global cutoff it gives (run)
# A further group at one cutoff (--whole N): held-out users on their whole
# list before it, from WHOLE_MIN entries - how production meets a list. The
# sampled groups show the model a random 25 / 150 / 400 entries of lists that
# are mostly longer and take the rest out of the candidates as known; every
# app account's list has more than 60 ratings, the median about 500
# (2026-11-12), and nothing is known about a title but what the list says.
WHOLE_USERS = 0
WHOLE_MIN = 60
WHOLE = "whole lists"
HIGHER = {"rho": True, "rmse": False, "lauc": True, "lndcg": True, "sbrho20": True,
          "r50": True, "ips50": True, "hit10": True,
          "bad10": False, "agegap": False, "disc_r50": True, "disc_ips50": True,
          "disc_hit10": True, "disc_bad10": False, "disc_agegap": False, "gems_r50": True,
          "gems_ips50": True, "gems_hit10": True, "gems_bad10": False, "gems_agegap": False,
          "r50new": True, "r50old": True, "disc_r50new": True, "disc_r50old": True,
          "gems_r50new": True, "gems_r50old": True, "like50": True, "disc_like50": True,
          "gems_like50": True, "any_r50": True, "any_r50new": True, "any_r50old": True,
          "any2_r50": True,
          # the titles the user went on to put on Plan to Watch, in a tab's first 50
          "q50": True, "disc_q50": True, "gems_q50": True, "any_q50": True,
          # hits and recall beyond what is airing (SEASON_DAYS): not This Season's titles
          "hit10p": True, "r50p": True, "disc_hit10p": True, "disc_r50p": True,
          "gems_hit10p": True, "gems_r50p": True, "any_r50p": True,
          # Up Next and Side Stories as served (described)
          "un_r5": True, "un_r10": True, "un_mrr": True, "un_lr5": True, "un_cover": True,
          "ss_r5": True, "ss_r10": True, "ss_mrr": True, "ss_lr5": True, "ss_cover": True}
CFG = settings()


# ---------------------------------------------------------------- snapshot --

def snapshot() -> None:
    """Freeze the data. Streamed into columns (db.stream), so the sample can
    grow to tens of millions of entries without the snapshot needing more
    than a few hundred MB."""
    from array import array

    from malrec.db import one, query, stream
    from malrec.recsys.items import ItemStore
    from malrec.surfaces import derived_ids
    t0 = time.time()
    DATA.mkdir(parents=True, exist_ok=True)
    cols = (array("i"), array("i"), array("b"), array("b"), array("d"))
    code = {s: k for k, s in enumerate(STATUS)}
    for u, m, sc, st, a in stream("""
            SELECT r.user_id, r.mal_id, r.score, r.status,
                   extract(epoch FROM coalesce(r.finished_at::timestamptz, r.updated_at))::float8
              FROM cf_rating r JOIN cf_user u ON u.id = r.user_id
             WHERE u.state = 'done' AND r.updated_at IS NOT NULL
             ORDER BY r.user_id, 5, r.mal_id"""):
        for col, v in zip(cols, (u, m, sc, code.get(st, 1), a)):
            col.append(v)
    np.savez_compressed(DATA / "entries.npz", user=np.frombuffer(cols[0], dtype=np.int32),
                        mal_id=np.frombuffer(cols[1], dtype=np.int32),
                        score=np.frombuffer(cols[2], dtype=np.int8),
                        status=np.frombuffer(cols[3], dtype=np.int8),
                        at=np.frombuffer(cols[4], dtype=np.float64))
    ref_name = CFG.malrec_user
    uid = one("SELECT id FROM app_user WHERE mal_username=%s", (ref_name,))["id"]
    le = query("""SELECT mal_id, score, status,
                         coalesce(finished_at::timestamptz, updated_at, now()) AS at
                    FROM list_entry WHERE user_id=%s""", (uid,))
    cal = one("SELECT metrics->'calibration' c FROM model_run WHERE user_id=%s"
              " AND metrics ? 'calibration' ORDER BY id DESC LIMIT 1", (uid,))
    cal = (cal or {}).get("c") or {}
    with open(DATA / "static.pkl", "wb") as f:
        pickle.dump({"store": ItemStore.load(), "derived": set(derived_ids()),
                     "ref": {"le": le, "cal": (float(cal.get("slope", 1.0)),
                                               float(cal.get("intercept", 0.0)))},
                     "created": dt.datetime.now(dt.UTC).isoformat()}, f)
    print(f"snapshot: {len(set(cols[0]))} users, {len(cols[0])} entries, reference {len(le)}, "
          f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB "
          f"[{time.time() - t0:.0f}s]")


class Entries(Mapping):
    """The snapshot's list entries by user, kept as columns; one user's
    entries become dicts ({mal_id, score, status, at}) only when asked for -
    as dicts all at once they would not fit in memory on a large sample."""

    def __init__(self, user, mal_id, score, status, at):
        order = np.argsort(user, kind="stable")          # keeps each user's own order
        self.user, self.mal_id = user[order], mal_id[order]
        self.score, self.status, self.at = score[order], status[order], at[order]
        uniq, start, count = np.unique(self.user, return_index=True, return_counts=True)
        self._span = {int(u): (int(a), int(a + c)) for u, a, c in zip(uniq, start, count)}
        self._n_scored = dict(zip(uniq.tolist(),
                                  np.add.reduceat((self.score > 0).astype(np.int64),
                                                  start).tolist()))

    def __getitem__(self, u) -> list[dict]:
        a, b = self._span.get(int(u), (0, 0))
        return [{"mal_id": m, "score": sc, "status": STATUS[st],
                 "at": dt.datetime.fromtimestamp(t, dt.UTC)}
                for m, sc, st, t in zip(self.mal_id[a:b].tolist(), self.score[a:b].tolist(),
                                        self.status[a:b].tolist(), self.at[a:b].tolist())]

    def __iter__(self):
        return iter(self._span)

    def __len__(self) -> int:
        return len(self._span)

    def before(self, t: float) -> Entries:
        """The entries dated before epoch time `t`."""
        keep = self.at < t
        return Entries(self.user[keep], self.mal_id[keep], self.score[keep],
                       self.status[keep], self.at[keep])

    def users_with_scored(self, n: int) -> list[int]:
        """Users with at least `n` scores, sorted."""
        return sorted(u for u, k in self._n_scored.items() if k >= n)

    def columns(self, users) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(user, mal_id, score) of these users' entries, in `users` order."""
        idx = np.concatenate([np.arange(*self._span[u]) for u in users if u in self._span]
                             or [np.zeros(0, dtype=np.int64)])
        return self.user[idx], self.mal_id[idx], self.score[idx]


def load_snapshot():
    z = np.load(DATA / "entries.npz")
    entries = Entries(z["user"], z["mal_id"], z["score"], z["status"], z["at"])
    with open(DATA / "static.pkl", "rb") as f:
        static = pickle.load(f)
    return entries, static


# ------------------------------------------------------------ population --

# --freeze: the live tables a run reads (franchise, series, members, relations)
# as the first frozen run read them, so the arms of one experiment see the
# same data even when a sync changes it between them; delete it to start over
FROZEN = DATA / "live.pkl"
LIVE: dict | None = None


def frozen(key: str, read):
    """read(), or with --freeze what it returned on the first frozen run."""
    if LIVE is None:
        return read()
    if key not in LIVE:
        LIVE[key] = read()
        FROZEN.write_bytes(pickle.dumps(LIVE))
    return LIVE[key]


# set by run(): a hash of the live series and franchise tables (groupings)
GROUPS = ""
# set by run(): the snapshot's day and every title's rank by age-fair member
# count (recsys/popularity.py), for the Hidden Gems pool rule
SNAP_DAY = dt.date(2026, 10, 10)
GEM_RANKS: dict[int, int] = {}            # the age-fair rank, for the tail metric
GEM_BARS: list[float] = [0.0, 0.0]          # popularity.bars, for the pool rule
# set by run(): when the population model's lists watched each title (ltr.Activity)
ACTIVITY: ltr.Activity | None = None


def popularity_columns(store, day: dt.date) -> None:
    """Members and start dates are not in the snapshot: they come from the
    live table (ten days on, a few percent more members for new titles), the
    ranks are taken as of the snapshot's day."""
    from malrec.db import query
    rows = frozen("members", lambda: query(
        "SELECT mal_id, mal_num_list_users, start_date FROM anime"))
    for r in rows:
        row = store.rows.get(r["mal_id"])
        if row is not None:
            row["members"], row["start_date"] = r["mal_num_list_users"], r["start_date"]
    store.changed()
    GEM_RANKS.clear()
    GEM_RANKS.update(popularity.grown_ranks(
        ((r["mal_id"], r["mal_num_list_users"], r["start_date"]) for r in rows), day))
    GEM_BARS[:] = popularity.bars(r["mal_num_list_users"] for r in rows)
    GEM.clear()


AS_OF_PRIOR = 5.0     # pseudo-entries at the sample's overall share


def as_of_popularity(store, entries, t: dt.datetime) -> None:
    """MAL's member and scorer counts and popularity rank as they stood at
    `t` (ASOF), estimated from the sample: today's count times the share of
    the title's sample entries (not merely planned) dated before `t`, pulled
    toward the sample's overall share by AS_OF_PRIOR. MAL keeps no history;
    its mean score stays today's."""
    real = entries.status != STATUS.index("plan_to_watch")
    ids = entries.mal_id[real].astype(np.int64)
    early = entries.at[real] < t.timestamp()
    n = np.bincount(ids)
    nb = np.bincount(ids[early], minlength=len(n))
    overall = float(early.mean())
    for m, r in store.rows.items():
        k, kb = (int(n[m]), int(nb[m])) if m < len(n) else (0, 0)
        f = (kb + AS_OF_PRIOR * overall) / (k + AS_OF_PRIOR)
        for col in ("members", "mal_num_scoring_users"):
            if r.get(col):
                r[col] = max(1, round(r[col] * f))
    by_members = sorted((m for m, r in store.rows.items() if r.get("members")),
                        key=lambda m: -store.rows[m]["members"])
    for rank_, m in enumerate(by_members, 1):
        store.rows[m]["mal_popularity"] = rank_
    store.changed()
    rows = [(m, r["members"], r.get("start_date")) for m, r in store.rows.items()
            if r.get("members")]
    GEM_RANKS.clear()
    GEM_RANKS.update(popularity.grown_ranks(rows, t.date()))
    GEM_BARS[:] = popularity.bars(r[1] for r in rows)
    GEM.clear()


def retellings() -> list[tuple[int, int]]:
    """(film / OVA / special, the title it is another version of), as
    surfaces.RETOLD_SQL reads them."""
    from malrec.db import query
    return [(r["src"], r["dst"]) for r in query(
        "SELECT DISTINCT r.src, r.dst FROM relation r JOIN anime a ON a.mal_id = r.src"
        " WHERE r.relation_type = 'alternative_version'"
        " AND a.media_type IN ('movie', 'special', 'tv_special', 'ova')")]


GEM: dict[int, bool] = {}          # gem()'s answers; emptied when members or bars change


def gem(row) -> bool:
    m = row["mal_id"]
    if m not in GEM:
        GEM[m] = popularity.is_gem(row, CFG.gems_popularity, (GEM_BARS[0], GEM_BARS[1]), SNAP_DAY)
    return GEM[m]


def groupings(store) -> str:
    """Series and franchises come from the live tables, not the snapshot:
    they are derived from MAL's relations by code (recsys/series.py), and a
    change to that code is what a run should measure. Overwrites the
    snapshot store's franchise ids; returns a hash of both tables."""
    from malrec.db import query
    fr = {r["mal_id"]: r["franchise_id"] for r in frozen("franchise", lambda: query(
        "SELECT mal_id, franchise_id FROM franchise"))}
    se = {r["mal_id"]: r["series_id"] for r in frozen("series", lambda: query(
        "SELECT mal_id, series_id FROM series"))}
    for m, row in store.rows.items():
        row["franchise_id"] = fr.get(m, m)
    store.changed()
    return hashlib.sha256(repr((sorted(fr.items()), sorted(se.items()))).encode()).hexdigest()[:8]


def code_hash() -> str:
    h = hashlib.sha256()
    for p in POP_CODE:
        h.update((SRC / p).read_bytes())
    # the stacker's training lists are series-weighted
    h.update(f"{GROUPS}".encode())
    h.update(repr(vars(CFParams())).encode())
    h.update(str(CFG.relevance_ease).encode())
    snap = DATA / "entries.npz"         # a new snapshot is new data: refit
    if snap.exists():
        st = snap.stat()
        h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:12]


def population(entries, store, A, B, cache: bool = True, drop: frozenset[int] = frozenset()):
    """The population model and stacker on users A / B; `drop` titles are
    left out of everything (an experiment's hidden titles; then no cache)."""
    stem = f"popT{ASOF.date()}-" if ASOF is not None else "pop-"
    path = DATA / f"{stem}{code_hash()}.pkl"
    cache = cache and not drop
    if cache and path.exists():
        with open(path, "rb") as f:
            return pickle.load(f), "cached"
    u, m, sc = entries.columns(A)
    if drop:
        keep = ~np.isin(m, np.fromiter(drop, dtype=np.int64))
        u, m, sc = u[keep], m[keep], sc[keep]
    oa, oi = u.astype(np.int64), m.astype(np.int64)
    r = sc > 0
    pop = PopulationModel(CFParams()).fit(oa[r], oi[r], sc[r].astype(np.float64))
    pop.fit_occurrence(oa, oi)
    if CFG.relevance_ease:
        pop.fit_ease(oa, oi)
    stacker = fit_stacker(pop, {u: [(e["mal_id"], float(e["score"]), e["at"])
                                    for e in entries[u] if e["score"] > 0
                                    and e["mal_id"] not in drop] for u in B},
                          store, seed=SEED)
    if cache:
        for old in DATA.glob(f"{stem}*.pkl"):
            old.unlink()
        with open(path, "wb") as f:
            pickle.dump((pop, stacker), f)
    return (pop, stacker), "fitted"


# --------------------------------------------------------------- per user --

def examples(seen, cutoff):
    """A list's entries as a user model's input (shared with the ranker's
    training, recsys/ltr.py)."""
    return ltr.history_examples(seen, cutoff)


def profile_of(listed: dict[int, float], store) -> dict[str, float]:
    """surfaces.genre_profile on in-memory data."""
    return ltr.genre_mix(listed, store)


# ------------------------------------------------------- learned order --

# set by run(): the learned order of each tab switched on (ltr.SURFACES)
RANKERS: dict[str, ltr.OrderRanker] = {}
# what this process trained with LightGBM (run() starts afresh after it)
TRAINED: list[str] = []
# set by run(): per title, the share of fit lists it is on (+1 / +2), for
# IPS recall - a hit on a title everyone watches says little, so each liked
# title counts 1 / propensity and following popularity alone does not score
PROP: np.ndarray = np.zeros(0)


def ranker_path(pool, surface: str):
    """Where a tab's learned order for this population model is cached: keyed
    with recsys/ltr.py's, rank.py's and recsys/pool.py's code, the tab, its
    pool and the ranking settings (ltr.fingerprint)."""
    pool_key = (f"{CFG.gems_popularity}:{len(pool)}".encode()   # the shipped rule keeps old keys
                if surface == "hidden_gems" and CFG.gems_popularity != "rank"
                else f"n{len(pool)}".encode())
    h = hashlib.sha256((SRC / "recsys/ltr.py").read_bytes() + (SRC / "rank.py").read_bytes()
                       + (SRC / "recsys/pool.py").read_bytes()
                       + ltr.fingerprint().encode() + surface.encode()
                       + ",".join(ltr.feature_names(surface)).encode() + pool_key
                       + (f"asof{ASOF.date()}".encode() if ASOF is not None else b"")
                       ).hexdigest()[:8]
    return DATA / f"ltr-{code_hash()}-{h}.pkl"


def tab_pools(store, pool_all, gems_all) -> dict[str, tuple[list[int], list[int] | None]]:
    """Each tab with a learned order switched on -> the pool it learns on,
    and for Discover Safe Bets'."""
    pools = {"safe_bets": (pool_all, None), "discover": (pool_all, pool_all),
             "hidden_gems": ([m for m in gems_all if gem(store.rows[m])], None)}
    return {tab: pools[tab] for tab, setting in ltr.SURFACES.items() if getattr(CFG, setting) > 0}


def order_rankers(entries, store, pop, stacker, B, tabs: dict
                  ) -> tuple[dict[str, ltr.OrderRanker], dict[str, str]]:
    """The tabs' learned orders (tab -> its pool and, for Discover, Safe
    Bets') for the benchmark's population model, on its stacker users - as
    `malrec ranker train` does for the live one; cached (ranker_path), the
    newest 60 kept. The missing ones learn in one pass (ltr.train_tabs)."""
    out, how, todo = {}, {}, {}
    for tab, (pool, taken) in tabs.items():
        path = ranker_path(pool, tab)
        if path.exists():
            path.touch()
            out[tab], how[tab] = ltr.OrderRanker.loads(path.read_bytes()), "cached"
        else:
            todo[tab] = (pool, taken)
    lists = {u: entries[u] for u in B}
    started = {m: r["start_date"] for m, r in store.rows.items() if r.get("start_date")}
    # ranker_train_window_days: every training query at one moment, before the cutoff
    windows = ltr.train_windows(ASOF or dt.datetime.fromtimestamp(float(entries.at.max()) + 1,
                                                                  dt.UTC))
    trained = (ltr.train_tabs(pop, stacker, store, todo, lists, started=started,
                              activity=ACTIVITY, windows=windows) if todo else {})
    for tab, r in trained.items():
        ranker_path(tabs[tab][0], tab).write_bytes(r.dumps())
        out[tab], how[tab] = r, "trained"
        TRAINED.append(tab)
    for old in sorted(DATA.glob("ltr-*.pkl"), key=lambda f: f.stat().st_mtime)[:-60]:
        old.unlink()
    return out, how


def order_ranker(entries, store, pop, stacker, B, pool, surface: str = "safe_bets",
                 taken_pool: list[int] | None = None) -> tuple[ltr.OrderRanker, str]:
    """One tab's learned order (order_rankers), for the experiment scripts."""
    found, how = order_rankers(entries, store, pop, stacker, B, {surface: (pool, taken_pool)})
    return found[surface], how[surface]


def make_scorer(pop, stacker, store, sc, im, li, calibration, scorer_cls=HybridScorer,
                um=None, **attrs):
    """The user's production scorer. Experiments pass a HybridScorer subclass
    (and attributes for it) to try a change to one part, and a fitted `um`
    to share it between variants."""
    if um is None:
        um = fit_user(pop, stacker, store, sc, im, mode=blend_mode(len(sc)),
                      **blend_opts(), listed=li)
    scorer = scorer_cls(um, CFG.model_mode, {}, {}, calibration,
                        {e.mal_id: e.score for e in sc}, {})
    for k, v in attrs.items():
        setattr(scorer, k, v)
    return scorer


def year_of(store):
    def f(m: int) -> int | None:
        return (store.rows.get(m) or {}).get("season_year")
    return f


def ranked(scorer, rows, li, familiar, store, surface: str = "safe_bets",
           taken: frozenset[int] | set[int] = frozenset(), history: list[dict] | None = None,
           long_model=None, cutoff=None):
    """One tab's build (surfaces.build_surface minus the database): the scored
    pool (Candidates, best first) and the reranked list. `history` (the list
    entries the user model saw) feeds the learned order's taste features and,
    with `cutoff`, the release-age balance (surfaces.user_age_mix);
    `long_model` is Safe Bets' every-rating-equal model (safe_bets_memory_mix)."""
    ref_year = cutoff.year if cutoff is not None else None
    spec = SPECS[surface]
    if surface == "hidden_gems":
        rows = [r for r in rows if gem(store.rows[r["mal_id"]])]
    if taken:                                   # Discover starts where Safe Bets ends
        rows = [r for r in rows if r["mal_id"] not in taken]
    ranker = RANKERS.get(surface)
    learned = (ltr.RankContext(ranker, familiar, profile_of(li, store), len(scorer._scores),
                               ltr.mix_weight(surface, len(scorer._scores)),
                               ltr.user_taste(history or [], store),
                               ltr.age_taste(history or [], store, ref_year)
                               if ref_year is not None else None, ACTIVITY,
                               cutoff.timestamp() if cutoff is not None else None)
               if ranker is not None else None)
    ages = (rank.age_mix(history or [], year_of(store), ref_year)
            if ref_year is not None and surface in AGED else None)
    mix = CFG.safe_bets_memory_mix if long_model is not None else 0.0
    real = rank.familiar_genres
    rank.familiar_genres = lambda _uid: familiar
    try:
        pool = rank.score_candidates(None, scorer, rows, enrich=False, long_model=long_model,
                                     mix=mix, learned=learned, **ltr.surface_key(surface),
                                     **rank.liked_key(surface))
    finally:
        rank.familiar_genres = real
    top = rank.rerank(pool, spec.novelty, spec.diversity_weight, LIMIT,
                      considered=[], profile=profile_of(li, store), ages=ages)
    return pool, top


def safe_bets(pop, stacker, store, sc, im, li, pool_rows, calibration, familiar,
              scorer_cls=HybridScorer, um=None, **attrs):
    """The Safe Bets build for one user, through the production functions."""
    scorer = make_scorer(pop, stacker, store, sc, im, li, calibration, scorer_cls, um, **attrs)
    _, top = ranked(scorer, pool_rows, li, familiar, store)
    return scorer, [c.mal_id for c in top]


def ips50(top: list[int], liked: set[int]) -> float:
    """Recall@50 with each liked title weighted by 1 / propensity (PROP)."""
    def w(m: int) -> float:
        return 1.0 / (float(PROP[m]) if 0 <= m < len(PROP) and PROP[m] > 0 else 1.0)
    return sum(w(t) for t in set(top[:50]) & liked) / sum(w(t) for t in liked)


def age_metrics(top: list[int], ages, prefix: str = "") -> dict:
    """How far the top 20's release-age mix is from the user's own (rank.age_mix
    of their history; total variation distance, 0 = the same mix, 1 = no
    overlap), the share of it at most a year old and five or more years old
    (old20, the back catalogue). Recall rewards recent
    titles by construction - what people rate next is mostly what just
    aired - so this is what catches a list drifting to the new season."""
    if ages is None or len(top) < 20:
        return {}
    b = [ages.bucket(m) for m in top[:20]]
    b = [x for x in b if x is not None]
    if not b:
        return {}
    q = np.bincount(b, minlength=len(ages.share)) / len(b)
    return {f"{prefix}agegap": float(0.5 * np.abs(q - ages.share).sum()),
            f"{prefix}new20": float(np.mean([x == 0 for x in b])),
            f"{prefix}old20": float(np.mean([x >= 2 for x in b]))}


def age_recall(top: list[int], liked: set[int], store, ref_year: int, prefix: str = "",
               n: int = 50) -> dict:
    """recall@50 (the first `n`) apart for the liked titles at most a year old
    at the cutoff (r50new, rank.AGE_EDGES' first bucket) and the older ones
    (r50old): what people rate next is mostly what just aired, so recall
    alone rewards a list for drifting to the new season."""
    def bucket(m: int) -> int | None:
        y = (store.rows.get(m) or {}).get("season_year")
        return None if y is None else rank.age_bucket(ref_year - y)
    out = {}
    for name, part in (("new", {x for x in liked if bucket(x) == 0}),
                       ("old", {x for x in liked if (bucket(x) or 0) >= 1})):
        if len(part) >= 2:
            out[f"{prefix}r50{name}"] = len(set(top[:n]) & part) / len(part)
    return out


# A title that began airing at most this many days before the cutoff is this
# season's or the last one's: what the This Season tab lists, which the
# benchmark does not build. A third of the liked titles the discovery tabs
# find are such (2026-11-12), and an order learned at the cutoff finds more
# of them and fewer of the rest - a move between tabs the union of the three
# (any_r50) cannot see.
SEASON_DAYS = 120


def past_season(store, liked: set[int], day: dt.date) -> set[int]:
    """The liked titles that are not this season's (SEASON_DAYS)."""
    def airing(m: int) -> bool:
        start = (store.rows.get(m) or {}).get("start_date")
        return start is not None and (day - start).days <= SEASON_DAYS
    return {m for m in liked if not airing(m)}


def past_metrics(top: list[int], past: set[int], prefix: str) -> dict:
    """hit@10 and recall@50 on the liked titles beyond this season (described)."""
    out = {}
    if len(top) >= 10:
        out[f"{prefix}hit10p"] = len(set(top[:10]) & past) / 10
    if len(past) >= 3:
        out[f"{prefix}r50p"] = len(set(top[:50]) & past) / len(past)
    return out


def repeats(top: list[int], store, prefix: str = "") -> dict:
    """Share of the top 20 whose franchise already appeared higher up: 0
    with one title per franchise (rank.rerank); what a looser collapse
    lets through (results_grouplevel_2026-10-16.txt)."""
    if len(top) < 20:
        return {}
    fr = [store.rows[m].get("franchise_id") or m for m in top[:20]]
    return {f"{prefix}rep20": 1.0 - len(set(fr)) / len(fr)}


DMIX_EVERY = (2, 3, 5)


def interleave(main: list[int], extra: list[int], skip: set[int], every: int,
               limit: int = 60) -> list[int]:
    """surfaces.interleave on title ids: `main` with every `every`-th slot
    taken by the next of `extra`; nothing from `skip`, nothing twice."""
    from malrec.surfaces import interleave as shown
    return shown(main, extra, skip, every, limit)


HEADROOM = ((50, "h50"), (200, "h200"), (600, "h600"))


def headroom(scored: list, eligible: set[int], liked: set[int], prefix: str) -> dict:
    """Where the liked titles sit in a tab's scored pool (best first, before
    the rerank; the key's top 600, score_candidates): the share in its first
    50, at 51-200 and 201-600, eligible for the tab but further down (hdeep:
    past the shortlist the learned order sorts), and not eligible at all
    (hout: kept out by the pool's rules or shown by another tab). What a
    better order, a longer shortlist or another pool could still reach."""
    if len(liked) < 3:
        return {}
    pos = {c.mal_id: k for k, c in enumerate(scored)}
    out, lo = {}, 0
    for hi, name in HEADROOM:
        out[f"{prefix}{name}"] = sum(1 for x in liked if lo <= pos.get(x, -1) < hi) / len(liked)
        lo = hi
    out[f"{prefix}hdeep"] = sum(1 for x in liked if (x in eligible and x not in pos)
                                or pos.get(x, -1) >= lo) / len(liked)
    out[f"{prefix}hout"] = sum(1 for x in liked if x not in eligible) / len(liked)
    return out


def list_metrics(top: list[int], liked: set[int], disliked: set[int], prefix: str) -> dict:
    """recall@50 (plain and IPS) / hit@10 / bad@10 of another tab's list."""
    out = {}
    if len(liked) >= 3:
        out[f"{prefix}r50"] = len(set(top[:50]) & liked) / len(liked)
        out[f"{prefix}ips50"] = ips50(top, liked)
    if len(top) >= 10:
        out[f"{prefix}hit10"] = len(set(top[:10]) & liked) / 10
        out[f"{prefix}bad10"] = len(set(top[:10]) & disliked) / 10
    return out


def liked_order(top: list, pool: list, eligible: set[int], liked: set[int],
                judged: set[int], prefix: str = "") -> dict:
    """Safe Bets by "liked" (owner, 2026-12-05): of the tab's candidates the
    user went on to rate or drop (`judged`), are the liked ones first? The
    tab's order is its list (`top`, Candidates), then the rest of its scored
    pool, then every other candidate, tied last.

      lauc    the chance a liked title stands before a judged one not liked
              (ties a half): the order as a whole
      lndcg   nDCG of the judged titles alone, in that order (a condensed
              list: the unjudged left out), a liked one gain 1: the top
      sbrho20 rank correlation of the list's first 20 with the score their
              cards show: 1 when it reads top-down by the number
              (described)

    Only users with a liked and a not-liked title among their judged ones
    count for the first two; the list's other metrics (hit10, r50) say how
    many of its titles get watched at all, these how they land once they do."""
    out: dict = {}
    if len(top) >= 20:
        shown = np.array([c.shown if c.shown is not None else c.predicted for c in top[:20]])
        if shown.std() > 1e-9:
            out[f"{prefix}sbrho20"] = float(spearman(-np.arange(20.0), shown))
    pos: dict[int, int] = {}
    for c in list(top) + list(pool):
        pos.setdefault(c.mal_id, len(pos))
    last = len(pos)
    J = [x for x in judged if x in eligible or x in pos]
    good = [x for x in J if x in liked]
    if not good or len(good) == len(J):
        return out
    p = np.array([pos.get(x, last) for x in J], dtype=float)
    g = np.array([x in liked for x in J])
    pl, pn = p[g], p[~g]
    out[f"{prefix}lauc"] = float(((pl[:, None] < pn[None, :]).sum()
                                  + 0.5 * (pl[:, None] == pn[None, :]).sum())
                                 / (len(pl) * len(pn)))
    # the condensed list: tied titles share their places' mean discount
    disc = 1.0 / np.log2(np.arange(len(J)) + 2.0)
    o = np.argsort(p, kind="stable")
    ps, gs = p[o], g[o].astype(float)
    dcg, k = 0.0, 0
    while k < len(ps):
        e = k
        while e < len(ps) and ps[e] == ps[k]:
            e += 1
        dcg += gs[k:e].sum() * disc[k:e].mean()
        k = e
    out[f"{prefix}lndcg"] = float(dcg / disc[:len(good)].sum())
    return out


# Up Next and Side Stories (surfaces._continuations), offline: the order as
# served and the others measured beside it, each the prefix of its metrics
def continuation_relations() -> list[tuple[int, int, str]]:
    """Every sequel, side story and prequel link, as NEXT_UP_SQL and
    prerequisites() read them."""
    from malrec.db import query
    return [(r["src"], r["dst"], r["relation_type"]) for r in query(
        "SELECT src, dst, relation_type FROM relation"
        " WHERE relation_type IN ('sequel', 'side_story', 'prequel')")]


def sequel_deltas_of(past, users, pairs: dict[int, set[int]], main: set[int]) -> dict:
    """surfaces.sequel_deltas on `users`' ratings in `past`: per (main-format
    prequel, its main-format sequel) the sum and count of sequel minus
    prequel scores, and the mean over all of them."""
    us, ms, ss = past.columns(users)
    cut = np.flatnonzero(np.diff(us)) + 1
    tot: dict[tuple[int, int], tuple[float, int]] = {}
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(us)]):
        sc = {int(m): float(x) for m, x in zip(ms[a:b], ss[a:b]) if x > 0}
        for p, sp in sc.items():
            if p not in main:
                continue
            for q in pairs.get(p, ()):
                if q in sc:
                    t, n = tot.get((p, q), (0.0, 0))
                    tot[(p, q)] = (t + sc[q] - sp, n + 1)
    n = sum(v[1] for v in tot.values()) or 1
    return {"pairs": tot, "global": sum(v[0] for v in tot.values()) / n}


def continuation_candidates(scorer, offer: dict, familiar, store, deltas: dict | None
                            ) -> list[dict]:
    """The offer (pool.continuations) scored as surfaces._continuations
    does - the model's prediction, for Up Next (`deltas`) half of it "your
    score for the prequel plus how raters move to the sequel" - each as
    next_order.candidate describes it."""
    if not offer:
        return []
    real = rank.familiar_genres
    rank.familiar_genres = lambda _uid: familiar
    try:
        cs = rank.score_candidates(None, scorer, [row_of(store, m) for m in offer],
                                   shortlist=len(offer), enrich=False)
    finally:
        rank.familiar_genres = real
    return [next_order.candidate(c.mal_id, offer, c.predicted, store.rows[c.mal_id], deltas)
            for c in cs]


def one_per_franchise(xs: list[dict]) -> list[int]:
    """The first of each franchise, at most LIMIT (surfaces._continuations)."""
    seen, out = set(), []
    for c in xs:
        if c["franchise"] not in seen:
            seen.add(c["franchise"])
            out.append(c["mal_id"])
    return out[:LIMIT]


# Up Next's learned orders (recsys/next_order.py), by metric prefix: set by
# run() when they could be trained - unl_ every feature, unk_ without MAL's
# score (the snapshot's, months after the cutoff for a fresh title)
NEXT_ORDER: dict[str, next_order.NextOrder] = {}
NEXT_VERSION = 2      # the training below; a change of it retrains
NEXT_DROPS = {"unl": (), "unk": ("mal_mean",)}


def next_order_ranker(past, store, pop, stacker, B, pairs, chain, deltas, cutoff
                      ) -> dict[str, next_order.NextOrder]:
    """Up Next's learned orders (NEXT_DROPS), trained as `malrec ranker
    train` does (next_order.queries) on the stacker users `B` at two moments
    before the cutoff: what they were offered then (pool.continuations),
    what of it they began in the half year after, and liked. Cached per code
    and cutoff."""
    h = hashlib.sha256((SRC / "recsys/next_order.py").read_bytes()
                       + (SRC / "recsys/pool.py").read_bytes()
                       + f"{NEXT_VERSION}:{cutoff.date()}:{len(B)}".encode()).hexdigest()[:8]
    path = DATA / f"next-{code_hash()}-{h}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())

    def scorer_of(hist, w0):
        sc, im, li = examples(hist, w0)
        return make_scorer(pop, stacker, store, sc, im, li, (1.0, 0.0)) if len(sc) >= 5 else None
    Xs, ys, us = next_order.queries(
        {u: past[u] for u in B}, cutoff,
        lambda hist, listed, day: discovery_pool.continuations(hist, listed, day, store.rows,
                                                               pairs, chain),
        scorer_of,
        lambda scorer, offer, fam: continuation_candidates(scorer, offer, fam, store, deltas),
        lambda hist: {g for e in hist for g in ((store.rows.get(e["mal_id"]) or {})
                                                .get("mal_genres") or [])})
    if len(ys) < 50:
        print(f"  Up Next's learned order: {len(ys)} queries, too few to train", flush=True)
        return {}
    out = {k: next_order.fit(Xs, ys, us, drop=drop) for k, drop in NEXT_DROPS.items()}
    for k, r in out.items():
        print(f"  Up Next's learned order ({k}): {r.meta}", flush=True)
    path.write_bytes(pickle.dumps(out))
    TRAINED.append("next_up")
    return out


def continuation_orders(cands: list[dict], prefix: str, day: int = 0) -> dict[str, list[int]]:
    """One user's continuations in each order measured, one per franchise,
    at most LIMIT: as served (`prefix`: config.next_up_order or
    side_stories_order, surfaces.continuation_order), by the prediction (s),
    the model alone (m, Up Next only), the most recently finished prequel
    first (r), the most popular (p), the newest (n), served and recent
    averaged by rank (x), the prediction and the newest averaged by rank (b),
    and the prediction plus a point for a title that began airing on the
    cutoff, fading over a year (w; `day`: the cutoff's ordinal)."""
    from malrec.surfaces import continuation_order
    collapse = one_per_franchise
    final = [c["final"] for c in cands]
    start = [dt.date.fromordinal(c["start"]) if c["start"] else None for c in cands]
    today = dt.date.fromordinal(day) if day else SNAP_DAY

    def rule(name):
        return [cands[k] for k in continuation_order(final, start, name, today)]
    shipped = CFG.next_up_order if prefix == "un" else CFG.side_stories_order
    # "learned" is measured beside (evaluate, NEXT_ORDER); its fallback here
    shipped = "fresh" if shipped == "learned" else shipped
    served = rule("served")
    recent = sorted(cands, key=lambda c: (-c["at"], -c["final"]))
    rs = {c["mal_id"]: k for k, c in enumerate(served)}
    rr = {c["mal_id"]: k for k, c in enumerate(recent)}
    orders = {prefix: rule(shipped), prefix + "s": served, prefix + "r": recent,
              prefix + "p": sorted(cands, key=lambda c: (-c["members"], -c["final"])),
              prefix + "n": rule("newest"),
              prefix + "x": sorted(cands, key=lambda c: (rs[c["mal_id"]] + rr[c["mal_id"]],
                                                         -c["final"])),
              prefix + "b": rule("blend"), prefix + "w": rule("fresh")}
    if prefix == "un":
        orders["unm"] = sorted(cands, key=lambda c: -c["model"])
    return {k: collapse(v) for k, v in orders.items()}


def next_metrics(order: list[int], began: set[int], liked: set[int], prefix: str) -> dict:
    """Of the continuations the user began after the cutoff (any status but
    planned), the share in the first 5 and 10 and the first one's reciprocal
    rank; of the ones they liked, the share in the first 5."""
    out = {}
    cand = set(order)
    if b := began & cand:
        out[f"{prefix}_r5"] = len(set(order[:5]) & b) / len(b)
        out[f"{prefix}_r10"] = len(set(order[:10]) & b) / len(b)
        out[f"{prefix}_mrr"] = 1.0 / (1 + min(order.index(m) for m in b))
    if lk := liked & cand:
        out[f"{prefix}_lr5"] = len(set(order[:5]) & lk) / len(lk)
    return out


def user_metrics(scorer, top, items, truth, liked, disliked):
    pred = scorer.calibrate(scorer.predict_ids(items))
    ok = ~np.isnan(pred)
    out = {}
    if ok.sum() >= 5 and truth[ok].std() > 0:
        out["rho"] = float(spearman(pred[ok], truth[ok]))
        out["rmse"] = float(np.sqrt(np.mean((pred[ok] - truth[ok]) ** 2)))
    if len(liked) >= 3:
        out["r50"] = len(set(top[:50]) & liked) / len(liked)
        out["ips50"] = ips50(top, liked)
    if len(top) >= 10:
        out["hit10"] = len(set(top[:10]) & liked) / 10
        out["bad10"] = len(set(top[:10]) & disliked) / 10
    return out


def eligible(store, derived, min_scorers: int | None = None):
    """What eligible_candidates allows for a tab with `min_scorers` (default
    Safe Bets')."""
    min_scorers = SPECS["safe_bets"].min_scorers if min_scorers is None else min_scorers
    return [m for m, r in store.rows.items()
            if (r.get("mal_num_scoring_users") or 0) >= min_scorers
            and r.get("format_class") == "main" and r.get("nsfw") in (None, "white")
            and r.get("status") != "not_yet_aired" and m not in derived]


def activity_of(entries, users) -> ltr.Activity:
    """ltr.Activity of these users' entries (not merely planned), as
    ltr.sample_activity reads the live sample."""
    idx = np.concatenate([np.arange(*entries._span[u]) for u in users if u in entries._span])
    keep = idx[entries.status[idx] != STATUS.index("plan_to_watch")]
    return ltr.Activity(entries.mal_id[keep], entries.at[keep])


def later(store, m: int, day: dt.date) -> bool:
    """Whether a title is known to have begun airing after `day`."""
    r = store.rows.get(m) or {}
    if r.get("start_date") is None and r.get("season_year") is None:
        return False
    return not ltr.aired_by(r.get("start_date"), r.get("season_year"), day)


def row_of(store, m):
    r = store.rows[m]
    return {"mal_id": m, "title": r.get("title"), "franchise_id": r.get("franchise_id") or m,
            "mal_mean": r.get("mal_mean"), "mal_popularity": r.get("mal_popularity"),
            "known_franchise": False, "format_class": r.get("format_class")}


# -------------------------------------------------------------------- run --

SETUP = ("entries", "static", "store", "derived", "past", "users", "A", "B", "C", "pop",
         "stacker", "how", "pool_all", "gems_all", "rel", "sequels", "retells", "reach", "main",
         "un_pairs", "ss_pairs", "follows", "cont_chain", "deltas")


def setup(t0: float | None = None) -> SimpleNamespace:
    """Everything a run needs before its first user (SETUP): the snapshot cut
    at ASOF, the population model, the pools and relations, the learned
    orders (RANKERS) - for run() and for the experiments that read the same
    users the same way (exp_dump.py)."""
    t0 = time.time() if t0 is None else t0
    entries, static = load_snapshot()
    store, derived = static["store"], static["derived"]
    global GROUPS, SNAP_DAY, ASOF
    GROUPS = groupings(store)
    SNAP_DAY = dt.datetime.fromisoformat(static["created"]).date()
    popularity_columns(store, SNAP_DAY)
    ASOF = (dt.datetime.fromisoformat(static["created"]) - dt.timedelta(days=ASOF_DAYS)
            if ASOF_DAYS else None)
    past = entries                      # what the models learn from
    if ASOF is not None:
        past = entries.before(ASOF.timestamp())
        as_of_popularity(store, entries, ASOF)
    # rank.order_terms reads the learned order's item columns through
    # service.item_store(): pinned to this store (never reloaded). Before
    # 2026-12-05 it loaded the live catalogue there, so the learned orders,
    # trained on this store, were read with the scorers, popularity and MAL
    # mean of the day of the run - months past the cutoff
    from malrec.recsys import service
    service._cache.update(store=store, store_at=float("inf"))
    rng = np.random.default_rng(SEED)
    users = entries.users_with_scored(15)
    rng.shuffle(users)
    nA, nB = int(len(users) * 0.72), int(len(users) * 0.13)
    A, B, C = users[:nA], users[nA:nA + nB], users[nA + nB:]
    (pop, stacker), how = population(past, store, A, B)
    pool_all = eligible(store, derived)
    gems_all = eligible(store, derived, SPECS["hidden_gems"].min_scorers)
    # like the series and franchises, from the live relation table
    rel = frozen("relations", lambda: discovery_pool.relations(
        {m for m, r in store.rows.items() if r.get("format_class") == "main"},
        set(pool_all) | set(gems_all)))
    # what surfaces.known_story_ids keeps out of the three tabs: every sequel
    # (a title with a main-format prequel chain) and the film retellings of a
    # title the user has started
    sequels = set(rel.chain)
    retells: dict[int, set[int]] = {}
    for src, dst in frozen("retellings", retellings):
        retells.setdefault(dst, set()).add(src)
    # the tabs show no sequel, so their learned orders do not learn from one
    # (ltr.train_for_active)
    pool_all = [m for m in pool_all if m not in sequels]
    gems_all = [m for m in gems_all if m not in sequels]
    reach = set(pool_all) | set(gems_all)
    # Up Next's and Side Stories' offers (NEXT_UP_SQL): main-format sequels;
    # side-format sequels and side stories of any format; their prerequisites
    main = {m for m, r in store.rows.items() if r.get("format_class") == "main"}
    pre: dict[int, set[int]] = {}
    un_pairs: dict[int, set[int]] = {}
    ss_pairs: dict[int, set[int]] = {}
    for src, dst, kind in frozen("continuations", continuation_relations):
        if kind == "prequel":
            pre.setdefault(src, set()).add(dst)
            continue
        if kind == "sequel" and dst in main:
            un_pairs.setdefault(src, set()).add(dst)
        if kind == "side_story" or (store.rows.get(dst) or {}).get("format_class") == "side":
            ss_pairs.setdefault(src, set()).add(dst)
    follows = {"un": {m for v in un_pairs.values() for m in v},
               "ss": {m for v in ss_pairs.values() for m in v}}
    cont_chain = discovery_pool.prequel_chains(pre, main, follows["un"] | follows["ss"])
    deltas = sequel_deltas_of(past, A, un_pairs, main)
    NEXT_ORDER.clear()
    if ASOF is not None:
        NEXT_ORDER.update(next_order_ranker(past, store, pop, stacker, B, un_pairs, cont_chain,
                                            deltas, ASOF))
    global PROP, ACTIVITY
    _, ma, _ = past.columns(A)
    PROP = (np.bincount(ma.astype(np.int64)) + 1.0) / (len(A) + 2.0)
    ACTIVITY = activity_of(past, A)
    RANKERS.clear()
    on = tab_pools(store, pool_all, gems_all)
    found, hows = order_rankers(past, store, pop, stacker, B, on)
    RANKERS.update(found)
    for tab in on:
        how += f", {tab} order {hows[tab]} (weight {getattr(CFG, ltr.SURFACES[tab]):g})"
    print(f"snapshot {static['created'][:10]}: {len(users)} users ({len(A)} fit / {len(B)} stack /"
          f" {len(C)} eval), pool {len(pool_all)}, population model {how} [{time.time() - t0:.0f}s]",
          flush=True)
    found = locals()
    return SimpleNamespace(**{k: found[k] for k in SETUP})


# ------------------------------------------------------------------ arms --
# Several serving settings in one run (--arm NAME:key=value,...): each user's
# models are fitted once and every arm builds the tabs from them, so an arm
# costs its tab builds, not the fits (2026-12-05: seven runs of an hour each
# fitted the same models seven times). Three kinds of settings:
#   ARM_SETTINGS  read while the tabs are built
#   ARM_KEY       in the order key, so the learned orders were trained on it
#   ARM_FIT       in the user's own model: the arm fits it again (Up Next and
#                 Side Stories stay the base arm's)
# and, with --retrain, ARM_TRAIN, how the learned orders are trained. Without
# --retrain an ARM_KEY or ARM_FIT arm is read with the base arm's learned
# orders: enough to sort out what does nothing, not to adopt a value. The first arm, "base", is the
# run as configured - the numbers a run without arms gives, to the bit.
ARM_SETTINGS = ("safe_bets_liked", "safe_bets_liked_pool", "order_ranker_weight",
                "order_ranker_short", "discover_ranker_weight", "gems_ranker_weight",
                "discover_novelty_weight", "gems_novelty_weight", "safe_bets_memory_mix",
                "safe_bets_memory_cap", "genre_calibration", "age_calibration",
                "calibration_block", "age_fresh_weight", "discover_gems_every")
ARM_KEY = ("ranking_share_n0", "disagreement_penalty", "unfamiliar_genre_penalty",
           "long_series_penalty", "acclaim_penalty", "acclaim_evidence_e0",
           "safe_bets_popularity", "safe_bets_key_risk", "relevance_weight",
           "relevance_weight_personal")
ARM_FIT = ("recency_half_life_years", "recency_floor", "implicit_weight", "chosen_blend_min",
           "blend_size_n0", "blend_lam_max", "blend_lam_min")
ARM_TRAIN = ("ranker_age_balance", "ranker_dislike_gain", "ranker_signal_features",
             "ranker_aired_only", "ranker_time_features", "ranker_train_window_days",
             "ranker_train_windows", "ranker_skip_backlog", "ranker_unscored_drops")
RETRAIN = False                                         # --retrain
ARM_RANKERS: dict[str, dict[str, ltr.OrderRanker]] = {}  # arm -> its own learned orders
ARMS: list[tuple[str, dict]] = [("base", {})]


def parse_arm(spec: str) -> tuple[str, dict]:
    name, _, body = spec.partition(":")
    if not name or not body or name == "base":
        raise SystemExit(f"--arm {spec!r}: NAME:key=value[,key=value], NAME not 'base'")
    over = {}
    for kv in body.split(","):
        k, _, v = kv.partition("=")
        k = k.strip().lower()
        known = ARM_SETTINGS + ARM_KEY + ARM_FIT + ARM_TRAIN
        if k not in known:
            raise SystemExit(f"--arm {name}: {k!r} is none of {', '.join(known)}")
        if k in ARM_TRAIN and not RETRAIN:
            raise SystemExit(f"--arm {name}: {k} is how the learned orders are trained:"
                             " --retrain")
        kind = type(getattr(CFG, k))
        over[k] = v.strip().lower() in ("1", "true") if kind is bool else kind(v.strip())
    return name, over


def check_arms() -> None:
    """Every arm's learned orders are loaded: setup() loads a tab's only
    when its weight is above 0 as configured; and Safe Bets' long-memory
    model is fitted only when its mix is."""
    for name, over in ARMS:
        if over.get("safe_bets_memory_mix", 0) > 0 and CFG.safe_bets_memory_mix <= 0:
            raise SystemExit(f"arm {name}: safe_bets_memory_mix > 0 needs the long-memory"
                             " model, which a run with it 0 does not fit")
        for tab, setting in ltr.SURFACES.items():
            if over.get(setting, 0) > 0 and tab not in ARM_RANKERS.get(name, RANKERS):
                raise SystemExit(f"arm {name}: {setting} > 0 needs {tab}'s learned order,"
                                 f" which a run with {setting} = 0 does not load")


@contextlib.contextmanager
def arm_settings(over: dict, name: str = ""):
    """The arm's settings (and its own learned orders, ARM_RANKERS) while it
    builds the tabs, the configured ones after. A learned order whose weight
    the arm sets to 0 is left out, as setup() leaves it out, not merely
    weighted 0."""
    old = {k: getattr(CFG, k) for k in over}
    loaded = dict(RANKERS)
    RANKERS.clear()
    RANKERS.update({tab: r for tab, r in ARM_RANKERS.get(name, loaded).items()
                    if over.get(ltr.SURFACES[tab]) != 0})
    try:
        for k, v in over.items():
            setattr(CFG, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(CFG, k, v)
        RANKERS.clear()
        RANKERS.update(loaded)


def train_arms(s: SimpleNamespace, t0: float) -> None:
    """--retrain: the learned orders of every arm whose settings the base
    arm's were not trained under (ARM_RANKERS; cached like those). The trees
    move with the smallest change in their data, so take one arm that changes
    next to nothing (long_series_penalty=0.3001): what it differs by is what
    training alone is worth."""
    ARM_RANKERS.clear()
    plain = ltr.fingerprint()
    for name, over in ARMS:
        with arm_settings(over):
            if ltr.fingerprint() == plain:
                continue
            ARM_RANKERS[name], how = order_rankers(s.past, s.store, s.pop, s.stacker, s.B,
                                                   tab_pools(s.store, s.pool_all, s.gems_all))
        print(f"  arm {name}: {how} [{time.time() - t0:.0f}s]", flush=True)
        restart_if_trained()


def restart_if_trained() -> None:
    """The same run from a fresh process once this one has trained: what it
    trained is cached now. LightGBM trained with an OpenMP team, and a worker
    forked from this process hangs in its first OpenMP region (2026-12-05: in
    Booster.model_from_string, the run idle until stopped); and what one
    training leaves behind adds up (2026-12-22: the third in a row ran into
    2.6 GB). At most once per arm and once for the base's."""
    n = int(os.environ.get("BENCH_RESTARTED") or 0)
    if TRAINED and n <= len(ARMS):
        print(f"  trained {', '.join(TRAINED)}: the run starts afresh", flush=True)
        os.environ["BENCH_RESTARTED"] = str(n + 1)
        os.execv(sys.executable, [sys.executable, "-u", "-m", "experiments.bench", *sys.argv[1:]])


def _evaluate(evaluate, args):
    """run()'s evaluate(*args) on a worker (recsys/parallel.py)."""
    return evaluate(*args)


def run(max_eval: int) -> dict[str, dict]:
    """{arm: its results} (ARMS; only "base" without --arm)."""
    t0 = time.time()
    s = setup(t0)
    restart_if_trained()
    if RETRAIN:
        train_arms(s, t0)
    check_arms()
    (entries, static, store, _derived, _past, _users, _A, _B, C, pop, stacker, _how, pool_all,
     gems_all, rel, sequels, retells, reach, _main, un_pairs, ss_pairs, follows, cont_chain,
     deltas) = (getattr(s, k) for k in SETUP)
    if UNREAD:
        read = {int(u) for g, v in json.loads(BASELINE.read_text())["groups"].items()
                if g != "reference" for u in v["users"]}
        held, C = len(C), [u for u in C if int(u) not in read]
        print(f"held-out users: {held}, read by the baseline {len(read)}, unread {len(C)}",
              flush=True)
    if PART:
        k, n = PART
        held, C = len(C), [u for u in C if int(unit_hash("part", int(u)) * n) == k - 1]
        print(f"part {k} of {n}: {len(C)} of {held} held-out users", flush=True)
    out = {"snapshot": static["created"], "pop": code_hash(), "groups": {},
           "objective": OBJECTIVE,
           "aired_only": AIRED_ONLY, "asof": ASOF.date().isoformat() if ASOF else None,
           "backlog_day": BACKLOG_EVAL if ASOF else None,
           "order_ranker_weight": CFG.order_ranker_weight,
           # how the learned orders were trained (ltr.FINGERPRINT_SETTINGS)
           "rankers": {"fingerprint": ltr.fingerprint(),
                       "signal_tabs": sorted(ltr.signal_tabs())},
           "settings": {k: getattr(CFG, k) for k in (
               "safe_bets_memory_mix", "safe_bets_key_risk", "order_ranker_short",
               "discover_ranker_weight", "gems_ranker_weight", "age_calibration",
               "calibration_block", "gems_popularity",
               "discover_gems_every", "discover_novelty_weight",
               "next_up_order", "side_stories_order",
               "safe_bets_liked", "safe_bets_liked_pool")},
           "groupings": GROUPS}
    outs = {}
    for name, over in ARMS:
        o = json.loads(json.dumps(out, default=str))
        o["groups"] = {}
        o["settings"] |= {k: v for k, v in over.items() if k in o["settings"]}
        if "order_ranker_weight" in over:
            o["order_ranker_weight"] = over["order_ranker_weight"]
        o["arm"] = {"name": name, "settings": over}
        outs[name] = o

    def genres(ids):
        return {g for m in ids for g in ((store.rows.get(m) or {}).get("mal_genres") or [])}

    def evaluate(hist, cutoff, listed, items, truth, liked, disliked, cal, full_hist,
                 began=frozenset(), planned=frozenset()):
        """Safe Bets, Discover and Hidden Gems for one user, and Up Next and
        Side Stories (`began`: what they started after the cutoff; `planned`:
        what they put on Plan to Watch after it): {arm: (its metrics, its Safe
        Bets top 20)} from one fit of the user's models (ARMS); None for a
        user with too few ratings."""
        def fitted():
            sc, im, li = examples(hist, cutoff)
            if len(sc) < 5:
                return None
            scorer, long_model = make_scorer(pop, stacker, store, sc, im, li, cal), None
            if CFG.safe_bets_memory_mix > 0:       # as surfaces.long_memory_model
                sc2, im2, li2 = ltr.history_examples(hist, cutoff, float("inf"))
                long_model = make_scorer(pop, stacker, store, sc2, im2, li2, cal)
            return scorer, long_model, li

        if (own := fitted()) is None:
            return None
        scorer = own[0]
        fam = genres(e["mal_id"] for e in hist)
        # what production keeps out for the whole list before the cutoff
        started = {e["mal_id"] for e in full_hist if e["status"] != "plan_to_watch"}
        skip = (listed | rel.exclusions(full_hist) | sequels
                | {x for m in started for x in retells.get(m, ())})
        if AIRED_ONLY:
            # what the tabs could show at the cutoff: titles begun by then; a
            # later one is no candidate and no like to find
            late = {m for m in reach | liked | disliked | planned
                    if later(store, m, cutoff.date())}
            skip = skip | late
            liked, disliked, planned = liked - late, disliked - late, planned - late
        # Up Next and Side Stories, from the whole list before the cutoff: no
        # arm setting reaches them, so once for every arm
        m: dict = {}
        for prefix, pairs, anchored in (("un", un_pairs, True), ("ss", ss_pairs, False)):
            offer = discovery_pool.continuations(full_hist, listed, cutoff.date(), store.rows,
                                                 pairs, cont_chain)
            cands = continuation_candidates(scorer, offer, fam, store,
                                            deltas if anchored else None)
            if not cands:
                continue
            for name, order in continuation_orders(cands, prefix, cutoff.toordinal()).items():
                m |= next_metrics(order, began, liked, name)
            if prefix == "un" and NEXT_ORDER:
                mine = [e["score"] for e in full_hist if e["score"] > 0]
                X = next_order.features(cands, float(np.mean(mine)) if mine else 7.0,
                                        len(full_hist), cutoff.toordinal())
                for name, ranker in NEXT_ORDER.items():
                    s = ranker.score(X)
                    order = [cands[k] for k in np.argsort(-s, kind="stable")]
                    m |= next_metrics(one_per_franchise(order), began, liked, name)
                if CFG.next_up_order == "learned":
                    # Up Next as shipped: the learned order without SERVED_DROP's features
                    served = next(k for k, d in NEXT_DROPS.items()
                                  if set(d) == set(next_order.SERVED_DROP))
                    m |= {f"un_{k[len(served) + 1:]}": v for k, v in m.items()
                          if k.startswith(served + "_")}
            if b := began & follows[prefix]:
                m[f"{prefix}_cover"] = len(b & set(offer)) / len(b)
        nexts = m

        def build(scorer, long_model, li) -> tuple[dict, list[int]]:
            """Safe Bets, Discover and Hidden Gems, as the arm's settings build them."""
            rows = [row_of(store, m) for m in pool_all if m not in skip]
            # as a run with the arm's mix: no long-memory model at 0
            sb_pool, sb = ranked(scorer, rows, li, fam, store, history=hist,
                                 long_model=long_model if CFG.safe_bets_memory_mix > 0 else None,
                                 cutoff=cutoff)
            top = [c.mal_id for c in sb]
            disc_pool, disc = ranked(scorer, rows, li, fam, store, "discover", taken=set(top),
                                     history=hist, cutoff=cutoff)
            gems_rows = [row_of(store, m) for m in gems_all if m not in skip]
            gems_pool, gems = ranked(scorer, gems_rows, li, fam, store, "hidden_gems",
                                     history=hist, cutoff=cutoff)
            gem_ids = [c.mal_id for c in gems]
            # Discover as shown: with config.discover_gems_every every Nth slot
            # from Hidden Gems' list (surfaces.interleave), which is then no tab
            plain = [c.mal_id for c in disc]
            every = CFG.discover_gems_every
            shown = interleave(plain, gem_ids, set(top), every) if every > 0 else plain
            # measured against the whole history before the cutoff, not the
            # budget's sample: the habit, not what the model happened to see
            ages = rank.age_mix(full_hist, year_of(store), cutoff.year)
            m = user_metrics(scorer, top, items, truth, liked, disliked)
            sb_ok = {r["mal_id"] for r in rows}
            gems_ok = {r["mal_id"] for r in gems_rows if gem(store.rows[r["mal_id"]])}
            for prefix, scored, ok in (("", sb_pool, sb_ok), ("disc_", disc_pool, sb_ok - set(top)),
                                       ("gems_", gems_pool, gems_ok)):
                m |= headroom(scored, ok, liked, prefix)
            m |= age_metrics(top, ages) | repeats(top, store)
            # Safe Bets by "liked": how its order lands among what was rated or dropped
            m |= liked_order(sb, sb_pool, sb_ok, liked, (set(items) | disliked) & sb_ok)
            m |= list_metrics(shown, liked, disliked, "disc_")
            m |= age_metrics(shown, ages, "disc_")
            m |= repeats(shown, store, "disc_")
            m |= list_metrics([c.mal_id for c in gems], liked, disliked, "gems_")
            m |= age_metrics([c.mal_id for c in gems], ages, "gems_")
            m |= repeats([c.mal_id for c in gems], store, "gems_")
            # the lesser-known liked titles each list finds in its first 20, by
            # MAL's raw rank and by the age-fair one - fixed definitions, whatever
            # the pool rule
            tails = {"r": {x for x in liked if (store.rows[x].get("mal_popularity") or 99999)
                           > popularity.GEMS_FROM},
                     "g": {x for x in liked if GEM_RANKS.get(x, 99999) > popularity.GEMS_FROM}}
            lists = {"": top, "disc_": shown, "gems_": gem_ids}
            # one Discover tab with every Nth slot a gem, in place of two tabs:
            # every arm measures each N, so it compares paired with plain Discover
            for n in DMIX_EVERY:
                lists[f"dmix{n}_"] = mixed = interleave(plain, gem_ids, set(top), n)
                m |= list_metrics(mixed, liked, disliked, f"dmix{n}_")
                m |= age_metrics(mixed, ages, f"dmix{n}_")
            for prefix, ids in lists.items():
                for k, t in tails.items():
                    if t:
                        m[f"{prefix}tl20{k}"] = len(set(ids[:20]) & t) / len(t)
            m["gems_sb20"] = len(set(gem_ids[:20]) & set(top[:20])) / 20
            for prefix in ("", "disc_", "gems_"):
                m |= age_recall(lists[prefix], liked, store, cutoff.year, prefix)
            # the three tabs' first 50 together: a title moving from one tab to
            # another leaves this unchanged, so it tells a shift between tabs
            # from a gain (2026-11-07: Safe Bets' learned order trained within
            # age groups took Discover's older hits and left it its new ones)
            union = list(dict.fromkeys(top[:50] + lists["disc_"][:50] + gem_ids[:50]))
            if liked:
                m["any_r50"] = len(set(union) & liked) / len(liked)
                # Safe Bets' and Discover's alone: the two tabs left once Hidden
                # Gems is part of Discover (config.discover_gems_every)
                m["any2_r50"] = len(set(top[:50] + lists["disc_"][:50]) & liked) / len(liked)
            m |= age_recall(union, liked, store, cutoff.year, "any_", n=len(union))
            # what the user went on to put on Plan to Watch (described): a title
            # they had not decided on at the cutoff and then wanted - the app's
            # "queued", its most frequent reaction - whatever became of it later
            if len(planned) >= 2:
                for prefix in ("", "disc_", "gems_"):
                    m[f"{prefix}q50"] = len(set(lists[prefix][:50]) & planned) / len(planned)
                m["any_q50"] = len(set(union) & planned) / len(planned)
            past = past_season(store, liked, cutoff.date())
            for prefix in ("", "disc_", "gems_"):
                m |= past_metrics(lists[prefix], past, prefix)
            if len(past) >= 3:
                m["any_r50p"] = len(set(union) & past) / len(past)
            # rated or dropped after the cutoff: the future titles and the drops
            watched = set(items) | disliked
            for prefix, ids in lists.items():
                w50 = set(ids[:50]) & watched
                if w50:
                    m[f"{prefix}like50"] = len(w50 & liked) / len(w50)
            return m, top

        out = {}
        for name, over in ARMS:
            with arm_settings(over, name):
                m, top = build(*(fitted() or own if over.keys() & set(ARM_FIT) else own))
            out[name] = (m | nexts, top[:20])
        return out

    groups = [(f"sampled {budget}", budget, max_eval) for budget in BUDGETS if max_eval > 0]
    if WHOLE_USERS > 0 and ASOF is not None:
        groups.append((WHOLE, 0, WHOLE_USERS))
    for group, budget, most in groups:
        per = {name: {} for name, _ in ARMS}
        tops = {name: [] for name, _ in ARMS}
        pops = {name: [] for name, _ in ARMS}
        done = 0
        urng = np.random.default_rng(SEED + budget)
        # every draw here, in C's order; the users are evaluated a chunk at a
        # time on config.train_workers processes (recsys/parallel.py) and taken
        # in that order until `most` have metrics - the users and numbers the
        # serial loop gets (a draw for a user after the last changes nothing).
        # The learned orders predict on one thread (OrderRanker.predict): an
        # OpenMP team in a process forked after the parent used OpenMP can
        # hang, as this loop did on 2026-11-15 before that
        todo = []
        for u in C:
            # a list can hold a title the snapshot's catalogue lacks
            es = [e for e in entries[u] if e["mal_id"] in store.rows]
            scored_all = [(e["mal_id"], float(e["score"]), e["at"]) for e in es if e["score"] > 0]
            logged = backlog.backlog(es, BACKLOG_EVAL) if ASOF is not None else set()
            if ASOF is not None:        # everyone's future: what they rated after it
                cutoff = ASOF
                test_s = [x for x in scored_all if x[2] >= cutoff and x[0] not in logged]
                if len(test_s) < 3:
                    continue
            else:
                _, test_s, cutoff = split_user(scored_all, urng)
            mean = float(np.mean([s for _, s, _ in scored_all]))
            test_ids = {m for m, _, _ in test_s}
            history = [e for e in es if e["mal_id"] not in test_ids and e["at"] < cutoff]
            if len(history) < (budget or WHOLE_MIN):
                continue
            seen = ([history[i] for i in urng.permutation(len(history))[:budget]] if budget
                    else history)
            # the list at the cutoff: what was added later is still a candidate
            listed = {e["mal_id"] for e in history}
            liked = {m for m, s, _ in test_s if s >= max(mean, 7.0)}
            disliked = {m for m, s, _ in test_s if s < mean - 1}
            disliked |= {e["mal_id"] for e in es if e["status"] == "dropped" and e["at"] >= cutoff
                         and e["mal_id"] not in logged}
            began = {e["mal_id"] for e in es if e["at"] >= cutoff
                     and e["status"] != "plan_to_watch" and e["mal_id"] not in logged}
            planned = {e["mal_id"] for e in es if e["at"] >= cutoff
                       and e["status"] == "plan_to_watch"}
            todo.append((u, (seen, cutoff, listed, [m for m, _, _ in test_s],
                             np.array([s for _, s, _ in test_s]), liked, disliked, (1.0, 0.0),
                             history, began, planned)))
        chunk = 8 * parallel.workers()
        for k in range(0, len(todo), chunk):
            if done >= most:
                break
            part = todo[k:k + chunk]
            for (u, _), res in zip(part, parallel.run(_evaluate, [a for _, a in part], evaluate)):
                if done >= most:
                    break
                if res is None:
                    continue
                done += 1
                for name, (m, top) in res.items():
                    per[name][str(u)] = m
                    tops[name].append(set(top))
                    pops[name].extend(store.rows[x].get("mal_popularity") or 99999 for x in top)
        for name, _ in ARMS:
            ts, ps = tops[name], pops[name]
            pairs = list(itertools.islice(itertools.combinations(range(len(ts)), 2), 3000))
            outs[name]["groups"][group] = {
                "users": per[name],
                "overlap": float(np.mean([len(ts[a] & ts[b]) / len(ts[a] | ts[b])
                                          for a, b in pairs])) if pairs else None,
                "pop": float(np.median(ps)) if ps else None}
        print(f"  {group}: {done} users [{time.time() - t0:.0f}s]", flush=True)

    # the reference profile, 8 temporal splits
    ref = static["ref"]
    le = ref["le"]
    rated = sorted([r for r in le if r["score"] > 0], key=lambda r: r["at"])
    mean = float(np.mean([r["score"] for r in rated]))
    per = {name: {} for name, _ in ARMS}
    pops = {name: [] for name, _ in ARMS}
    for h in REF_SPLITS:
        test = rated[-h:]
        cutoff = test[0]["at"]
        test_ids = {r["mal_id"] for r in test}
        hist = [r for r in le if r["mal_id"] not in test_ids and r["at"] < cutoff]
        res = evaluate(hist, cutoff, {r["mal_id"] for r in hist},
                          [r["mal_id"] for r in test],
                          np.array([float(r["score"]) for r in test]),
                          {r["mal_id"] for r in test if r["score"] >= max(mean, 7.0)},
                          {r["mal_id"] for r in test if r["score"] < mean - 1}, ref["cal"], hist,
                          {r["mal_id"] for r in le
                           if r["at"] >= cutoff and r["status"] != "plan_to_watch"},
                          {r["mal_id"] for r in le
                           if r["at"] >= cutoff and r["status"] == "plan_to_watch"})
        if res is None:
            continue
        for name, (m, top) in res.items():
            per[name][f"split {h}"] = m
            pops[name].extend(store.rows[x].get("mal_popularity") or 99999 for x in top)
    for name, o in outs.items():
        o["groups"]["reference"] = {"users": per[name], "overlap": None,
                                    "pop": float(np.median(pops[name]))}
        o["seconds"] = round(time.time() - t0)
        o["peak_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    return outs


# ---------------------------------------------------------------- compare --

def holm(pvalues: dict, alpha: float = ALPHA) -> set:
    """The keys whose null hypothesis Holm's step-down procedure rejects at
    family-wise error `alpha`."""
    out = set()
    for i, (k, pv) in enumerate(sorted(pvalues.items(), key=lambda kv: kv[1])):
        if pv > alpha / (len(pvalues) - i):
            break
        out.add(k)
    return out


def paired(gn: dict, go: dict, m: str) -> tuple[np.ndarray, float]:
    """The per-user changes of metric `m` between two runs' group, and the
    base run's mean on the same users."""
    common = [k for k, v in gn["users"].items() if m in v and m in go["users"].get(k, {})]
    d = np.array([gn["users"][k][m] - go["users"][k][m] for k in common])
    base = float(np.mean([go["users"][k][m] for k in common])) if common else float("nan")
    return d, base


def compare(new: dict, old: dict | None) -> bool:
    import math
    ok = True
    # the gate's family: every primary metric of every sampled group
    pvalues = {}
    for g, gn in new["groups"].items():
        go = (old or {}).get("groups", {}).get(g)
        if go is None or g == "reference":
            continue
        for m in PRIMARY:
            d, _ = paired(gn, go, m)
            if len(d) > 1 and d.std(ddof=1) > 0:
                z = abs(float(d.mean())) / float(d.std(ddof=1) / np.sqrt(len(d)))
                pvalues[(g, m)] = math.erfc(z / math.sqrt(2))
    decided = holm(pvalues)
    print()
    for g, gn in new["groups"].items():
        go = (old or {}).get("groups", {}).get(g)
        n = len(gn["users"])
        print(f"== {g} ({n} {'splits' if g == 'reference' else 'users'})")
        print(f"   {'metric':<8}{'now':>9}{'base':>9}{'change':>9}{'±2se':>8}  verdict")
        for m, higher in HIGHER.items():
            now = [v[m] for v in gn["users"].values() if m in v]
            if not now:
                continue
            line = f"   {m:<8}{np.mean(now):9.4f}"
            if go is None:
                print(line)
                continue
            d, base = paired(gn, go, m)
            se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("inf")
            mean_d = float(d.mean()) if len(d) else 0.0
            good = mean_d > 0 if higher else mean_d < 0
            if np.all(np.abs(d) < 1e-9):
                verdict = "same"
            elif g == "reference":
                win = int(((d > 1e-9) if higher else (d < -1e-9)).sum())
                lose = int(((d < -1e-9) if higher else (d > 1e-9)).sum())
                verdict = f"{win} better / {lose} worse splits"
                if m == "rho" and lose > win:
                    verdict += "  FAIL"
                    ok = False
            elif (g, m) in decided:
                verdict = "better" if good else "WORSE"
                ok = ok and good
            elif abs(mean_d) > 2 * se:
                verdict = "better?" if good else "worse?"
            else:
                verdict = "noise"
            if m not in PRIMARY and g != "reference":
                verdict += "  (described)"
            print(f"{line}{base:9.4f}{mean_d:+9.4f}{2 * se:8.4f}  {verdict}")
        if go is not None and g != "reference":
            for m, margin in GUARDS.items():
                d, base = paired(gn, go, m)
                if len(d) < 2 or not np.isfinite(base):
                    continue
                se = float(d.std(ddof=1) / np.sqrt(len(d)))
                bound = -margin * base
                lo, hi = float(d.mean()) - 2 * se, float(d.mean()) + 2 * se
                if hi < bound:
                    verdict, ok = "INFERIOR", False
                elif lo > bound:
                    verdict = "within"
                else:
                    verdict = "unclear"
                print(f"   guard {m:<9} change {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
                      f"  margin {bound:+.4f}  {verdict}")
        for k, label in (("overlap", "overlap"), ("pop", "pop#")):
            if gn.get(k) is not None:
                b = f"{go[k]:9.3f}" if go and go.get(k) is not None else ""
                print(f"   {label:<8}{gn[k]:9.3f}{b}")
    if pvalues:
        print(f"\ngate: {len(pvalues)} primary comparisons, Holm at {ALPHA}: "
              f"{len(decided)} decided")
    if old and old.get("objective") != new.get("objective"):
        print(f"\nnote: the gate of {new.get('objective') or 'before 2026-12-05'}, the baseline"
              f" was run under {old.get('objective') or 'the one before 2026-12-05'}"
              " (the per-user values compare all the same)")
    if old and old.get("aired_only", False) != new.get("aired_only", False):
        print("\nnote: one run took every title as a candidate, the other only those aired by"
              " the cutoff (AIRED_ONLY) - not comparable")
    if old and old.get("asof") != new.get("asof"):
        print(f"\nnote: cutoff {new.get('asof') or 'per user'}, baseline's"
              f" {old.get('asof') or 'per user'} - not comparable")
    if old and old.get("backlog_day") != new.get("backlog_day"):
        print(f"\nnote: the future left out bulk-logged entries at {new.get('backlog_day')},"
              f" the baseline's at {old.get('backlog_day')} - a different truth, not comparable")
    if old and old.get("pop") != new.get("pop"):
        print("\nnote: the population code changed since the baseline (model refitted)")
    if old and old.get("snapshot") != new.get("snapshot"):
        print("\nnote: a different data snapshot than the baseline - compare with care")
    if old and old.get("order_ranker_weight", 0.0) != new.get("order_ranker_weight", 0.0):
        print(f"\nnote: learned order weight {new.get('order_ranker_weight', 0.0):g}, baseline "
              f"{old.get('order_ranker_weight', 0.0):g}")
    if old and old.get("settings") != new.get("settings"):
        print(f"\nnote: ranking settings {new.get('settings')}, baseline {old.get('settings')}")
    print(f"\n{'PASS' if ok else 'FAIL'}  [{new['seconds']}s, peak {new.get('peak_mb', '?')} MB]")
    return ok


def main() -> int:
    global ASOF_DAYS, WHOLE_USERS, UNREAD, PART, RETRAIN, BUDGETS
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", action="store_true", help="freeze the data (once)")
    ap.add_argument("--save-baseline", action="store_true")
    ap.add_argument("--max-eval", type=int, default=300,
                    help="users per sampled group (0: whole lists only)")
    ap.add_argument("--budgets", default="", metavar="N,N",
                    help=f"the sampled groups' list sizes (default {BUDGETS})")
    ap.add_argument("--asof", type=int, metavar="DAYS", default=182,
                    help="one cutoff for everyone, DAYS before the snapshot (ASOF);"
                         " 0: each user's own split")
    ap.add_argument("--whole", type=int, metavar="N", default=0,
                    help="also N held-out users on their whole list before the cutoff (WHOLE)")
    ap.add_argument("--freeze", action="store_true",
                    help="read the live tables as the first frozen run did (data/live.pkl)")
    ap.add_argument("--arm", action="append", default=[], metavar="NAME:KEY=VALUE[,...]",
                    help="also this arm, from the same fits (ARMS): its results as"
                         " bench/<tag>NAME.json, compared with the base arm's")
    ap.add_argument("--unread", action="store_true",
                    help="held-out users the baseline did not read (UNREAD); with --arm")
    ap.add_argument("--part", default="", metavar="K/N",
                    help="only the K-th of N fixed parts of the held-out users: choose among"
                         " arms on 1/2, confirm the choice on 2/2")
    ap.add_argument("--retrain", action="store_true",
                    help="train an arm's own learned orders where its settings call for it"
                         " (train_arms), about ten minutes an arm")
    ap.add_argument("--tag", default="", help="the arm files' prefix (bench/<tag>NAME.json)")
    ap.add_argument("--compare", nargs=2, metavar=("NEW", "BASE"),
                    help="compare two saved runs (latest.json, baseline.json) without running")
    a = ap.parse_args()
    if a.snapshot:
        snapshot()
        return 0
    if a.compare:
        return 0 if compare(json.loads(Path(a.compare[0]).read_text()),
                            json.loads(Path(a.compare[1]).read_text())) else 1
    if not (DATA / "entries.npz").exists():
        print("no snapshot yet: python -m experiments.bench --snapshot")
        return 2
    if a.freeze:
        global LIVE
        LIVE = pickle.loads(FROZEN.read_bytes()) if FROZEN.exists() else {}
        print(f"live tables frozen: {sorted(LIVE) or 'from this run'}", flush=True)
    ASOF_DAYS, WHOLE_USERS, UNREAD, RETRAIN = a.asof, a.whole, a.unread, a.retrain
    if a.budgets:
        BUDGETS = tuple(int(x) for x in a.budgets.split(","))
    if a.part:
        k, _, n = a.part.partition("/")
        if not (k.isdigit() and n.isdigit() and 1 <= int(k) <= int(n)):
            raise SystemExit("--part K/N: 1 <= K <= N")
        PART = (int(k), int(n))
    ARMS.extend(parse_arm(x) for x in a.arm)
    if (UNREAD or PART) and (len(ARMS) < 2 or a.save_baseline):
        raise SystemExit("--unread and --part compare arms with each other: give them --arm")
    if len({name for name, _ in ARMS}) < len(ARMS):
        raise SystemExit("--arm: every arm its own name")
    outs = run(a.max_eval)
    new = outs["base"]
    LATEST.write_text(json.dumps(new, indent=1))
    if len(ARMS) > 1:
        for name, o in outs.items():
            (HERE / f"{a.tag}{name}.json").write_text(json.dumps(o, indent=1))
        for name, over in ARMS[1:]:
            print(f"\n######## arm {name} {over} against base")
            compare(outs[name], new)
        print(f"\narms written as bench/{a.tag}<name>.json")
        return 0
    old = json.loads(BASELINE.read_text()) if BASELINE.exists() else None
    ok = compare(new, old)
    if a.save_baseline:
        BASELINE.write_text(json.dumps(new, indent=1))
        print(f"saved as the baseline ({BASELINE.name})")
        return 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
