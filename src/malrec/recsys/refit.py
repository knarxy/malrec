"""The monthly refit (`malrec population refit`, scripts/monthly_refresh.sh).

A population model and the learned orders trained on it are one state: a tab
is the model's numbers in the order's sequence. So a new state is made whole
while the old one serves - the model fitted, its orders trained -, examined
whole, and put live in one step:

  exam_users     the lists found since the active model was fitted; neither
                 state has seen them, and the candidate is made without them
  rating_exam    how well each model orders the newest ratings of those lists
  list_exam      how much of what those people went on to like each state's
                 Safe Bets and Discover had shown them
  gate_decision  whether the candidate may replace the active state

What was examined is what goes live. Until 2027-01 a model passed the exam,
another one fitted on every list went live in its place, and its orders were
trained after that, unexamined, while the tabs did without them.
"""
from __future__ import annotations

import datetime as dt
import logging

import numpy as np

from ..config import settings
from ..db import execute, one, query, require_one
from . import ltr, parallel
from .backlog import backlog
from .hybrid import Example, GlobalModel, fit_user, recency_weight, split_user, unit_hash
from .service import (
    GATE_SPLITS,
    _half_life,
    activate_global,
    active_global,
    blend_mode,
    blend_opts,
    fit_global,
    item_store,
    load_global,
    prospective_compare,
    temporal_holdout,
)

log = logging.getLogger(__name__)

EXAM_MIN_SCORED = 15          # exam users need a list long enough to split
EXAM_MIN_USERS = 100          # below this the exam is skipped (gate user rule only)
# a larger batch is sampled down to this (stable hash); the rest of it trains
# the candidate. 3,000 gives a standard error near 0.0003 on the mean change
# (5,383 gave 0.0004 on 2026-10-10), and each exam user costs two fits.
EXAM_MAX_USERS = 3000
EXAM_BATCH_DAYS = 31          # people found this close to the newest one form its batch: a month's
EXAM_TOLERANCE = 0.002        # mean rank correlation a candidate may lose on the exam
GATE_USER_VETO = 0.01         # ... and on the gate user's 8 splits, when the exam is not clear
GATE_USER_FLOOR = 0.05        # a loss no exam result outweighs (a broken fit, not taste)
GATE_TOLERANCE = 0.002        # without an exam: the old single-user rule
GATE_MAX_SPLIT_DROP = 0.02
LIST_EXAM_DAYS = 182          # the lists are cut this long ago; what came after is the truth
LIST_EXAM_TOP = 50            # a tab's first titles that count as shown
LIST_EXAM_TOLERANCE = 0.01    # share of the later liked titles the candidate's lists may lose


# ----------------------------------------------------------------- exams --

def exam_users(since: dt.datetime) -> set[int]:
    """The newest batch of sampled lists (a month's nights), if its users were
    first found after `since` (the active model's fit). The active model has
    never seen them and the candidate is fitted without them, so it is a fair
    exam for both - while every earlier batch the active model has not seen
    trains the candidate: each month's people are learned from a month later.
    By discovered_at, not fetched_at: a list read again (fullfetch.cf_sample)
    is new, but the active model has learned from its older state."""
    rows = query("""WITH unseen AS (SELECT id, n_scored, discovered_at FROM cf_user
                                     WHERE state='done' AND discovered_at > %s)
                    SELECT id FROM unseen
                     WHERE n_scored >= %s
                       AND discovered_at >= (SELECT max(discovered_at) FROM unseen)
                                            - make_interval(days => %s)""",
                 (since, EXAM_MIN_SCORED, EXAM_BATCH_DAYS))
    ids = sorted(r["id"] for r in rows)
    if len(ids) > EXAM_MAX_USERS:
        ids = sorted(ids, key=lambda u: unit_hash("exam", u))[:EXAM_MAX_USERS]
    return set(ids)


def compare(before: dict[int, float], after: dict[int, float]) -> dict | None:
    """Two states' value per user, paired: the means, the mean difference
    with its standard error, and how many users each was better for. None
    below EXAM_MIN_USERS users."""
    common = sorted(before.keys() & after.keys())
    if len(common) < EXAM_MIN_USERS:
        return None
    b, a = (np.array([x[u] for u in common]) for x in (before, after))
    d = a - b
    return {"users": len(common), "before": round(float(b.mean()), 4),
            "after": round(float(a.mean()), 4), "delta": round(float(d.mean()), 4),
            "se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4),
            "better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum())}


def rating_exam(models: list[GlobalModel], lists: dict[int, list[dict]], seed: int = 0
                ) -> list[dict[int, float]]:
    """Per model and exam user the rank correlation on their newest ratings,
    predicted from their older ones through the fit an app user of that size
    gets."""
    work = [(u, [(e["mal_id"], float(e["score"]), e["at"]) for e in es if e["score"] > 0], seed)
            for u, es in sorted(lists.items())]
    out: list[dict[int, float]] = [{} for _ in models]
    for (u, _, _), rhos in zip(work, parallel.run(_rating_exam, work, (models, item_store()))):
        for per, rho in zip(out, rhos or ()):
            if rho is not None:
                per[u] = rho
    return out


def _rating_exam(state, w) -> list[float | None] | None:
    from ..eval import spearman
    models, store = state
    u, ratings, seed = w
    if len(ratings) < EXAM_MIN_SCORED:
        return None
    # seeded per user, so every model sees the same split
    train, test, cutoff = split_user(ratings, np.random.default_rng(seed + u))
    ex = [Example(m, sc, recency_weight(a, cutoff), a) for m, sc, a in train]
    y = np.array([sc for _, sc, _ in test])
    out: list[float | None] = []
    for gm in models:
        um = fit_user(gm.pop, gm.stacker, store, ex, [], mode=blend_mode(len(ex)), **blend_opts())
        p = np.asarray(um.predict([m for m, _, _ in test]), dtype=float)
        ok = ~np.isnan(p)
        out.append(spearman(p[ok], y[ok]) if ok.sum() >= 5 and y[ok].std() > 0 else None)
    return out


State = tuple[GlobalModel, dict[str, ltr.OrderRanker]]     # a model and its learned orders


def list_exam(states: list[State], lists: dict[int, list[dict]], now: dt.datetime | None = None
              ) -> list[dict[int, float]]:
    """Per state and exam user the share of the titles they came to like in
    the last LIST_EXAM_DAYS that the state's Safe Bets or Discover, built
    from their list as it stood before, has in its first LIST_EXAM_TOP."""
    from ..surfaces import derived_ids, sequel_ids
    store = item_store()
    pool = ltr.safe_bets_pool(store, derived_ids() | sequel_ids())
    timed = any(n in ltr.TIME_FEATURES for _, orders in states for r in orders.values()
                for n in r.meta.get("features") or ())
    state = (states, store, pool, ltr.sample_activity() if timed else None,
             (now or dt.datetime.now(dt.UTC)) - dt.timedelta(days=LIST_EXAM_DAYS))
    users = sorted(lists)
    found = parallel.run(_list_exam, [lists[u] for u in users], state)
    return [{u: r[k] for u, r in zip(users, found) if r is not None} for k in range(len(states))]


def _list_exam(state, entries: list[dict]) -> list[float] | None:
    """One user of list_exam, per state; None when their list says nothing:
    too short before the moment, or nothing liked after it."""
    from .lists import build_tab
    from .scorer import HybridScorer
    states, store, pool, activity, cutoff = state
    entries = [e for e in entries if e["mal_id"] in store.rows]
    mine = [e for e in entries if e["at"] < cutoff]
    if sum(e["score"] > 0 for e in mine) < EXAM_MIN_SCORED:
        return None
    mean = float(np.mean([e["score"] for e in entries if e["score"] > 0]))
    logged = backlog(entries)            # entered in bulk, not watched then
    on_list = {e["mal_id"] for e in mine}
    shown = {m for m in pool if m not in on_list
             and ltr.aired_by(store.rows[m].get("start_date"), store.rows[m].get("season_year"),
                              cutoff.date())}
    liked = {e["mal_id"] for e in entries if e["at"] >= cutoff and e["score"] >= max(mean, 7.0)
             and e["mal_id"] not in logged} & shown
    if not liked:
        return None
    sc, im, li = ltr.history_examples(mine, cutoff)
    genres = {g for m in on_list for g in (store.rows[m].get("mal_genres") or [])}
    rows = [ltr._row(store, m) for m in pool if m in shown]
    out = []
    for gm, orders in states:
        um = fit_user(gm.pop, gm.stacker, store, sc, im, mode=blend_mode(len(sc)), **blend_opts(),
                      listed=li)
        scorer = HybridScorer(um, settings().model_mode, {}, {}, (1.0, 0.0),
                              {e.mal_id: e.score for e in sc}, {})
        taken: set[int] = set()
        found: set[int] = set()
        for tab in ("safe_bets", "discover"):
            # Discover starts where Safe Bets ends
            _, top = build_tab(scorer, [r for r in rows if r["mal_id"] not in taken], store, tab,
                               ltr.LIST_LIMIT, listed=li, familiar=genres, history=mine,
                               ranker=orders.get(tab), cutoff=cutoff, activity=activity)
            taken |= {c.mal_id for c in top}
            found |= {c.mal_id for c in top[:LIST_EXAM_TOP]}
        out.append(len(found & liked) / len(liked))
    return out


# ------------------------------------------------------------- the gate --

def gate_decision(user_before: list[float], user_after: list[float],
                  exam: dict | None, lists: dict | None = None) -> tuple[bool, str]:
    """Whether a candidate may replace the active state, and why (a code; the
    mail words it, notify.STRINGS "monthly.reason.*").

    With an exam (hundreds of users neither model has seen) the exam
    decides: the candidate fails only if it loses more than EXAM_TOLERANCE
    of mean rank correlation *and* more than one standard error of the
    paired difference - two equally good refits differ by about that much,
    and a bar inside the noise would reject a quarter of them. Its `lists`
    fail it when they find less of what people came to like by more than
    LIST_EXAM_TOLERANCE and two standard errors: two trainings of equal worth
    lie that far apart in one month of forty. The gate user
    vetoes a clear loss on their own 8 splits (mean drop above
    GATE_USER_VETO) only while the exam is not clearly better (gain within two
    standard errors): one profile must not keep thousands of lists' gain
    out (2026-10-10: a 4x larger sample, exam +.010, the owner -.022 - their
    taste, not a fault). A drop above GATE_USER_FLOOR still refuses - that is
    a broken fit. Without an exam the old single-user rule applies.
    """
    mb, ma = float(np.mean(user_before)), float(np.mean(user_after))
    if lists is not None and lists["delta"] < -max(LIST_EXAM_TOLERANCE, 2 * lists["se"]):
        return False, "lists_worse"
    if exam is not None:
        if exam["delta"] < -max(EXAM_TOLERANCE, exam.get("se", 0.0)):
            return False, "exam_worse"
        if ma < mb - GATE_USER_FLOOR:
            return False, "user_far_worse"
        clear = exam["delta"] > 2 * exam.get("se", float("inf"))
        if ma < mb - GATE_USER_VETO:
            return (True, "exam_clearly_better") if clear else (False, "user_worse")
        return True, "exam_passed"
    worst = min(a - b for a, b in zip(user_after, user_before))
    if ma < mb - GATE_TOLERANCE or worst < -GATE_MAX_SPLIT_DROP:
        return False, "user_worse"
    return True, "no_exam"


# ------------------------------------------------------------- the refit --

def refit(gate_user: str, dry_run: bool = False) -> dict:
    """Make a new state - population model and learned orders -, examine it
    against the active one on people neither has seen, and activate it if
    gate_decision and prospective_compare (the ratings given after
    recommendations; waits, blocking nothing, until there are enough) let it.
    A refused or broken-off run leaves what is live as it was. `dry_run`
    reports the decision, activates nothing and removes the candidate. Every
    step runs in a process of its own (parallel.apart)."""
    uid = require_one("SELECT id FROM app_user WHERE mal_username=%s", (gate_user,))["id"]
    live = one("SELECT id, created_at FROM global_model WHERE active")
    exam_ids = exam_users(live["created_at"]) if live else set()
    if len(exam_ids) < EXAM_MIN_USERS:
        exam_ids = set()
    # what a run that was killed left: never examined, no fallback
    execute("DELETE FROM global_model WHERE NOT active AND meta->>'candidate' = 'true'")
    new = parallel.apart(fit_global, activate=False, exclude=exam_ids or None, candidate=True)
    try:
        ltr.train_orders(new["id"])
        if missing := ltr.missing_orders(new["id"]):
            raise RuntimeError(f"model #{new['id']} has no learned order for {', '.join(missing)}")
        out = {"candidate": new["id"], "users": new["users"], "left_out": len(exam_ids)}
        out |= ({"passed": True, "reason": "first"} if live is None
                else parallel.apart(_examined, live["id"], new["id"], exam_ids, uid, gate_user))
        execute("UPDATE global_model SET meta = meta - 'candidate' WHERE id = %s", (new["id"],))
        if out["passed"] and not dry_run:
            activate_global(new["id"])
            out["activated"] = new["id"]
        else:
            out["kept"] = live["id"] if live else None
    except BaseException:
        _drop(new["id"])
        raise
    if dry_run:
        _drop(new["id"])
    # keep the active model and the two newest others as fallbacks (~24 MB each)
    execute("DELETE FROM global_model WHERE NOT active AND id NOT IN"
            " (SELECT id FROM global_model WHERE NOT active ORDER BY id DESC LIMIT 2)")
    log.info("monthly refit: %s", out)
    return out


def _drop(gid: int) -> None:
    """Remove a candidate that goes nowhere: it must not count as a fallback."""
    execute("DELETE FROM global_model WHERE id = %s AND NOT active", (gid,))


def _examined(live_id: int, new_id: int, exam_ids: set[int], uid: int, gate_user: str) -> dict:
    """The candidate against the active state: every check's numbers, `passed`
    and the `reason`."""
    current, candidate = active_global(), load_global(new_id)
    assert current is not None
    # the gate user at their own half-life and real size: the model they get
    hl = _half_life(uid)
    before = temporal_holdout(uid, GATE_SPLITS, gm=current, half_life=hl)
    after = temporal_holdout(uid, GATE_SPLITS, gm=candidate, half_life=hl)
    b = [r["spearman"] for r in before["per_holdout"]]
    a = [r["spearman"] for r in after["per_holdout"]]
    exam = lists = None
    if exam_ids:
        unseen = ltr.sample_lists(sorted(exam_ids))
        exam = compare(*rating_exam([current, candidate], unseen))
        lists = compare(*list_exam([(current, ltr.stored_orders(live_id)),
                                    (candidate, ltr.stored_orders(new_id))], unseen))
    ok, reason = gate_decision(b, a, exam, lists)
    pro = prospective_compare(current, candidate, gate_user)
    if ok and not pro["ok"]:
        ok, reason = False, "prospective_worse"
    return {"exam": exam, "lists": lists,
            "gate": {"user": gate_user, "half_life": hl, "before": before["spearman"],
                     "after": after["spearman"],
                     "worst_split_change": round(min(x - y for x, y in zip(a, b)), 4),
                     "better": sum(x > y + 1e-9 for x, y in zip(a, b)),
                     "worse": sum(x < y - 1e-9 for x, y in zip(a, b))},
            "prospective": pro, "passed": ok, "reason": reason}
