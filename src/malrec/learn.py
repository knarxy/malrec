"""Learning the ranking weights from what people do in the app.

Every surface build logs what was shown with its ranking inputs (rec_log).
Outcomes come afterwards, from explicit actions only - in the app or on
MyAnimeList itself (seen by the next list sync):

    positive   queued it, put it on Plan to Watch, started it, completed it
               unscored, or rated it at or above their own mean
    negative   "Not for me", dropped it, or rated it more than a point below
               their mean

A title that was shown and ignored is not a negative: most of a 50-item list
is never even scrolled to, so silence says little. A logistic regression of
outcome on (predicted score, relevance, novelty) then says how many rating
points a standard deviation of relevance, or full novelty, is actually worth
to people - the exchange rate the ranking hard-codes today.

Within each account: the inputs are centred on the account's own mean and
the uncertainty comes from resampling accounts. Pooled over accounts the
regression read who reacts how, not what moves a reaction - in the first
214 reactions (2026-11-08) one account gave 83 of them, 73 positive, and the
predicted score came out with the wrong sign. Only accounts with both kinds
of reaction say anything; nothing is suggested below `min_events` reactions
from `min_users` of them, or while the predicted score does not explain the
outcomes in 95 % of the resamples. Counted from config.learning_since: the
lists the reactions answered changed then.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .config import settings
from .db import query

log = logging.getLogger(__name__)

# Only what a discovery list put in front of the user: titles in their own
# Plan to Watch, continuations and announcements are shown because they chose
# them already, so acting on those says nothing about the ranking.
DISCOVERY = ("safe_bets", "discover", "hidden_gems", "this_season")

# Outcomes read the list as it is now, so an action taken on MyAnimeList
# itself counts exactly like one taken in the app once a sync has seen it.
OUTCOMES_SQL = """
    WITH shown AS (
        SELECT DISTINCT ON (l.user_id, l.mal_id) l.user_id, l.mal_id, l.predicted,
               l.relevance_z, l.novelty, l.personal_share, l.shown_at
          FROM rec_log l
         WHERE l.surface = ANY(%(surfaces)s) AND l.shown_at >= %(since)s::timestamptz
         ORDER BY l.user_id, l.mal_id, l.shown_at),
    mu AS (SELECT user_id, avg(score) m FROM list_entry WHERE score > 0 GROUP BY user_id)
    SELECT s.*,
           EXISTS (SELECT 1 FROM feedback f WHERE f.user_id = s.user_id AND f.mal_id = s.mal_id
                     AND f.action = 'queued' AND f.created_at >= s.shown_at)
           OR coalesce(le.status IN ('plan_to_watch', 'watching')
                       OR (le.status = 'completed' AND le.score = 0)
                       OR (le.score > 0 AND le.score >= mu.m), false) AS positive,
           EXISTS (SELECT 1 FROM feedback f WHERE f.user_id = s.user_id AND f.mal_id = s.mal_id
                     AND f.action = 'not_interested' AND f.created_at >= s.shown_at)
           OR coalesce(le.status = 'dropped'
                       OR (le.score > 0 AND le.score < mu.m - 1), false) AS negative
      FROM shown s
      LEFT JOIN list_entry le ON le.user_id = s.user_id AND le.mal_id = s.mal_id
                             AND le.updated_at >= s.shown_at
      LEFT JOIN mu ON mu.user_id = s.user_id
"""


def learn_weights(min_events: int = 200, min_users: int = 8, boot: int = 200) -> dict:
    from sklearn.linear_model import LogisticRegression

    cfg = settings()
    since = cfg.learning_since or None
    rows = [r for r in query(OUTCOMES_SQL, {"surfaces": list(DISCOVERY),
                                            "since": since or "-infinity"})
            if r["positive"] != r["negative"]]
    by: dict[int, list[int]] = {}
    for k, r in enumerate(rows):
        by.setdefault(r["user_id"], []).append(k)
    y = np.array([r["positive"] for r in rows], dtype=int)
    both = [u for u, ks in by.items() if 0 < y[ks].sum() < len(ks)]
    pos = int(y.sum())
    out: dict[str, Any] = {"events": len(rows), "positive": pos, "negative": len(rows) - pos,
                           "users": len(by), "users_both": len(both), "since": since,
                           "min_events": min_events, "min_users": min_users}
    if len(rows) < min_events or len(both) < min_users:
        out["status"] = (f"not enough feedback yet: need {min_events} reactions, from at least "
                         f"{min_users} accounts with both kinds")
        return out

    # each account's inputs centred on its own mean: what moves a reaction,
    # not who reacts how
    X = np.array([[r["predicted"], r["relevance_z"], r["novelty"]] for r in rows], dtype=float)
    for ks in by.values():
        X[ks] -= X[ks].mean(axis=0)

    def coef(users):
        ks = [k for u in users for k in by[u]]
        if len(set(y[ks])) < 2:
            return None
        return LogisticRegression(C=1.0).fit(X[ks], y[ks]).coef_[0]

    point = coef(both)
    rng = np.random.default_rng(0)
    cs = [c for c in (coef(rng.choice(both, len(both))) for _ in range(boot)) if c is not None]
    if point is None or point[0] <= 1e-6 or np.mean([c[0] > 0 for c in cs]) < 0.95:
        out["status"] = "predicted score does not explain the outcomes; no exchange rate"
        return out
    samples = [(c[1] / c[0], c[2] / c[0]) for c in cs if c[0] > 1e-6]
    rel = np.array([s[0] for s in samples])
    nov = np.array([s[1] for s in samples])
    out.update({
        "status": "ok",
        "relevance_points_per_sd": round(float(point[1] / point[0]), 3),
        "relevance_ci90": [round(float(np.quantile(rel, q)), 3) for q in (0.05, 0.95)],
        "novelty_points": round(float(point[2] / point[0]), 3),
        "novelty_ci90": [round(float(np.quantile(nov, q)), 3) for q in (0.05, 0.95)],
        "current": {"relevance_weight": cfg.relevance_weight,
                    "relevance_weight_personal": cfg.relevance_weight_personal,
                    "novelty_weight": cfg.novelty_weight},
        "note": "Suggestions only. Change a weight when its interval excludes the current "
                "value, then re-run the benchmark: the learned orders are trained on the "
                "hand key's terms, and the relevance weights are in their fingerprint.",
    })
    return out


# The top of one tab, before and after a change: each (user, title) counts
# once per period it reached the top `top` in, from its first showing there,
# with what happened in the `days` after that - a title on top both before
# and after counts in both. What happened is read from list_event (030) for
# titles first shown once it was recording, so a later change cannot stand
# in for the outcome inside the window; before that, from the list as it is
# now and list_entry.updated_at (the old reading, audit 2026-10-23 P1-7).
LIST_OUTCOMES_SQL = """
    WITH shown AS (
        SELECT DISTINCT ON (l.user_id, l.mal_id, l.shown_at >= %(cut)s)
               l.user_id, l.mal_id, l.shown_at
          FROM rec_log l
         WHERE l.surface = %(surface)s AND l.rank <= %(top)s
         ORDER BY l.user_id, l.mal_id, l.shown_at >= %(cut)s, l.shown_at),
    mu AS (SELECT user_id, avg(score) m FROM list_entry WHERE score > 0 GROUP BY user_id),
    since AS (SELECT min(at) AS t FROM list_event),
    w AS (SELECT s.*, s.shown_at + make_interval(days => %(days)s) AS until,
                 s.shown_at >= coalesce((SELECT t FROM since), 'infinity') AS tracked
            FROM shown s)
    SELECT w.user_id, w.shown_at >= %(cut)s AS after, w.until <= now() AS complete, w.tracked,
           EXISTS (SELECT 1 FROM feedback f WHERE f.user_id = w.user_id AND f.mal_id = w.mal_id
                     AND f.action = 'queued' AND f.created_at >= w.shown_at
                     AND f.created_at < w.until)
           OR CASE WHEN w.tracked THEN EXISTS (
                  SELECT 1 FROM list_event e WHERE e.user_id = w.user_id
                     AND e.mal_id = w.mal_id AND e.at >= w.shown_at AND e.at < w.until
                     AND (e.status IN ('plan_to_watch', 'watching')
                          OR (e.status = 'completed' AND e.score = 0)
                          OR (e.score > 0 AND e.score >= mu.m)))
              ELSE coalesce(le.status IN ('plan_to_watch', 'watching')
                            OR (le.status = 'completed' AND le.score = 0)
                            OR (le.score > 0 AND le.score >= mu.m), false) END AS positive,
           EXISTS (SELECT 1 FROM feedback f WHERE f.user_id = w.user_id AND f.mal_id = w.mal_id
                     AND f.action = 'not_interested' AND f.created_at >= w.shown_at
                     AND f.created_at < w.until)
           OR CASE WHEN w.tracked THEN EXISTS (
                  SELECT 1 FROM list_event e WHERE e.user_id = w.user_id
                     AND e.mal_id = w.mal_id AND e.at >= w.shown_at AND e.at < w.until
                     AND (e.status = 'dropped' OR (e.score > 0 AND e.score < mu.m - 1)))
              ELSE coalesce(le.status = 'dropped'
                            OR (le.score > 0 AND le.score < mu.m - 1), false) END AS negative
      FROM w
      LEFT JOIN list_entry le ON le.user_id = w.user_id AND le.mal_id = w.mal_id
                             AND le.updated_at >= w.shown_at AND le.updated_at < w.until
      LEFT JOIN mu ON mu.user_id = w.user_id
"""


def paired_change(rows: list[dict], key: str) -> dict | None:
    """After minus before, per user who has closed windows in both periods:
    the mean of those differences and its standard error. Pooling every
    title compares different users when the user mix changed (5 before, 9
    after in October 2026); this does not."""
    by: dict[int, dict[bool, list]] = {}
    for r in rows:
        if r["complete"]:
            by.setdefault(r["user_id"], {}).setdefault(r["after"], []).append(r[key])
    d = [float(np.mean(v[True]) - np.mean(v[False])) for v in by.values()
         if v.get(True) and v.get(False)]
    if not d:
        return None
    se = float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None
    return {"users": len(d), "change": round(float(np.mean(d)), 3),
            "se": round(se, 3) if se is not None else None}


def list_outcomes(cut, surface: str = "safe_bets", top: int = 10, days: int = 28) -> dict:
    """What people did with a tab's top `top` titles shown before `cut` vs
    from `cut` on (a ranking change's real-world test): per period
    the titles whose `days`-day window has closed, the share acted on
    positively and negatively, and both as the mean over users, so one busy
    account does not decide; `paired` compares the same users across the
    cut (paired_change). Windows still open are counted as pending."""
    rows = query(LIST_OUTCOMES_SQL, {"surface": surface, "top": top, "cut": cut, "days": days})
    out: dict[str, Any] = {"surface": surface, "top": top, "days": days, "cut": str(cut)}
    for name, after in (("before", False), ("after", True)):
        rs = [r for r in rows if r["after"] == after]
        done = [r for r in rs if r["complete"]]
        per_user: dict[int, list] = {}
        for r in done:
            per_user.setdefault(r["user_id"], []).append(r)
        out[name] = {
            "titles": len(done), "pending": len(rs) - len(done), "users": len(per_user),
            "positive": round(float(np.mean([r["positive"] for r in done])), 3) if done else None,
            "negative": round(float(np.mean([r["negative"] for r in done])), 3) if done else None,
            "positive_user_mean": round(float(np.mean(
                [np.mean([r["positive"] for r in v]) for v in per_user.values()])), 3)
            if per_user else None,
            "negative_user_mean": round(float(np.mean(
                [np.mean([r["negative"] for r in v]) for v in per_user.values()])), 3)
            if per_user else None}
    out["paired"] = {"positive": paired_change(rows, "positive"),
                     "negative": paired_change(rows, "negative")}
    out["tracked_titles"] = sum(1 for r in rows if r["complete"] and r["tracked"])
    if not out["after"]["titles"]:
        out["note"] = (f"no {days}-day window after the cut has closed yet; "
                       "run again once one has")
    return out


# ------------------------------------------------------- list quality --
#
# What the admin report leads with: per tab, what happened to the titles it
# put in someone's top `top` within `days` of the first time it did. Four
# outcomes, from the same sources as LIST_OUTCOMES_SQL (list_event once it
# records, the list as it is now before that):
#   added      queued in the app, or on the list in any status but dropped
#   liked      rated at least the user's mean
#   disliked   dropped, or rated more than a point under the mean
#   dismissed  "Not for me"
# A title nobody acted on counts in the denominator only: most of a list is
# never looked at, so the rates are low by nature; they compare tabs, and a
# tab before and after a change, not lists with some ideal.
REPORT_TABS = ("safe_bets", "discover", "hidden_gems", "this_season", "next_up")

# what a tab put in someone's top `top` (every build is logged, rec_log) ...
SHOWN_BUILT = """
        SELECT DISTINCT ON (l.user_id, l.surface, l.mal_id)
               l.user_id, l.surface, l.mal_id, l.shown_at
          FROM rec_log l
         WHERE l.surface = ANY(%(surfaces)s) AND l.rank <= %(top)s
           AND l.shown_at >= now() - make_interval(days => %(since)s)
         ORDER BY l.user_id, l.surface, l.mal_id, l.shown_at"""
# ... and what the user actually had on screen (the app's card_seen events)
SHOWN_SEEN = """
        SELECT DISTINCT ON (e.user_id, e.surface, e.mal_id)
               e.user_id, e.surface, e.mal_id, e.first_at AS shown_at
          FROM app_event e
         WHERE e.kind = 'card_seen' AND e.surface = ANY(%(surfaces)s)
           AND e.day >= current_date - %(since)s
         ORDER BY e.user_id, e.surface, e.mal_id, e.first_at"""

TAB_OUTCOMES_SQL = """
    WITH shown AS ({shown}),
    mu AS (SELECT user_id, avg(score) m FROM list_entry WHERE score > 0 GROUP BY user_id),
    first_event AS (SELECT min(at) AS t FROM list_event),
    w AS (SELECT s.*, s.shown_at + make_interval(days => %(days)s) AS until,
                 s.shown_at >= coalesce((SELECT t FROM first_event), 'infinity') AS tracked
            FROM shown s)
    SELECT w.user_id, w.surface, w.mal_id, w.until <= now() AS complete,
           EXISTS (SELECT 1 FROM feedback f WHERE f.user_id = w.user_id AND f.mal_id = w.mal_id
                     AND f.action = 'not_interested' AND f.created_at >= w.shown_at
                     AND f.created_at < w.until) AS dismissed,
           EXISTS (SELECT 1 FROM feedback f WHERE f.user_id = w.user_id AND f.mal_id = w.mal_id
                     AND f.action = 'queued' AND f.created_at >= w.shown_at
                     AND f.created_at < w.until)
           OR CASE WHEN w.tracked THEN EXISTS (
                  SELECT 1 FROM list_event e WHERE e.user_id = w.user_id AND e.mal_id = w.mal_id
                     AND e.at >= w.shown_at AND e.at < w.until
                     AND e.status IS NOT NULL AND e.status <> 'dropped')
              ELSE coalesce(le.status <> 'dropped', false) END AS added,
           CASE WHEN w.tracked THEN EXISTS (
                  SELECT 1 FROM list_event e WHERE e.user_id = w.user_id AND e.mal_id = w.mal_id
                     AND e.at >= w.shown_at AND e.at < w.until
                     AND e.score > 0 AND e.score >= mu.m)
              ELSE coalesce(le.score > 0 AND le.score >= mu.m, false) END AS liked,
           CASE WHEN w.tracked THEN EXISTS (
                  SELECT 1 FROM list_event e WHERE e.user_id = w.user_id AND e.mal_id = w.mal_id
                     AND e.at >= w.shown_at AND e.at < w.until
                     AND (e.status = 'dropped' OR (e.score > 0 AND e.score < mu.m - 1)))
              ELSE coalesce(le.status = 'dropped' OR (le.score > 0 AND le.score < mu.m - 1),
                            false) END AS disliked
      FROM w
      LEFT JOIN list_entry le ON le.user_id = w.user_id AND le.mal_id = w.mal_id
                             AND le.updated_at >= w.shown_at AND le.updated_at < w.until
      LEFT JOIN mu ON mu.user_id = w.user_id
"""

OUTCOME_KINDS = ("added", "liked", "disliked", "dismissed")


def _rates(rows: list[dict]) -> dict[str, Any]:
    """Pooled shares of each outcome, their mean over users (one busy account
    does not decide), and the counts."""
    per_user: dict[int, list[dict]] = {}
    for r in rows:
        per_user.setdefault(r["user_id"], []).append(r)
    out: dict[str, Any] = {"titles": len(rows), "users": len(per_user)}
    for k in OUTCOME_KINDS:
        n = sum(bool(r[k]) for r in rows)
        out[k] = n
        out[f"{k}_rate"] = round(n / len(rows), 3) if rows else None
        out[f"{k}_user_mean"] = (round(float(np.mean([np.mean([bool(r[k]) for r in v])
                                                      for v in per_user.values()])), 3)
                                 if per_user else None)
    return out


def tab_quality(top: int = 10, days: int = 28, since: int = 90,
                surfaces: tuple[str, ...] = REPORT_TABS) -> dict:
    """What happened to each tab's top `top` titles shown in the last `since`
    days, within `days` of their first showing: per tab over everyone, and
    per user. A window still open counts what happened so far; `open` says
    how many titles that is. `seen` is the same for the cards the user had
    on screen, wherever in the tab, from the first day they saw each."""
    args = {"surfaces": list(surfaces), "top": top, "days": days, "since": since}
    rows = query(TAB_OUTCOMES_SQL.format(shown=SHOWN_BUILT), args)
    seen = query(TAB_OUTCOMES_SQL.format(shown=SHOWN_SEEN), args)
    users = {r["user_id"]: r["user_id"] for r in rows}
    names = {r["id"]: r["mal_username"] for r in query(
        "SELECT id, mal_username FROM app_user WHERE id = ANY(%s)", (list(users),))}
    out: dict[str, Any] = {"top": top, "days": days, "since": since, "tabs": {}, "seen": {},
                           "users": {}}
    for s in surfaces:
        for key, src in (("tabs", rows), ("seen", seen)):
            rs = [r for r in src if r["surface"] == s]
            if rs:
                out[key][s] = _rates(rs) | {"open": sum(not r["complete"] for r in rs)}
    for uid in sorted(users):
        mine = [r for r in rows if r["user_id"] == uid]
        out["users"][names.get(uid, str(uid))] = {
            s: {k: sum(bool(r[k]) for r in rs) for k in OUTCOME_KINDS} | {"titles": len(rs)}
            for s in surfaces if (rs := [r for r in mine if r["surface"] == s])}
    return out
