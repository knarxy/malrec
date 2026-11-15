"""Which later actions count as outcomes of a recommendation.

Runs the production outcome query on a scratch user. The point under test:
an action taken on MyAnimeList itself (seen by a list sync) counts exactly
like one taken in the app, and titles shown only in the user's own Plan to
Watch never count.
"""
from __future__ import annotations

import pytest

from malrec import learn
from malrec.db import execute, query, scalar
from malrec.ingest.store import get_or_create_user

SCRATCH = "malrec_test_learning"


@pytest.fixture()
def uid():
    try:
        scalar("SELECT 1")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    u = get_or_create_user(SCRATCH)
    yield u
    execute("DELETE FROM app_user WHERE mal_username=%s", (SCRATCH,))


def _show(uid, mal_id, surface="discover"):
    execute("INSERT INTO rec_log (user_id, surface, mal_id, rank, predicted, shown_at)"
            " VALUES (%s,%s,%s,1,7.5, now() - interval '2 days')", (uid, surface, mal_id))


def _list(uid, mal_id, status, score=0):
    execute("INSERT INTO list_entry (user_id, mal_id, status, score, updated_at)"
            " VALUES (%s,%s,%s,%s, now())", (uid, mal_id, status, score))


def test_mal_side_actions_are_outcomes(uid):
    # the user's mean is 8 (from two older, unshown ratings)
    execute("INSERT INTO list_entry (user_id, mal_id, status, score, updated_at) VALUES"
            " (%s, 900001, 'completed', 9, now() - interval '1 year'),"
            " (%s, 900002, 'completed', 7, now() - interval '1 year')", (uid, uid))
    cases = {1001: ("plan_to_watch", 0, True, False),   # added to PTW on MAL
             1002: ("watching", 0, True, False),        # started it
             1003: ("completed", 9, True, False),       # rated above mean
             1004: ("completed", 5, False, True),       # rated well below mean
             1005: ("dropped", 0, False, True)}         # dropped it
    for m, (st, sc, _, _) in cases.items():
        _show(uid, m)
        _list(uid, m, st, sc)
    _show(uid, 1006)
    execute("INSERT INTO feedback (user_id, mal_id, action) VALUES (%s, 1006, 'not_interested')",
            (uid,))
    _show(uid, 1007, surface="plan_to_watch")            # their own queue: never an outcome
    _list(uid, 1007, "completed", 10)
    rows = {r["mal_id"]: r for r in query(learn.OUTCOMES_SQL, {"surfaces": list(learn.DISCOVERY),
                                                                "since": "-infinity"})
            if r["user_id"] == uid}
    for m, (_, _, pos, neg) in cases.items():
        assert (rows[m]["positive"], rows[m]["negative"]) == (pos, neg), m
    assert (rows[1006]["positive"], rows[1006]["negative"]) == (False, True)
    assert 1007 not in rows


def _reactions(n_users, per_user, seed=0):
    """Accounts whose positive reactions follow the predicted score, relevance
    and novelty within the account (2 : 1 : 1 on the logit), while accounts
    with higher predictions overall react more negatively - the pooled
    reading's trap."""
    import numpy as np
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        base = 7.0 + 0.3 * u
        for _ in range(per_user):
            pred, rel, nov = base + rng.normal(0, 0.5), rng.normal(), rng.uniform()
            logit = 2.0 - 0.6 * u + 2.0 * (pred - base) + 1.0 * rel + 1.0 * (nov - 0.5)
            pos = bool(rng.uniform() < 1 / (1 + np.exp(-logit)))
            rows.append({"user_id": u, "predicted": pred, "relevance_z": rel, "novelty": nov,
                         "positive": pos, "negative": not pos})
    return rows


def test_the_weights_are_read_within_each_account(monkeypatch):
    """learn_weights: centred on each account, the exchange rate comes out
    (relevance and novelty worth about half a rating point per unit here)
    where the pooled regression gets the score's sign wrong; with too few
    accounts that show both kinds of reaction it waits. Reactions count from
    config.learning_since."""
    from sklearn.linear_model import LogisticRegression

    from malrec.config import settings
    rows = _reactions(10, 60)
    seen = {}

    def fake_query(sql, params):
        seen.update(params)
        return rows
    monkeypatch.setattr(learn, "query", fake_query)
    import numpy as np
    X = np.array([[r["predicted"], r["relevance_z"], r["novelty"]] for r in rows])
    y = np.array([r["positive"] for r in rows])
    assert LogisticRegression().fit(X, y).coef_[0][0] < 0          # pooled: wrong sign
    out = learn.learn_weights(min_events=200, min_users=8, boot=60)
    assert out["status"] == "ok", out
    assert 0.2 < out["relevance_points_per_sd"] < 1.0
    assert out["relevance_ci90"][0] < 0.5 < out["relevance_ci90"][1]
    assert seen["since"] == "-infinity" and out["since"] is None
    monkeypatch.setattr(settings(), "learning_since", "2026-11-08")
    rows[:] = _reactions(5, 60)
    out = learn.learn_weights(min_events=200, min_users=8, boot=20)
    assert out["users_both"] == 5 and out["status"].startswith("not enough")
    assert seen["since"] == "2026-11-08" and out["since"] == "2026-11-08"


def test_the_real_use_check_pairs_each_user_with_themselves():
    """P1-7: a change of who was active across the cut must not read as a
    change of the list."""
    from malrec.learn import paired_change

    def r(u, after, pos, complete=True):
        return {"user_id": u, "after": after, "positive": pos, "complete": complete}
    rows = ([r(1, False, 1), r(1, False, 0), r(1, True, 1), r(1, True, 1)]      # +0.5
            + [r(2, False, 0), r(2, True, 0), r(2, True, 1, complete=False)]    # 0
            + [r(3, True, 0)] * 10)                                             # after only
    out = paired_change(rows, "positive")
    assert out is not None and out["users"] == 2 and out["change"] == 0.25
    assert paired_change([r(1, True, 1)], "positive") is None


def test_the_report_counts_each_kind_of_outcome_per_tab(uid):
    """The report's list quality (learn.tab_quality): what happened to a
    tab's top titles within the window, one outcome kind at a time."""
    execute("INSERT INTO list_entry (user_id, mal_id, status, score, updated_at) VALUES"
            " (%s, 900001, 'completed', 9, now() - interval '1 year'),"
            " (%s, 900002, 'completed', 7, now() - interval '1 year')", (uid, uid))
    _show(uid, 2001, "safe_bets")
    _list(uid, 2001, "plan_to_watch")                    # added
    _show(uid, 2002, "safe_bets")
    _list(uid, 2002, "completed", 9)                     # added and liked
    _show(uid, 2003, "safe_bets")
    _list(uid, 2003, "dropped")                          # disliked
    _show(uid, 2004, "safe_bets")
    execute("INSERT INTO feedback (user_id, mal_id, action) VALUES (%s, 2004, 'not_interested')",
            (uid,))
    _show(uid, 2005, "safe_bets")                        # shown and left alone
    _show(uid, 2006, "discover")
    # two of them were also on screen: the seen part counts those alone
    for m in (2001, 2005):
        execute("INSERT INTO app_event (user_id, kind, surface, mal_id, first_at)"
                " VALUES (%s, 'card_seen', 'safe_bets', %s, now() - interval '2 days')",
                (uid, m))
    q = learn.tab_quality(surfaces=("safe_bets", "discover"))
    seen = [r for r in query(learn.TAB_OUTCOMES_SQL.format(shown=learn.SHOWN_SEEN),
                             {"surfaces": ["safe_bets"], "top": 10, "days": 28, "since": 90})
            if r["user_id"] == uid]
    assert sorted((r["mal_id"], r["added"]) for r in seen) == [(2001, True), (2005, False)]
    assert q["seen"]["safe_bets"]["titles"] >= 2
    mine = q["users"][SCRATCH]
    assert mine["safe_bets"] == {"titles": 5, "added": 2, "liked": 1, "disliked": 1,
                                 "dismissed": 1}
    assert mine["discover"] == {"titles": 1, "added": 0, "liked": 0, "disliked": 0,
                                "dismissed": 0}
    assert q["tabs"]["safe_bets"]["titles"] >= 5


def test_a_card_passed_over_for_days_moves_down(uid):
    """surfaces.passed_over: seen on many days without being acted on, a
    title loses part of its order key in the discovery tabs, after a grace of
    PASSED_GRACE days; Safe Bets keeps its order, and its views do not count."""
    import math

    from malrec.config import settings
    from malrec.surfaces import PASSED_GRACE, PASSED_SCALE, _adjusted, passed_over

    def seen(mal_id, surface, days):
        for d in range(days):
            execute("INSERT INTO app_event (user_id, kind, surface, mal_id, day)"
                    " VALUES (%s, 'card_seen', %s, %s, current_date - %s)",
                    (uid, surface, mal_id, d))
    seen(3001, "discover", PASSED_GRACE + 6)              # past the grace
    seen(3002, "discover", PASSED_GRACE)                  # within it
    seen(3003, "safe_bets", PASSED_GRACE + 20)            # Safe Bets' views
    got = passed_over(uid)
    pen = settings().passed_over_penalty
    assert 3002 not in got and 3003 not in got
    assert got[3001] == pytest.approx(-pen * (1 - math.exp(-6 / PASSED_SCALE)))
    assert _adjusted("discover", uid, [], 1.0) == got
    assert 3001 not in _adjusted("safe_bets", uid, [], 1.0)


def test_the_report_compares_each_tab_around_the_last_change(monkeypatch):
    """report.since_change: every report tab's top 10 before and after
    config.learning_since, in two-week windows; nothing without the date."""
    import datetime as dt

    from malrec import report
    from malrec.config import settings
    calls = []
    monkeypatch.setattr(report, "active_global", lambda: None)
    monkeypatch.setattr(report, "query", lambda *a, **k: [])
    monkeypatch.setattr(learn, "tab_quality", dict)
    monkeypatch.setattr(learn, "list_outcomes",
                        lambda cut, s, top, days: calls.append((cut, s, top, days)) or {"s": s})
    assert "since_change" not in report.report()
    monkeypatch.setattr(settings(), "learning_since", "2026-11-09")
    out = report.report()["since_change"]
    assert out["cut"] == "2026-11-09" and set(out["tabs"]) == set(learn.REPORT_TABS)
    assert calls[0] == (dt.datetime(2026, 11, 9, tzinfo=dt.UTC), learn.REPORT_TABS[0], 10, 14)
