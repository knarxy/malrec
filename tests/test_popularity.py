"""Age-fair popularity for the Hidden Gems pool (malrec.recsys.popularity)."""
from __future__ import annotations

import datetime as dt

from malrec.recsys import popularity as pop

TODAY = dt.date(2026, 10, 20)
CURVE = ((0.0, 0.0), (3.0, 0.35), (12.0, 0.55), (36.0, 0.75), (121.0, 1.0))


def test_young_titles_are_scaled_old_ones_keep_their_count(monkeypatch):
    monkeypatch.setattr(pop, "GROWTH", CURVE)
    a_year = TODAY - dt.timedelta(days=round(12 * 30.44))
    assert abs(pop.grown(10_000, a_year, TODAY) / (10_000 / 0.55) - 1) < 0.01
    assert pop.grown(10_000, dt.date(2005, 4, 1), TODAY) == 10_000
    assert pop.grown(10_000, None, TODAY) == 10_000                 # no start date: as counted
    assert pop.grown(10_000, TODAY, TODAY) == 10_000 / pop.SHARE_FLOOR   # capped scale-up
    assert pop.grown(None, TODAY, TODAY) == 0


def test_a_young_title_on_course_for_many_members_is_no_gem(monkeypatch):
    monkeypatch.setattr(pop, "GROWTH", CURVE)
    cuts = pop.bars([100_000 - m for m in range(1, 2500)])    # #1,200: 98,800; #2,000: 98,000
    young = {"mal_popularity": 5000, "members": 30_000, "start_date": TODAY - dt.timedelta(days=60)}
    assert pop.is_gem(young, "rank", cuts, TODAY)                  # raw: a "gem"
    assert not pop.is_gem(young, "grown", cuts, TODAY)             # on course for 150,000
    quiet = {"mal_popularity": 1300, "members": 98_000, "start_date": dt.date(2010, 1, 1)}
    known = {"mal_popularity": 1100, "members": 99_000, "start_date": dt.date(2010, 1, 1)}
    assert pop.is_gem(quiet, "grown", cuts, TODAY) and pop.is_gem(quiet, "rank", cuts, TODAY)
    assert not pop.is_gem(known, "grown", cuts, TODAY)


def test_scaled_new_titles_push_no_old_one_into_the_pool(monkeypatch):
    monkeypatch.setattr(pop, "GROWTH", CURVE)
    members = [300_000 - 100 * k for k in range(2500)]
    cuts = pop.bars(members + [90_000] * 500)                       # 500 new titles, scaled up
    old = {"mal_popularity": 1150, "members": members[1149], "start_date": dt.date(2012, 1, 1)}
    assert not pop.is_gem(old, "grown", cuts, TODAY)


def test_under_a_year_old_a_title_has_to_be_less_known_to_count(monkeypatch):
    monkeypatch.setattr(pop, "GROWTH", CURVE)
    cuts = (200_000.0, 100_000.0)
    old = {"members": 150_000, "start_date": dt.date(2010, 1, 1)}
    young = {"members": 70_000, "start_date": TODAY - dt.timedelta(days=200)}   # on course: ~127k
    quiet = {"members": 40_000, "start_date": TODAY - dt.timedelta(days=200)}
    assert pop.is_gem(old, "grown", cuts, TODAY)
    assert not pop.is_gem(young, "grown", cuts, TODAY)
    assert pop.is_gem(quiet, "grown", cuts, TODAY)


def test_known_already_takes_points_off_old_famous_titles_only(monkeypatch):
    """surfaces.known_already: per log10 step inside the KNOWN_RANK most
    popular, from KNOWN_AGE years after release, times the ranking share;
    nothing for a new, a lesser-known or an undated title, nothing when off."""
    import math

    from malrec.config import settings
    from malrec.surfaces import KNOWN_RANK, known_already
    titles = [(1, 3, 2010),          # famous and old
              (2, 30, 2019),         # well known, old
              (3, 3, 2026),          # famous, this year's
              (4, 900, 2005),        # old, not one everyone has met
              (5, 10, None),         # no release year
              (6, None, 2001)]       # no popularity rank
    monkeypatch.setattr(settings(), "known_penalty", 0.0)
    assert known_already(titles, 1.0, 2026) == {}
    monkeypatch.setattr(settings(), "known_penalty", 0.2)
    got = known_already(titles, 1.0, 2026)
    assert set(got) == {1, 2}
    assert math.isclose(got[1], -0.2 * math.log10(KNOWN_RANK / 3))
    assert math.isclose(got[2], -0.2 * math.log10(KNOWN_RANK / 30))
    # a thin list (ranking share near 0) is left alone
    assert known_already(titles, 0.0, 2026) == {}
    half = known_already(titles, 0.5, 2026)
    assert math.isclose(half[1], got[1] / 2)


def test_deep_cut_needs_the_gem_pool_and_a_settled_audience(monkeypatch):
    """The "Geheimtipp" flag (2026-12-05): raw popularity put it on nearly
    every new show; now only Hidden Gems' pool, never what is airing or began
    within DEEP_CUT_DAYS."""
    monkeypatch.setattr(pop, "GROWTH", CURVE)
    today = dt.datetime.now(dt.UTC).date()
    long_ago = today - dt.timedelta(days=4000)
    rows = [  # bars from 2,500 well-known titles: #1,200 has 100,000 - 1,200 members
        {"mal_id": 10_000 + k, "mal_popularity": k, "members": 100_000 - k,
         "start_date": long_ago, "status": "finished_airing"} for k in range(1, 2500)]
    rows += [
        {"mal_id": 1, "mal_popularity": 3000, "members": 2_000, "start_date": long_ago,
         "status": "finished_airing"},                                   # a deep cut
        {"mal_id": 2, "mal_popularity": 3000, "members": 2_000,
         "start_date": today - dt.timedelta(days=30), "status": "currently_airing"},
        {"mal_id": 3, "mal_popularity": 3000, "members": 2_000,
         "start_date": today - dt.timedelta(days=60), "status": "finished_airing"},
        {"mal_id": 4, "mal_popularity": 3000, "members": 2_000, "start_date": None,
         "status": "finished_airing"},
        {"mal_id": 5, "mal_popularity": 900, "members": 99_500, "start_date": long_ago,
         "status": "finished_airing"},                                   # well known
    ]
    import malrec.db
    monkeypatch.setattr(malrec.db, "query", lambda *a, **k: rows)
    monkeypatch.setitem(pop._cache, "day", None)
    assert {1, 2, 3, 4} <= pop.gem_ids("grown") and 5 not in pop.gem_ids("grown")
    assert pop.deep_cut_ids("grown") & {1, 2, 3, 4, 5} == {1}
    monkeypatch.setitem(pop._cache, "day", None)
