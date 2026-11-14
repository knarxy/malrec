"""The in-memory discovery pool (recsys/pool.py) against the SQL rules it
stands in for: prerequisites through any format, main-format ones required,
and Up Next's continuations. No database."""
from __future__ import annotations

from malrec.recsys.pool import Relations, prequel_chains

# 1 -> 2 (OVA) -> 3 -> 4: each the prequel of the next; 5 has no relations;
# 6 is 1's main-format sequel too (a film), 7 a side story's sequel
PRE = {2: {1}, 3: {2}, 4: {3}, 6: {1}}
MAIN = {1, 3, 4, 5, 6}


def entry(m: int, status: str = "completed", score: int = 8) -> dict:
    return {"mal_id": m, "status": status, "score": score}


def test_chains_walk_any_format_but_require_main_ones():
    chains = prequel_chains(PRE, MAIN, [1, 2, 3, 4, 5, 6])
    assert chains[3] == {1}                     # the OVA in between is not required
    assert chains[4] == {1, 3}
    assert chains[6] == {1}
    assert 1 not in chains and 5 not in chains  # nothing before them
    assert 2 not in chains or chains[2] == {1}


def test_a_cycle_never_makes_a_title_its_own_prerequisite():
    chains = prequel_chains({1: {2}, 2: {1}}, {1, 2}, [1, 2])
    assert chains == {1: {2}, 2: {1}}


def test_unmet_prerequisites_and_continuations_leave_the_pool():
    rel = Relations(prequel_chains(PRE, MAIN, [3, 4, 6]), {1: frozenset({6}), 3: frozenset({4})})
    # nothing watched: every sequel waits for its first season
    assert rel.exclusions([]) == {3, 4, 6}
    # 1 completed and liked: 3 and 6 are open, 6 is Up Next's
    out = rel.exclusions([entry(1, score=9)])
    assert out == {4, 6}
    # 1 completed but rated under the bar: 6 stays a discovery
    assert rel.exclusions([entry(1, score=5), entry(5, score=9), entry(5, score=9)]) == {4}
    # 1 only watching: the chain is not met
    assert rel.exclusions([entry(1, "watching", 0)]) == {3, 4, 6}


def test_the_continuation_bar_follows_the_users_mean():
    rel = Relations({}, {1: frozenset({6})})
    # mean 9: the bar is 8, a 7 does not carry the sequel over to Up Next
    assert rel.exclusions([entry(1, score=7), entry(2, score=10), entry(3, score=10)]) == set()
    # never below 6
    assert rel.exclusions([entry(1, score=6), entry(2, score=3)]) == {6}
    assert rel.exclusions([entry(1, score=5), entry(2, score=3)]) == set()


def test_up_next_offers_what_production_would():
    """pool.continuations against NEXT_UP_SQL's rules: a liked or unscored
    completion opens its sequel; not one rated under the bar, not one on the
    list, not before it airs, not past an unmet prerequisite; anchored on the
    main-format prequel."""
    import datetime as dt

    from malrec.recsys.pool import continuations
    day = dt.date(2026, 4, 11)
    aired = {"format_class": "main", "start_date": dt.date(2025, 1, 1)}
    rows = {m: dict(aired) for m in (1, 3, 4, 6, 8, 9, 10, 11)}
    rows[2] = {"format_class": "side", "start_date": dt.date(2024, 1, 1)}
    rows[10]["start_date"] = dt.date(2026, 7, 1)             # airs after the day
    pairs = {1: {6}, 2: {3}, 3: {4}, 8: {9}, 5: {10}, 7: {11}, 12: {6}}
    chain = {4: frozenset({1, 3}), 6: frozenset({1}), 3: frozenset({1})}
    es = [entry(1, score=9), entry(2, score=0), entry(3, score=5),   # 3 under the bar
          entry(8, score=8), entry(9, "plan_to_watch", 0), entry(5, score=9),
          entry(7, "watching", 0), entry(12, score=7)]
    got = continuations(es, {e["mal_id"] for e in es}, day, rows, pairs, chain)
    # 6 follows both 1 (main, 9) and 12 (no row: not main) - anchored on 1;
    # 3 is listed; 4 follows 3, rated under the bar; 9 is listed; 10 airs
    # later; 11 follows a title only being watched
    assert set(got) == {6}
    assert got[6][0] == 1
    rows[12] = dict(aired)
    es[-1] = entry(12, score=10)
    assert continuations(es, {e["mal_id"] for e in es}, day, rows, pairs, chain)[6][0] == 12



def test_continuation_orders():
    """surfaces.continuation_order: by the prediction; the newest first
    (unknown start dates last); the two averaged by rank; the prediction
    plus a fading point for a title that just began airing."""
    import datetime as dt

    import pytest

    from malrec.surfaces import continuation_order
    final = [8.0, 7.5, 9.0, 7.0]
    start = [dt.date(2020, 1, 1), dt.date(2026, 3, 1), None, dt.date(2025, 9, 1)]
    today = dt.date(2026, 4, 11)
    assert continuation_order(final, start, "served", today) == [2, 0, 1, 3]
    assert continuation_order(final, start, "newest", today) == [1, 3, 0, 2]
    # served ranks 2,0,1,3 and newest 1,3,0,2: sums 0:3, 1:2, 2:3, 3:4
    assert continuation_order(final, start, "blend", today) == [1, 2, 0, 3]
    # 7.5 + exp(-41/365) = 8.39 passes 8.0 (six years old), not 9.0
    assert continuation_order(final, start, "fresh", today)[:3] == [2, 1, 0]
    with pytest.raises(ValueError):
        continuation_order(final, start, "nope", today)
