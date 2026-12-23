"""Seasonal shelves (malrec.seasonal, api.shelf_titles): a tag's panel over a
set of tags and hand-picked titles."""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from malrec import api, seasonal
from malrec.db import query


@pytest.fixture()
def asked(monkeypatch):
    """The parameters each query got; every query finds nothing."""
    seen: list[dict] = []
    monkeypatch.setattr(api, "query", lambda sql, args=None: seen.append(args) or [])
    monkeypatch.setattr(api, "target_user", lambda v, user: 7)
    return seen


def test_the_winter_shelf_asks_for_its_tags_and_its_picks(asked):
    out = api.shelf_titles("winter", v=None, user=None, limit=40)
    assert out == {"tag": "winter", "unlisted": 0, "titles": [], "yours": [], "yours_total": 0}
    assert len(asked) == 2                       # the unlisted titles and the list's own
    winter = seasonal.SHELVES["winter"]
    for args in asked:
        assert args["tags"] == ["Snowscape", "Ice Sports"]
        assert args["ids"] == list(seasonal.WINTER_PICKS)
        assert args["skip"] == list(seasonal.WINTER_SKIP)
        assert args["min_mean"] == 6.5
        assert args["u"] == 7
    assert not set(winter.picks) & set(winter.skip)        # never both


def test_an_unknown_shelf_is_not_found(asked):
    with pytest.raises(HTTPException) as e:
        api.shelf_titles("summer", v=None, user=None, limit=40)
    assert e.value.status_code == 404 and asked == []


def test_a_tag_is_a_set_of_that_one_tag(asked):
    with pytest.raises(HTTPException) as e:       # nothing found: unknown tag, as before
        api.tag_titles("Snowscape", v=None, user=None, limit=40)
    assert e.value.status_code == 404
    assert [(a["tags"], a["ids"], a["skip"], a["min_mean"]) for a in asked] \
        == [(["Snowscape"], [], [], 0.0)] * 2               # a tag leaves nothing out


def test_the_picks_are_main_works_in_the_catalogue():
    """Every hand-picked id names a title (a typo would drop out silently),
    a full work rather than side material, which the shelf never shows."""
    try:
        rows = query("SELECT mal_id, format_class(media_type) AS f FROM anime "
                     "WHERE mal_id = ANY(%(ids)s::int[])", {"ids": list(seasonal.WINTER_PICKS)})
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    if not rows:
        pytest.skip("no catalogue ingested yet")
    found = {r["mal_id"]: r["f"] for r in rows}
    assert set(found) == set(seasonal.WINTER_PICKS)
    assert set(found.values()) == {"main"}


def test_the_set_queries_run(monkeypatch):
    """Both queries, with tags and ids and with an empty id list, against the
    database's own schema."""
    try:
        query("SELECT 1")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    from malrec.taste import TAG_RANK_MIN
    w = seasonal.SHELVES["winter"]
    for tags, ids, skip, low in ((list(w.tags), list(w.picks), list(w.skip), w.min_mean),
                                 (["Snowscape"], [], [], 0.0)):
        args = {"u": -1, "tags": tags, "ids": ids, "skip": skip, "min_mean": low,
                "r": TAG_RANK_MIN, "n": 0}
        rows = query(api.TAG_UNLISTED_SQL, args)
        assert not {r["mal_id"] for r in rows} & set(skip)
        assert query(api.TAG_LISTED_SQL, args) == []      # no account -1, no list
