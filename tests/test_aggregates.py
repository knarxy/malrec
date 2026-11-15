"""The sample's materialized aggregates (malrec.aggregates,
db/migrations/033_aggregates.sql): refreshed without blocking readers, and
read by the quiz and the sequel deltas."""
from __future__ import annotations

import pytest

from malrec import aggregates
from malrec.db import query, scalar


def test_every_view_is_refreshed_concurrently(monkeypatch):
    ran: list[str] = []
    monkeypatch.setattr(aggregates, "execute", lambda sql, *a, **kw: ran.append(sql))
    out = aggregates.refresh()
    assert set(out) == set(aggregates.VIEWS)
    assert ran == [f"REFRESH MATERIALIZED VIEW CONCURRENTLY {v}" for v in aggregates.VIEWS]


@pytest.fixture(scope="module")
def db():
    try:
        scalar("SELECT 1")
    except Exception as e:                      # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    return True


def test_the_views_can_be_refreshed_concurrently(db):
    """CONCURRENTLY needs a populated view with a unique index."""
    for v in aggregates.VIEWS:
        assert scalar("SELECT relispopulated FROM pg_class WHERE relname=%s", (v,)), v
        assert scalar("SELECT count(*) FROM pg_index i JOIN pg_class c ON c.oid = i.indrelid"
                      " WHERE c.relname=%s AND i.indisunique", (v,)), v


def test_the_quiz_and_the_sequel_deltas_read_them(db, monkeypatch):
    from malrec import quiz, surfaces
    monkeypatch.setitem(surfaces._deltas, "value", None)
    d = surfaces.sequel_deltas()
    assert set(d) == {"pairs", "global"}
    assert len(d["pairs"]) == scalar("SELECT count(*) FROM sequel_delta")
    rows = query(quiz.STATS_SQL, (5,))
    assert len(rows) <= 5 and all({"mal_id", "n", "sd"} <= set(r) for r in rows)
