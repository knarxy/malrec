"""recsys/backlog.py: an undated entry on a day the user logged twenty or
more is backlog; a dated one never is, nor one on a quiet day."""
from __future__ import annotations

import datetime as dt

from malrec.recsys.backlog import backlog, dated

DAY = dt.datetime(2026, 5, 1, tzinfo=dt.UTC)


def test_bulk_days_of_undated_entries_are_backlog():
    bulk = [{"mal_id": k, "at": DAY + dt.timedelta(hours=10, seconds=k)} for k in range(25)]
    finished = [{"mal_id": 100, "at": DAY}]                           # a finish date, that day
    quiet = [{"mal_id": 200, "at": DAY + dt.timedelta(days=3, hours=20)}]
    got = backlog(bulk + finished + quiet)
    assert got == set(range(25))
    assert dated(DAY) and not dated(DAY + dt.timedelta(seconds=1))
    assert backlog(bulk, 0) == set() and backlog(bulk[:5]) == set()
