"""Which list entries were logged, not watched, when they are dated.

A list entry's moment is its finish date, or without one its last update
(ltr.stacker_lists, the benchmark's snapshot). Two thirds of the ratings the
benchmark took for "rated after the cutoff" had no finish date, and 43 % of
those were updated on a day the user changed twenty or more entries: a
backlog logged at once, a re-scoring, an import - two thirds of them titles
older than two years (2026-11-08, cf_rating, 2026-04-11 to 10-10). Counted as
what users went on to watch, they rewarded the famous titles people had
seen long ago, and the learned orders learned to put them first.

An entry is backlog when it has no finish date - its moment is not exactly
midnight UTC, the time a date stands for - and it shares its UTC day with at
least `min_day` of the same user's entries.
"""
from __future__ import annotations

import datetime as dt
from collections import Counter

BACKLOG_DAY = 20       # entries a day from which an undated one counts as logged


def dated(at: dt.datetime) -> bool:
    """Whether a moment is a finish date (midnight UTC) rather than an update."""
    at = at.astimezone(dt.UTC)
    return at.hour == 0 and at.minute == 0 and at.second == 0 and at.microsecond == 0


def backlog(entries: list[dict], min_day: int = BACKLOG_DAY) -> set[int]:
    """The titles of `entries` (dicts with mal_id and at) logged in bulk:
    undated, on a UTC day with at least `min_day` of the user's entries.
    0 = none."""
    if min_day <= 0:
        return set()
    per_day = Counter(e["at"].astimezone(dt.UTC).date() for e in entries)
    return {e["mal_id"] for e in entries
            if not dated(e["at"]) and per_day[e["at"].astimezone(dt.UTC).date()] >= min_day}
