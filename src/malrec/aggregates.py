"""Aggregates over the population sample kept as materialized views
(db/migrations/033_aggregates.sql): they change only with cf_rating (the
monthly refresh) and the relation graph (nightly), so they are refreshed
after those jobs instead of recomputed by every process that reads them."""
from __future__ import annotations

import time

from .db import execute

VIEWS = ("cf_title_spread", "sequel_delta")


def refresh() -> dict[str, float]:
    """Refresh every view, CONCURRENTLY (readers keep the old rows meanwhile);
    the seconds each took."""
    out = {}
    for v in VIEWS:
        t = time.time()
        execute(f"REFRESH MATERIALIZED VIEW CONCURRENTLY {v}")
        out[v] = round(time.time() - t, 1)
    return out
