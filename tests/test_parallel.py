"""recsys/parallel.py: the per-user loops on forked processes give what the
serial loop gives, in its order, and a worker never uses the parent's
database connections."""
from __future__ import annotations

import os

from malrec.recsys import parallel


def _square(state, x):
    return state * x * x, os.getpid()


def test_run_is_the_serial_loop_in_its_order():
    items = list(range(64))
    serial = parallel.run(_square, items, 3, n=1)
    forked = parallel.run(_square, items, 3, n=4)
    assert [v for v, _ in forked] == [v for v, _ in serial] == [3 * x * x for x in items]
    assert {p for _, p in serial} == {os.getpid()}
    assert os.getpid() not in {p for _, p in forked}


def test_few_items_stay_in_the_process():
    assert {p for _, p in parallel.run(_square, [1, 2, 3], 1, n=4)} == {os.getpid()}


def _pool_seen(state, x):
    from malrec import db
    return db._pool is None


def test_a_worker_never_touches_the_parents_pool(monkeypatch):
    from malrec import db
    sentinel = object()
    monkeypatch.setattr(db, "_pool", sentinel)
    assert all(parallel.run(_pool_seen, list(range(16)), None, n=2))
    assert db._pool is sentinel
