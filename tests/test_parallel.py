"""recsys/parallel.py: the per-user loops on forked processes give what the
serial loop gives, in its order, and a worker never uses the parent's
database connections."""
from __future__ import annotations

import os

import pytest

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


def test_the_population_model_is_the_same_on_forked_processes(monkeypatch):
    """cf: the similarity blocks and the ALS sweeps on workers give the
    matrices the single process does, to the bit."""
    import numpy as np

    from malrec.config import settings
    from malrec.recsys import cf
    rng = np.random.default_rng(4)
    # 4,400 titles: nine similarity blocks of 512, enough to fork for
    u = rng.integers(0, 1500, 90_000)
    i = rng.integers(0, 4400, 90_000)
    keep = np.unique(np.column_stack([u, i]), axis=0, return_index=True)[1]
    u, i = u[keep], i[keep]
    s = rng.integers(1, 11, len(u)).astype(np.float64)
    monkeypatch.setattr(cf, "ALS_SPAN", 128)          # spans enough to fork for

    def fit(workers):
        monkeypatch.setattr(settings(), "train_workers", workers)
        m = cf.PopulationModel(cf.CFParams(mf_iters=3)).fit(u, i, s)
        return m.fit_occurrence(u, i)
    one, four = fit(1), fit(4)
    assert np.array_equal(one.V, four.V)
    for a, b in ((one.sim, four.sim), (one.occ, four.occ)):
        assert a is not None and b is not None
        assert np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
        assert np.array_equal(a.data.view(np.uint64), b.data.view(np.uint64))


def test_a_step_apart_leaves_nothing_behind_but_its_result():
    """Its memory ends with it, and what goes wrong in it is not lost."""
    import os
    assert parallel.apart(os.getpid) != os.getpid()
    assert parallel.apart(sorted, {3, 1, 2}, reverse=True) == [3, 2, 1]
    with pytest.raises(ValueError, match="invalid literal"):
        parallel.apart(int, "x")
