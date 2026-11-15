"""The per-user loops of training fanned out over processes.

Learning the rankers (ltr.train_tabs) and the display calibration
(service.fit_size_calibration) fit one user model after another, each
independent of the others: a pure-Python and numpy workload that one core
runs at a time. `run` hands the users to config.train_workers forked
processes, which inherit the population model and the item store without a
copy, and returns the results in the order given - every random draw stays
with the caller, so the outcome is the one the serial loop produces, to the
bit (experiments/exp_speed.py).

A worker runs BLAS single-threaded (the processes are the parallelism) and
never touches the parent's database connections: it gets a pool of its own
should it need one, and ends without closing anything it inherited. Nothing
that predicts with a learned order (LightGBM) belongs here: OpenMP in a
process forked after its parent used OpenMP can hang (the benchmark's
evaluation did, 2026-11-15).
"""
from __future__ import annotations

import gc
import multiprocessing as mp
import warnings
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

T = TypeVar("T")
R = TypeVar("R")

_state: dict[str, Any] = {}
_inherited: list = []           # the parent's pool, kept referenced and never closed


def _init() -> None:
    from threadpoolctl import threadpool_limits

    from .. import db
    threadpool_limits(1)
    _inherited.append(db._pool)
    db._pool = None


def _call(arg):
    fn, x = arg
    return fn(_state["value"], x)


def workers() -> int:
    from ..config import settings
    return max(1, int(settings().train_workers))


def run(fn: Callable[[Any, T], R], items: Sequence[T], state: Any,
        n: int | None = None) -> list[R]:
    """[fn(state, x) for x in items], on `n` (config.train_workers) forked
    processes when there are enough items; `fn` a module-level function."""
    n = workers() if n is None else n
    if n <= 1 or len(items) < 2 * n:
        return [fn(state, x) for x in items]
    _state["value"] = state
    # what the parent holds stays shared: the cyclic collector writes to every
    # object it scans, which would copy the parent's pages into each worker
    gc.freeze()
    try:
        ctx = mp.get_context("fork")
        with warnings.catch_warnings():
            # the parent has BLAS and connection-pool threads; the workers use
            # neither of theirs (see above)
            warnings.simplefilter("ignore", DeprecationWarning)
            with ctx.Pool(n, initializer=_init) as pool:
                return pool.map(_call, [(fn, x) for x in items],
                                chunksize=max(1, len(items) // (n * 16)))
    finally:
        gc.unfreeze()
        _state.clear()
