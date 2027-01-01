"""The per-user loops of training fanned out over processes.

Learning the rankers (ltr.train_tabs) and the display calibration
(service.fit_size_calibration) fit one user model after another, each
independent of the others: a pure-Python and numpy workload that one core
runs at a time. `run` hands the users to config.train_workers forked
processes, which inherit the population model and the item store without a
copy, and returns the results in the order given - every random draw stays
with the caller, so the outcome is the one the serial loop produces, to the
bit (experiments/exp_speed.py).

A worker runs BLAS single-threaded (the processes are the parallelism; and
the serial loop too, so the numbers do not depend on the count) and
never touches the parent's database connections: it gets a pool of its own
should it need one, and ends without closing anything it inherited. OpenMP
in a process forked after its parent used OpenMP can hang (the benchmark's
evaluation did, 2026-11-15): the learned orders predict on one thread
(OrderRanker.predict, NextOrder.score), and a task running past WATCHDOG
seconds has its stack written to stderr.
"""
from __future__ import annotations

import gc
import logging
import multiprocessing as mp
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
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


# a task running this long has its stack written to stderr (and again every
# as long): a hang shows where it is instead of only that the run stopped
WATCHDOG = 900.0


def _call(arg):
    import faulthandler
    fn, x = arg
    faulthandler.dump_traceback_later(WATCHDOG, repeat=True)
    try:
        return fn(_state["value"], x)
    finally:
        faulthandler.cancel_dump_traceback_later()


def workers() -> int:
    from ..config import settings
    return max(1, int(settings().train_workers))


def _log_as(level: int) -> None:
    logging.basicConfig(level=level, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")


def apart(fn: Callable[..., R], *args, **kwargs) -> R:
    """fn(...) in a fresh process, which ends with it: what it held is given
    back, and no OpenMP team stays behind (above). The monthly run's steps
    each hold gigabytes; the two trainings of learned orders, one after the
    other in one process, ran into the lab container's 5 GB (2027-01-01)."""
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn"), initializer=_log_as,
                             initargs=(logging.getLogger().level,)) as own:
        return own.submit(fn, *args, **kwargs).result()


def run(fn: Callable[[Any, T], R], items: Sequence[T], state: Any,
        n: int | None = None) -> list[R]:
    """[fn(state, x) for x in items], on `n` (config.train_workers) forked
    processes when there are enough items; `fn` a module-level function."""
    n = workers() if n is None else n
    if n <= 1 or len(items) < 2 * n:
        # BLAS on one thread here too: on several, OpenBLAS splits a large
        # product differently and the last bit can move (the benchmark's
        # error on 400-entry lists, 2026-11-16) - one thread, the same
        # numbers on any number of workers
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):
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
