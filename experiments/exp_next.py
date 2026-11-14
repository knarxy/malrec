"""A next-watch model: from the list as it stood to what was added next.

The population model's relevance signals (co-occurrence, EASE) say which
titles share lists, whenever they were added. The question a list is built
for is another: what does someone with this list start in the coming
months? This fits that directly, as EASE's closed form with a time split:

    B = (Xp' Xp + lam I)^-1 Xp' Xf

over the fit users at WINDOWS moments before the cutoff - Xp a user's list
before the moment (every entry, weighted RECENT for the half year before
it; a constant column carries what everyone is starting just then), Xf what
they began in the half year after it (not merely planned, not logged in
bulk: recsys/backlog.py), or what of it they liked. A user's score for a
title is their list's row times B. Nothing after the cutoff is read.

Writes the scores beside the dump's files (xn-<file>: next_begun,
next_liked), for experiments/exp_objective.py. The fit holds two dense
matrices of SOURCES^2 and SOURCES x targets floats (about 0.5 GB at 8,000).

  python -m experiments.exp_next [--sources 8000] [--lam 300] [--only eval-std]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time

import numpy as np
import scipy.sparse as sp

from experiments import bench
from experiments.exp_dump_extra import DUMP, eval_lists, light, train_lists
from malrec.recsys import backlog as bl

WINDOWS = 3                # moments, half a year apart, the last one a half year before the cutoff
DAYS = 182
RECENT = 2.0               # weight of an entry of the half year before the moment (others 1)
MIN_PAST = 5
XCOLS = ("next_begun", "next_liked")
PTW = bench.STATUS.index("plan_to_watch")


def row_of(entries: list[dict], at: dt.datetime, col: dict[int, int]) -> tuple[list[int], list[float]]:
    """A list's entries before `at` as a weighted row over the source titles."""
    lo = at - dt.timedelta(days=DAYS)
    cols, vals = [], []
    for e in entries:
        if e["at"] < at and e["mal_id"] in col:
            cols.append(col[e["mal_id"]])
            vals.append(RECENT if e["at"] >= lo else 1.0)
    return cols, vals


def fit(past, users, cutoff: dt.datetime, targets: list[int], n_sources: int, lam: float):
    """(B for 'begun', B for 'liked', source index); the last row of each B
    is the constant column's."""
    t0 = time.time()
    idx = np.concatenate([np.arange(*past._span[u]) for u in users if u in past._span])
    n = np.bincount(past.mal_id[idx].astype(np.int64))
    sources = np.argsort(-n, kind="stable")[:n_sources]
    sources = [int(m) for m in sources if n[m] >= 50]
    col = {m: k for k, m in enumerate(sources)}
    tcol = {m: k for k, m in enumerate(targets)}
    const = len(sources)
    moments = [cutoff - dt.timedelta(days=DAYS * k) for k in range(1, WINDOWS + 1)]
    pr, pc, pv, fr, fc, lr, lc = [], [], [], [], [], [], []
    row = 0
    for u in users:
        es = past[u]
        if len(es) < MIN_PAST:
            continue
        logged = bl.backlog(es, bl.BACKLOG_DAY)
        scores = [e["score"] for e in es if e["score"] > 0]
        ok = max(float(np.mean(scores)), 7.0) if scores else 7.0
        for w0 in moments:
            w1 = w0 + dt.timedelta(days=DAYS)
            nxt = [e for e in es if w0 <= e["at"] < w1 and e["status"] != "plan_to_watch"
                   and e["mal_id"] not in logged]
            if not nxt:
                continue
            cols, vals = row_of(es, w0, col)
            if len(cols) < MIN_PAST:
                continue
            pr += [row] * (len(cols) + 1)
            pc += cols + [const]
            pv += vals + [1.0]
            for e in nxt:
                k = tcol.get(e["mal_id"])
                if k is not None:
                    fr.append(row)
                    fc.append(k)
                    if e["score"] >= ok:
                        lr.append(row)
                        lc.append(k)
            row += 1
    shape = (row, const + 1)
    Xp = sp.csr_matrix((np.array(pv, dtype=np.float32), (pr, pc)), shape=shape)
    Xf = sp.csr_matrix((np.ones(len(fr), dtype=np.float32), (fr, fc)), shape=(row, len(targets)))
    Xl = sp.csr_matrix((np.ones(len(lr), dtype=np.float32), (lr, lc)), shape=(row, len(targets)))
    print(f"next-watch model: {row} lists at {WINDOWS} moments, {len(sources)} source titles, "
          f"{len(targets)} targets, {Xf.nnz} begun / {Xl.nnz} liked [{time.time() - t0:.0f}s]",
          flush=True)
    G = np.asarray((Xp.T @ Xp).todense(), dtype=np.float32)
    G[np.diag_indices_from(G)] += lam
    from scipy.linalg import cho_factor, cho_solve
    cf = cho_factor(G, overwrite_a=True, check_finite=False)
    out = []
    for Xt in (Xf, Xl):
        C = np.asarray((Xp.T @ Xt).todense(), dtype=np.float32)
        out.append(cho_solve(cf, C, overwrite_b=True, check_finite=False))
    print(f"  solved [{time.time() - t0:.0f}s]", flush=True)
    return out[0], out[1], col


def scores(seen: list[dict], at: dt.datetime, col: dict[int, int], B: np.ndarray,
           tk: np.ndarray) -> np.ndarray:
    """A list's score for the targets `tk` (columns of B; -1: not a target)."""
    cols, vals = row_of(seen, at, col)
    x = np.zeros(B.shape[0], dtype=np.float32)
    x[cols] = vals
    x[-1] = 1.0
    s = x @ B
    return np.where(tk >= 0, s[np.maximum(tk, 0)], np.nan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=int, default=8000)
    ap.add_argument("--lam", type=float, default=300.0)
    ap.add_argument("--only", default="eval", help="a set's name (eval-std, ...)")
    a = ap.parse_args()
    t0 = time.time()
    entries, past, _store, cutoff, A, B_users, C = light()
    files = sorted(p for p in DUMP.glob("*.npz") if not p.name.startswith("x")
                   and p.name.startswith(a.only))
    targets: set[int] = set()
    for p in files:
        z = np.load(p)
        cols = [str(x) for x in z["cols"]]
        targets |= set(z["F"][:, cols.index("mal_id")].astype(np.int64).tolist())
    targets_l = sorted(targets)
    tcol = {m: k for k, m in enumerate(targets_l)}
    Bb, Bl, col = fit(past, A, cutoff, targets_l, a.sources, a.lam)
    by_set: dict[str, list] = {}
    for p in files:
        by_set.setdefault(p.name.rsplit("-", 1)[0], []).append(p)
    for tag, paths in by_set.items():
        qs = {p: json.loads(str(np.load(p)["q"])) for p in paths}
        wanted = {(x["user"], x["budget"]): None for q in qs.values() for x in q}
        whole = tag.endswith("-full")
        if tag.startswith("eval"):
            lists = {k: (v, cutoff) for k, v in
                     eval_lists(entries, cutoff, C, wanted, whole).items()}
        else:
            lists = train_lists(past, B_users, wanted, whole)
        for p in paths:
            z = np.load(p)
            cols = [str(x) for x in z["cols"]]
            ids = z["F"][:, cols.index("mal_id")].astype(np.int64)
            tk = np.array([tcol.get(int(m), -1) for m in ids])
            X = np.zeros((len(ids), len(XCOLS)), dtype=np.float32)
            a0 = 0
            for x in qs[p]:
                seen, at = lists[(x["user"], x["budget"])]
                sl = slice(a0, a0 + x["rows"])
                X[sl, 0] = scores(seen, at, col, Bb, tk[sl])
                X[sl, 1] = scores(seen, at, col, Bl, tk[sl])
                a0 += x["rows"]
            np.savez_compressed(p.with_name("xn-" + p.name), X=X, cols=np.array(XCOLS))
            print(f"  {p.name}: {len(qs[p])} queries [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
