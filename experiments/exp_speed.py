"""The training paths' outputs and timings, to compare two code trees bit for
bit (the speed work of 2026-11-15: a faster path must train the same rankers
and fit the same calibration, to the last bit).

Parts, each timed:
  cols   load_cf_columns and ltr.stacker_lists, hashed
  ltr    ltr.train_tabs for every enabled tab on the first --users stacker
         users (0: all, as `malrec ranker train` does): each ranker's
         LightGBM model text hashed, its meta but the seconds
  cal    service.fit_size_calibration on the first --cal-users stacker users
         (0: all, as a population fit does) at --sizes: the table as is
  pop    the population model's fits (not in the default parts): MF and
         kNN, list co-occurrence, EASE - their matrices hashed
  next   Up Next's training queries (next_order.model_queries) for the
         first --users stacker users (not in the default parts), hashed

Both trees should read one frozen catalogue (--frozen FILE, written on first
use): the worker rewrites titles all day, and a changed row changes a ranker.

Run under the tree to measure (the lab mounts this one at /work):
  docker compose --profile lab run --rm -T lab python -u -m experiments.exp_speed \\
      --out experiments/speed/new.json
an older tree, e.g. one exported to /opt/malrec-base:
  docker compose --profile lab run --rm -T -v /opt/malrec-base/src:/base/src:ro \\
      -e PYTHONPATH=/base/src:/work lab python -u -m experiments.exp_speed \\
      --out experiments/speed/base.json
then:  python -m experiments.exp_speed --compare base.json new.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time

import numpy as np


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def part_cols(out: dict, lists: bool = True):
    from malrec.recsys import ltr
    from malrec.recsys.service import load_cf_columns
    t = time.time()
    cols = load_cf_columns()
    out["t_cols"] = round(time.time() - t, 1)
    out["cols"] = {k: f"{sha(np.ascontiguousarray(v).tobytes())}:{v.dtype}:{len(v)}"
                   for k in ("user", "mal_id", "score", "at") if (v := getattr(cols, k)) is not None}
    if not lists:                    # the pop part alone: they would only take memory
        print(f"cols {out['t_cols']}s", flush=True)
        return cols, None
    t = time.time()
    found = ltr.stacker_lists(2400)
    out["t_lists"] = round(time.time() - t, 1)
    out["lists"] = sha(repr(sorted(found.items())).encode())
    print(f"cols {out['t_cols']}s, stacker lists {out['t_lists']}s", flush=True)
    return cols, found


FROZEN: dict = {}


def inputs(path: str | None) -> tuple:
    """(item store, derived ids, start dates): from `path` when given - the
    live catalogue changes while two trees are measured (the worker rewrites
    titles all day), so both read one frozen copy; written there on first use."""
    import os
    import pickle

    from malrec.db import query
    from malrec.recsys.items import ItemStore
    from malrec.recsys.service import item_store
    from malrec.surfaces import derived_ids, sequel_ids
    if not FROZEN and path and os.path.exists(path):
        with open(path, "rb") as f:
            FROZEN.update(pickle.load(f))
    if not FROZEN:
        st = item_store()
        FROZEN.update(rows=st.rows, vec_ids=st.vec_ids, vecs=st.vecs, vec_index=st.vec_index,
                      derived=derived_ids() | sequel_ids(),
                      started={r["mal_id"]: r["start_date"] for r in query(
                          "SELECT mal_id, start_date FROM anime WHERE start_date IS NOT NULL")})
        if path:
            with open(path, "wb") as f:
                pickle.dump(FROZEN, f)
    store = ItemStore(rows={m: dict(r) for m, r in FROZEN["rows"].items()},
                      vec_ids=FROZEN["vec_ids"], vecs=FROZEN["vecs"],
                      vec_index=FROZEN["vec_index"])
    return store, FROZEN["derived"], FROZEN["started"]


def part_ltr(out: dict, lists: dict, n: int, profile: str | None, frozen: str | None) -> None:
    from malrec.config import settings
    from malrec.recsys import ltr
    from malrec.recsys.service import active_global
    gm = active_global()
    store, derived, started = inputs(frozen)
    tabs = {s: (ltr.surface_pool(store, derived, s),
                ltr.safe_bets_pool(store, derived) if s == "discover" else None)
            for s in ltr.enabled_surfaces()}
    activity = ltr.sample_activity() if settings().ranker_time_features else None
    sub = {u: lists[u] for u in sorted(lists)[:n]} if n else lists
    # the training data each ranker is fitted on, hashed before LightGBM sees
    # it: LightGBM on several threads need not repeat a model to the bit, the
    # data it is given must
    data = out.setdefault("ltr_data", {})
    fit = ltr._fit_ranker

    def recorded(q, surface, *args, **kw):
        X, y = np.vstack(q.Xs), np.concatenate(q.ys)
        data[surface] = sha(np.ascontiguousarray(X).tobytes() + y.tobytes()
                            + np.asarray(q.groups, dtype=np.int64).tobytes()
                            + np.asarray(q.qusers, dtype=np.int64).tobytes())
        del X, y
        return fit(q, surface, *args, **kw)
    ltr._fit_ranker = recorded
    prof = None
    if profile:
        import cProfile
        prof = cProfile.Profile()
        prof.enable()
    t = time.time()
    res = ltr.train_tabs(gm.pop, gm.stacker, store, tabs, sub, started=started,
                         activity=activity, windows=ltr.train_windows(dt.datetime.now(dt.UTC)))
    out["t_ltr"] = round(time.time() - t, 1)
    if prof is not None:
        prof.disable()
        prof.dump_stats(profile)
    out["ltr_users"] = len(sub)
    out["ltr"] = {tab: {"model": sha(r.model_str.encode()),
                        "meta": {k: v for k, v in r.meta.items() if k != "seconds"}}
                  for tab, r in res.items()}
    print(f"ltr: {len(sub)} users {out['t_ltr']}s",
          {tab: r.meta["queries"] for tab, r in res.items()}, flush=True)


def part_cal(out: dict, cols, m: int, sizes: tuple[int, ...], frozen: str | None) -> None:
    from malrec.recsys.hybrid import unit_hash
    from malrec.recsys.service import active_global, fit_size_calibration
    gm = active_global()
    store, _, _ = inputs(frozen)
    users = sorted(set(cols.scored_users().tolist()))
    stack = [u for u in users if unit_hash("role", 0, u) < 0.15]
    stack = stack[:m] if m else stack
    data = cols.ratings(stack)
    t = time.time()
    table = fit_size_calibration(gm.pop, gm.stacker, store, {u: data[u] for u in stack},
                                 sizes=sizes)
    out["t_cal"] = round(time.time() - t, 1)
    out["cal_users"] = len(stack)
    out["cal"] = table
    print(f"cal: {len(stack)} users, sizes {sizes} {out['t_cal']}s", flush=True)


def part_pop(out: dict, cols, profile: str | None) -> None:
    """The population model's fits as fit_global runs them (MF and kNN, list
    co-occurrence, EASE), each timed, their matrices hashed."""
    from malrec.config import settings
    from malrec.recsys.cf import CFParams, PopulationModel
    from malrec.recsys.hybrid import unit_hash
    users = sorted(set(cols.scored_users().tolist()))
    pop_ids = [u for u in users if unit_hash("role", 0, u) >= 0.15]
    in_pop = np.isin(cols.user, np.array(pop_ids))
    rated = in_pop & (cols.score > 0)
    prof = None
    if profile:
        import cProfile
        prof = cProfile.Profile()
        prof.enable()
    t = time.time()
    pop = PopulationModel(CFParams()).fit(cols.user[rated].astype(np.int64),
                                          cols.mal_id[rated].astype(np.int64),
                                          cols.score[rated].astype(np.float64))
    out["t_pop_fit"] = round(time.time() - t, 1)
    ou, oi = cols.user[in_pop].astype(np.int64), cols.mal_id[in_pop].astype(np.int64)
    t = time.time()
    pop.fit_occurrence(ou, oi)
    out["t_pop_occ"] = round(time.time() - t, 1)
    t = time.time()
    if settings().relevance_ease:
        pop.fit_ease(ou, oi)
    out["t_pop_ease"] = round(time.time() - t, 1)
    if prof is not None:
        prof.disable()
        prof.dump_stats(profile)

    def h(m) -> str:
        import scipy.sparse as sp
        if m is None:
            return "-"
        if sp.issparse(m):
            m = m.tocsr()
            return sha(m.data.tobytes() + m.indices.tobytes() + m.indptr.tobytes())
        return sha(np.ascontiguousarray(m).tobytes())
    out["pop"] = {k: h(getattr(pop, k, None)) for k in ("V", "bias", "sim", "occ", "ease")}
    print(f"pop: fit {out['t_pop_fit']}s, co-occurrence {out['t_pop_occ']}s,"
          f" EASE {out['t_pop_ease']}s", flush=True)


def part_next(out: dict, lists: dict, n: int) -> None:
    """Up Next's training queries (next_order.model_queries) for the first
    --users stacker users, hashed."""
    from malrec.recsys import next_order
    from malrec.recsys.service import active_global
    sub = {u: lists[u] for u in sorted(lists)[:n]} if n else lists
    # one moment for every run (today's start, UTC): the training windows
    # move with the clock, and two runs minutes apart would cut lists apart
    end = dt.datetime.now(dt.UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    t = time.time()
    Xs, ys, us = next_order.model_queries(active_global(), sub, end)
    out["t_next"] = round(time.time() - t, 1)
    out["next"] = sha(b"".join(np.ascontiguousarray(x).tobytes() for x in Xs)
                      + b"".join(np.asarray(y, dtype=np.int64).tobytes() for y in ys)
                      + np.asarray(us, dtype=np.int64).tobytes())
    out["next_queries"] = len(ys)
    print(f"next: {len(sub)} users, {len(ys)} queries {out['t_next']}s", flush=True)


def compare(a_path: str, b_path: str) -> int:
    with open(a_path) as fa, open(b_path) as fb:
        a, b = json.load(fa), json.load(fb)
    bad = 0
    for k in sorted(set(a) | set(b)):
        if k.startswith("t_"):
            continue
        same = a.get(k) == b.get(k)
        bad += not same
        print(f"  {'same' if same else 'DIFFERENT':10s} {k}")
        if not same and isinstance(a.get(k), dict) and isinstance(b.get(k), dict):
            for kk in sorted(set(a[k]) | set(b[k])):
                if a[k].get(kk) != b[k].get(kk):
                    print(f"      {kk}: {str(a[k].get(kk))[:150]}\n   vs {str(b[k].get(kk))[:150]}")
    print("  seconds:")
    for k in sorted(x for x in set(a) | set(b) if x.startswith("t_")):
        ta, tb = a.get(k), b.get(k)
        f = f"  x{ta / tb:.2f}" if ta and tb else ""
        print(f"    {k[2:]:6s} {ta!s:>8} -> {tb!s:>8}{f}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--parts", default="cols,ltr,cal")
    ap.add_argument("--users", type=int, default=120)
    ap.add_argument("--cal-users", type=int, default=300)
    ap.add_argument("--sizes", default="10,60,400")
    ap.add_argument("--profile", help="cProfile stats of the ltr part to this file")
    ap.add_argument("--profile-pop", help="cProfile stats of the pop part to this file")
    ap.add_argument("--frozen", help="the catalogue to read (written on first use)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    import malrec
    from malrec.recsys import ltr
    parts = set(a.parts.split(","))
    from malrec.db import scalar
    out: dict = {"code": malrec.__file__, "parts": sorted(parts),
                 "global_model": scalar("SELECT id FROM global_model WHERE active")}
    print("malrec from", malrec.__file__, flush=True)
    cols = lists = None
    if parts & {"cols", "cal", "pop"}:
        cols, lists = part_cols(out, lists=bool(parts & {"cols", "ltr", "cal", "next"}))
    if "ltr" in parts:
        part_ltr(out, lists if lists is not None else ltr.stacker_lists(2400), a.users,
                 a.profile, a.frozen)
    if "cal" in parts:
        part_cal(out, cols, a.cal_users, tuple(int(s) for s in a.sizes.split(",")), a.frozen)
    if "pop" in parts:
        part_pop(out, cols, a.profile_pop)
    if "next" in parts:
        part_next(out, lists if lists is not None else ltr.stacker_lists(2400), a.users)
    out.pop("code")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
