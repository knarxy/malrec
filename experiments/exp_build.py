"""Every app account's list rebuild on the simulation copy, before and after
a change, compared - as the worker builds after a sync (invalidate_scorer +
build_all in a warm process, the attribute groups not kept).

    # on the copy (make sim-up), the code to test synced, worker threads:
    docker compose --profile lab run --rm -T -e TRAIN_WORKERS=1 \\
        -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e MKL_NUM_THREADS=2 lab sh -c \\
        'DATABASE_URL="${DATABASE_URL%/*}/malrec_sim" python -m experiments.exp_build \\
         --out experiments/speed/build_new.json'
    # the code before: its src exported (git archive) under experiments/, first
    # on PYTHONPATH (-e PYTHONPATH=/work/experiments/speed/old/src:/work)
    python experiments/exp_build.py --compare build_old.json build_new.json

Each run records per account and tab what build_surface returned (float64
reprs, reasons) and what it stored (recommendation, rec_candidate), and the
warm build's time. The clock is frozen, or two runs minutes apart weigh
every rating differently in the last bits: SQL's now() (recency_weight, the
lists' fallbacks) from a schema `frozen` put ahead of pg_catalog on the
search path - created in the copy only - and Python's in recsys/service.py.
--compare: the same titles in the same order? the same reasons? the stored
lists? the largest difference of every number. The copy only: it writes
lists and impressions.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import time
import types

FIXED = _dt.datetime(2026, 11, 16, 12, 0, tzinfo=_dt.UTC)
FIELDS = ["mal_id", "predicted", "final", "shown", "novelty", "relevance_z", "personal_share",
          "reasons"]
REC = """SELECT surface, rank, mal_id, predicted_score, final_score, novelty, reasons::text
           FROM recommendation WHERE user_id = %s ORDER BY surface, rank"""
CAND = """SELECT surface, base_rank, mal_id, franchise_id, predicted, relevance_z,
                 personal_share, novelty, reasons::text, novelty_scale, build_limit, shown,
                 bonus, pop_bonus, risk
            FROM rec_candidate WHERE user_id = %s ORDER BY surface, base_rank, mal_id"""


def _h(x) -> str:
    return hashlib.sha256(repr(x).encode()).hexdigest()[:16]


def _freeze_clock() -> None:
    import psycopg
    url = os.environ["DATABASE_URL"]
    with psycopg.connect(url, autocommit=True) as c:
        c.execute("CREATE SCHEMA IF NOT EXISTS frozen")
        c.execute("CREATE OR REPLACE FUNCTION frozen.now() RETURNS timestamptz"
                  f" AS $$ SELECT '{FIXED.isoformat()}'::timestamptz $$ LANGUAGE sql STABLE")
    os.environ["DATABASE_URL"] = url + "?options=-csearch_path%3Dfrozen%2Cpg_catalog%2Cpublic"

    class Frozen(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return FIXED if tz is not None else FIXED.replace(tzinfo=None)

    from malrec.recsys import service
    shim = types.ModuleType("datetime_frozen")
    shim.__dict__.update(_dt.__dict__)
    shim.datetime = Frozen
    service.dt = shim


def run(out: str) -> None:
    if not os.environ["DATABASE_URL"].endswith("/malrec_sim"):
        raise SystemExit("the simulation copy only (DATABASE_URL .../malrec_sim)")
    _freeze_clock()
    import malrec
    from malrec import surfaces, taste
    from malrec.db import query, scalar
    from malrec.model import invalidate_scorer
    print("malrec from", malrec.__file__, "| now():", scalar("SELECT now()"), flush=True)

    returned: dict[str, list] = {}
    build = surfaces.build_surface

    def capture(user_id, surface, *a, **k):
        cands = build(user_id, surface, *a, **k)
        returned[surface] = [(c.mal_id, repr(c.predicted), repr(c.final), repr(c.shown),
                              repr(c.novelty), repr(c.relevance_z), repr(c.personal_share),
                              json.dumps(c.reasons, sort_keys=True, default=str)) for c in cands]
        return cands
    surfaces.build_surface = capture

    users = [r["id"] for r in query(
        "SELECT u.id FROM app_user u WHERE EXISTS"
        " (SELECT 1 FROM list_entry le WHERE le.user_id = u.id) ORDER BY u.id")]
    res = {}
    for uid in users:
        n = scalar("SELECT count(*) FROM list_entry WHERE user_id = %s", (uid,))
        secs = []
        for _ in range(2):                  # the first in a process loads everything
            returned.clear()
            invalidate_scorer(uid)
            taste._groups_cache.clear()
            t = time.perf_counter()
            surfaces.build_all(uid, limit=60)
            secs.append(time.perf_counter() - t)
        rec, cand = query(REC, (uid,)), query(CAND, (uid,))
        res[str(uid)] = {
            "n": n, "secs": secs, "full": dict(returned),
            "rec": {s: _h([r for r in rec if r["surface"] == s]) for s in {r["surface"] for r in rec}},
            "cand": {s: _h([r for r in cand if r["surface"] == s])
                     for s in {r["surface"] for r in cand}},
        }
        print(f"user {uid:5d} ({n:4d} entries): warm {secs[1]:6.2f} s", flush=True)
    with open(out, "w") as f:
        json.dump(res, f)


def _load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def compare(path_a: str, path_b: str) -> None:
    a, b = _load(path_a), _load(path_b)
    nums = FIELDS[1:7]
    worst = dict.fromkeys(nums, 0.0)
    order, reasons, stored, bits = [], [], [], 0
    ta = tb = 0.0
    for u, x in a.items():
        y = b[u]
        ta, tb = ta + x["secs"][1], tb + y["secs"][1]
        stored += [f"{u}:{p}:{s}" for p in ("rec", "cand") for s in set(x[p]) | set(y[p])
                   if x[p].get(s) != y[p].get(s)]
        for s, p in x["full"].items():
            q = y["full"].get(s, [])
            bits += p != q
            if [r[0] for r in p] != [r[0] for r in q]:
                order.append(f"{u}:{s}")
                continue
            for r1, r2 in zip(p, q):
                if r1[7] != r2[7]:
                    reasons.append(f"{u}:{s}:{r1[0]}")
                for k, f in enumerate(FIELDS):
                    if f in nums and r1[k] != "None" and r2[k] != "None":
                        worst[f] = max(worst[f], abs(float(r1[k]) - float(r2[k])))
        print(f"user {u:>5} ({x['n']:4d}): {x['secs'][1]:6.2f} -> {y['secs'][1]:6.2f} s")
    print(f"all accounts: {ta:.1f} -> {tb:.1f} s")
    print("tabs not the same to the bit:", bits)
    print("titles or order differ:", order or "none")
    print("reasons differ:", reasons[:10] or "none")
    print("stored lists differ:", stored[:10] or "none")
    print("largest differences:", {f: f"{v:.1e}" for f, v in worst.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", help="run the builds, write the record here")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two records")
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.out:
        run(args.out)
    else:
        ap.error("--out or --compare")
