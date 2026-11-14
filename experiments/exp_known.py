"""A learned "seen already": which candidates a user knows although the list does not say so.

A list says what was logged, not what was seen. Two readings of "seen and
not on the list" are in the dump (experiments/exp_dump.py):

  hidden    the "inc" sets: the entries of the user's list the model was not
            shown, left in as candidates - a simulated gap, plenty of it
            (about half of a shortlist), missing at random
  bulk      the titles the user logged in bulk after the cutoff
            (recsys/backlog.py: no finish date, 20+ entries on one day) -
            a real gap, in about one user of eight

surfaces.known_already (config.known_penalty) guesses from popularity and
age alone. This fits a classifier for either reading on the training
queries (LightGBM, binary, on the ranker's own inputs) and reads it on the
held-out users:

  --auc     how well each score tells seen from not seen within a user's
            shortlist, and seen from honestly begun later (what a penalty
            must not hit)
  --arms    the served order with g standard deviations off per standard
            deviation of the score (within the shortlist), in both worlds:
            the benchmark's (std: hits must hold, the bulk-logged top-10
            slots should go) and the incomplete list's (inc: the share of
            the top 10 already seen)

  python -m experiments.exp_known --auc --arms
"""
from __future__ import annotations

import argparse

import numpy as np

from experiments import exp_objective as eo
from malrec.recsys import ltr

EXTRA = eo.TIME + eo.PLACE + eo.FINE            # what the dump has beyond the ranker's inputs
STRENGTHS = (0.3, 0.6, 1.0, 1.5)


def rule(d: eo.Dump) -> np.ndarray:
    """surfaces.known_already's steps: log10 steps inside the 300 most
    popular, from two years after release."""
    return np.maximum(0.0, np.log10(eo.WELL_KNOWN) - d.col("log_pop_rank")) * (d.col("age") >= 2)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_scores(tr: eo.Dump, label: str, names, evs: list[eo.Dump]) -> list[np.ndarray]:
    """A classifier for `label` among the training queries' shortlists, and
    its scores (log odds) for each of `evs`."""
    short = tr.col("key_rank") < ltr.SHORTLIST
    m = eo.fit(tr, names, (tr.col(label) > 0).astype(float), short, objective="binary")
    return [logit(eo.score(m, d, names)) for d in evs]


def aucs(d: eo.Dump, scores: dict[str, np.ndarray], target: str) -> None:
    """Per budget: each score's AUC for `target` among the shortlist, among
    the users with any; and for `target` against the titles honestly begun
    after the cutoff."""
    short = d.col("key_rank") < ltr.SHORTLIST
    tgt = d.col(target) > 0
    begun = (d.col("began") > 0) & (d.col("backlog") <= 0) & ~tgt
    print(f"\n-- AUC for '{target}' within the shortlist ({d.q[0]['set']}): "
          f"against every other candidate | against the titles honestly begun later")
    print("   " + f"{'score':<22}" + "".join(f"{f'{b} entries':>18}" for b in
                                             sorted({x["budget"] for x in d.q})))
    for name, s in scores.items():
        line = f"   {name:<22}"
        for b in sorted({x["budget"] for x in d.q}):
            all_, vs = [], []
            for k, x in enumerate(d.q):
                if x["budget"] != b:
                    continue
                a, e = d.span[k]
                sel = short[a:e]
                t = tgt[a:e][sel]
                if not t.any():
                    continue
                v = s[a:e][sel]
                x1 = eo.auc(v, t)
                if x1 is not None:
                    all_.append(x1)
                g = begun[a:e][sel]
                if g.any():
                    x2 = eo.auc(v[t | g], t[t | g])
                    if x2 is not None:
                        vs.append(x2)
            line += f"{np.mean(all_):>9.3f} |{np.mean(vs):>6.3f}" if all_ else f"{'':>18}"
        print(line + f"   ({len(all_)} users at the last)")


def zq(d: eo.Dump, s: np.ndarray) -> np.ndarray:
    """`s` standardised within each query's shortlist (0 outside it)."""
    out = np.zeros(len(s))
    short = d.col("key_rank") < ltr.SHORTLIST
    for a, e in d.span:
        sel = np.flatnonzero(short[a:e]) + a
        out[sel] = eo.z(s[sel])
    return out


def arms(d: eo.Dump, scores: dict[str, np.ndarray], groups=None) -> None:
    nq = len(d.q)
    out = {"base": [eo.order_of(d, k, d.col("ranker")) for k in range(nq)]}
    for g in (0.3, 0.6):
        out[f"rule {g:g}"] = [eo.order_of(d, k, d.col("ranker"), adjust=-g * rule(d))
                              for k in range(nq)]
    for name, s in scores.items():
        zs = zq(d, s)
        for g in STRENGTHS:
            out[f"{name} {g:g}"] = [eo.order_of(d, k, d.col("ranker"), adjust=-g * zs)
                                    for k in range(nq)]
    eo.table(d, out, "base", groups=groups)
    eo.table(d, out, "base", match=True, groups=groups)


def bulk_groups(d: eo.Dump) -> dict[str, list[int]]:
    """The budgets, and within each the users who log in bulk later (a list
    known to be incomplete) and the others."""
    any_bulk = [bool((d.col("backlog")[a:e] > 0).any()) for a, e in d.span]
    out = {}
    for b in sorted({x["budget"] for x in d.q}):
        ks = [k for k, x in enumerate(d.q) if x["budget"] == b]
        out[f"budget {b}"] = ks
        out[f"budget {b}, logs in bulk later"] = [k for k in ks if any_bulk[k]]
        out[f"budget {b}, the others"] = [k for k in ks if not any_bulk[k]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auc", action="store_true")
    ap.add_argument("--arms", action="store_true")
    ap.add_argument("--every", type=int, default=2, help="each N-th training user (memory)")
    ap.add_argument("--extra", action="store_true", help="also the dump's further columns")
    a = ap.parse_args()
    inc, std = eo.Dump("eval-inc"), eo.Dump("eval-std")
    names = eo.SERVED + (EXTRA if a.extra else ())
    tr = eo.Dump("train-inc", every=a.every)
    print(f"train-inc: {len(tr.q)} queries, {len(tr.F)} rows")
    seen_inc, seen_std = fit_scores(tr, "hidden", names, [inc, std])
    del tr
    tr = eo.Dump("train-std", every=a.every)
    print(f"train-std: {len(tr.q)} queries, {len(tr.F)} rows")
    bulk_inc, bulk_std = fit_scores(tr, "backlog", names, [inc, std])
    del tr
    sc_inc = {"popularity": -inc.col("log_pop_rank"), "rule (pop, age)": rule(inc),
              "learned order": inc.col("ranker"), "seen (hidden)": seen_inc, "bulk": bulk_inc}
    sc_std = {"popularity": -std.col("log_pop_rank"), "rule (pop, age)": rule(std),
              "learned order": std.col("ranker"), "seen (hidden)": seen_std, "bulk": bulk_std}
    if a.auc:
        aucs(inc, sc_inc, "hidden")
        aucs(inc, sc_inc, "backlog")
        aucs(std, sc_std, "backlog")
    if a.arms:
        learned = {"seen": seen_std, "bulk": bulk_std}
        print("\n######## the benchmark's world (std)")
        arms(std, learned, bulk_groups(std))
        print("\n######## the incomplete list (inc)")
        arms(inc, {"seen": seen_inc, "bulk": bulk_inc})


if __name__ == "__main__":
    main()
