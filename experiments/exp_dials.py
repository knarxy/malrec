"""The discovery dial, Discover's and Hidden Gems' learned orders, on the benchmark.

Discover is to find what a user would like but not come across on their
own; its order mixes the hand key with a learned order (weight 0.75) that
learns from what people watched next - popular and new titles - and a
novelty bonus that pushes the other way. This measures each tab's response
to the two, on the same users, scorer and pool, in one pass:

  disc nov<x>    Discover with novelty weight x (shipped 1.0), learned order 0.75
  disc w<y>      Discover with learned-order weight y (0 = the hand key alone)
  disc ips<p>    with --ips p: a Discover ranker trained on labels weighted by
                 (propensity / median) ** -p (ltr.inverse_propensity, clipped),
                 so it learns what is liked more than what is watched
  gems nov<x>    Hidden Gems with novelty weight x (shipped 2.2)
  gems w<y>      Hidden Gems with learned-order weight y
  sb w<y>        Safe Bets with learned-order weight y (shipped 0.5)
  sb nomix       Safe Bets without the long-memory mix
  sb dis w<y>    with --dislike g: Safe Bets' ranker trained with a title rated
                 more than a point under the user's mean below one never rated
                 (grades 0 / 1 / 2 / 3, gains 0 / g / 1+g / 3+g), at weight y
  sb/disc expo<g>  g points off the key for a title the user has surely come
                 across and let pass (exposure(): popular, out for years, a
                 list kept for years)

Metrics as exp_core (r50, ips50, hit10, bad10, like50, tail50, pop20), each
arm paired against the tab as shipped.

  python -m experiments.exp_dials [--users 150] [--ips 0.5]
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import pickle
import time

import numpy as np

from experiments import bench
from experiments.exp_core import metrics, table
from malrec import rank
from malrec.recsys import ltr, popularity
from malrec.recsys import pool as discovery_pool
from malrec.recsys.hybrid import split_user
from malrec.surfaces import SPECS

CFG = bench.CFG
DISC_NOV = (0.0, 0.5, 2.0, 3.0)
DISC_W = (0.0, 0.5, 1.0)
GEMS_NOV = (0.0, 1.0, 4.0)
GEMS_W = (0.0, 0.75)
SB_W = (0.0, 0.75, 1.0)
EXPO = (0.3, 0.6, 1.0)


def train_dislike(pop, stacker, store, pool, users, gain: float) -> ltr.OrderRanker:
    """Safe Bets' ranker with a title the user went on to rate more than a
    point under their mean ranked below one they did not rate at all: grades
    0 (disliked) / 1 (no rating, or in between) / 2 (liked) / 3 (loved), with
    gains 0 / `gain` / 1 + gain / 3 + gain - the shipped labels count a
    title watched and hated the same as one never watched."""
    def labels(sid, test, mean, ipw=None):
        hi, ok, bad = max(mean + 1.5, 9.0), max(mean, 7.0), mean - 1.0
        out = []
        for m in sid:
            sc = test.get(m)
            out.append(1 if sc is None else 3 if sc >= hi else 2 if sc >= ok
                       else 0 if sc < bad else 1)
        return np.array(out, dtype=np.int32)
    real_labels, real_lgbm = ltr._labels, dict(ltr.LGBM)
    ltr._labels = labels
    ltr.LGBM["label_gain"] = [0.0, gain, 1.0 + gain, 3.0 + gain]
    try:
        return ltr.train(pop, stacker, store, pool, users, surface="safe_bets")
    finally:
        ltr._labels = real_labels
        ltr.LGBM.clear()
        ltr.LGBM.update(real_lgbm)


def main(max_eval: int, ips: float | None, dislike: float | None = None) -> None:
    t0 = time.time()
    bench.LIVE = pickle.loads(bench.FROZEN.read_bytes()) if bench.FROZEN.exists() else {}
    entries, static = bench.load_snapshot()
    store, derived = static["store"], static["derived"]
    bench.GROUPS = bench.groupings(store)
    bench.SNAP_DAY = dt.datetime.fromisoformat(static["created"]).date()
    bench.popularity_columns(store, bench.SNAP_DAY)
    rng = np.random.default_rng(bench.SEED)
    users = entries.users_with_scored(15)
    rng.shuffle(users)
    nA, nB = int(len(users) * 0.72), int(len(users) * 0.13)
    A, B, C = users[:nA], users[nA:nA + nB], users[nA + nB:]
    (pop, stacker), how = bench.population(entries, store, A, B)
    pool_all = bench.eligible(store, derived)
    gems_all = bench.eligible(store, derived, SPECS["hidden_gems"].min_scorers)
    rel = bench.frozen("relations", lambda: discovery_pool.relations(
        {m for m, r in store.rows.items() if r.get("format_class") == "main"},
        set(pool_all) | set(gems_all)))
    sequels = set(rel.chain)
    retells: dict[int, set[int]] = {}
    for src, dst in bench.frozen("retellings", bench.retellings):
        retells.setdefault(dst, set()).add(src)
    _, ma, _ = entries.columns(A)
    bench.PROP = (np.bincount(ma.astype(np.int64)) + 1.0) / (len(A) + 2.0)
    bench.RANKERS.clear()
    pools = {"safe_bets": (pool_all, None), "discover": (pool_all, pool_all),
             "hidden_gems": ([m for m in gems_all if bench.gem(store.rows[m])], None)}
    for tab in ltr.SURFACES:
        bench.RANKERS[tab], rhow = bench.order_ranker(entries, store, pop, stacker, B,
                                                      pools[tab][0], tab, pools[tab][1])
        how += f", {tab} order {rhow}"
    ips_ranker = None
    if ips:
        saved = CFG.order_ranker_ips
        CFG.order_ranker_ips = ips
        try:
            ips_ranker, rhow = bench.order_ranker(entries, store, pop, stacker, B, pool_all,
                                                  "discover", pool_all)
        finally:
            CFG.order_ranker_ips = saved
        how += f", discover ips {ips} order {rhow}"
    dislike_ranker = None
    if dislike:
        path = bench.DATA / f"ltr-dislike-{bench.code_hash()}-{dislike:g}.pkl"
        if path.exists():
            dislike_ranker = ltr.OrderRanker.loads(path.read_bytes())
        else:
            dislike_ranker = train_dislike(pop, stacker, store, pool_all,
                                           {u: entries[u] for u in B}, dislike)
            path.write_bytes(dislike_ranker.dumps())
        print(f"dislike ranker: {dislike_ranker.meta}", flush=True)
    print(f"setup: {how} [{time.time() - t0:.0f}s]", flush=True)

    def genres(ids):
        return {g for m in ids for g in ((store.rows.get(m) or {}).get("mal_genres") or [])}

    def exposure(hist, cutoff, ids: list[int]) -> dict[int, float]:
        """0-1 per title: how surely the user has come across it and let it
        pass - popular (full at popularity #100, none from #1,000), out for
        a while (none in its first year, full from four), and a list kept for
        years (none under a year of dated entries, full from three)."""
        dates = [e["at"] for e in hist if e.get("at") is not None]
        if not dates:
            return {}
        span = (cutoff - min(dates)).days / 365.25
        u = float(np.clip((span - 1.0) / 2.0, 0.0, 1.0))
        if u <= 0:
            return {}
        out = {}
        for m in ids:
            r = store.rows.get(m) or {}
            y, p = r.get("season_year"), r.get("mal_popularity") or 99999
            if y is None:
                continue
            age = float(np.clip((cutoff.year - y - 1.0) / 3.0, 0.0, 1.0))
            fame = float(np.clip(3.0 - np.log10(max(p, 1)), 0.0, 1.0))
            if age * fame > 0:
                out[m] = u * age * fame
        return out

    def relist(pool, surface: str, nov: float, profile, ages) -> list[int]:
        spec = SPECS[surface]
        top = rank.rerank(pool, nov, spec.diversity_weight, bench.LIMIT, considered=[],
                          profile=profile, ages=ages)
        return [c.mal_id for c in top]

    def lists_for(seen, cutoff, listed, full_hist, liked, disliked, watched, cal) -> dict | None:
        sc, im, li = bench.examples(seen, cutoff)
        if len(sc) < 5:
            return None
        fam = genres(e["mal_id"] for e in seen)
        scorer = bench.make_scorer(pop, stacker, store, sc, im, li, cal)
        long_model = None
        if CFG.safe_bets_memory_mix > 0:
            sc2, im2, li2 = ltr.history_examples(seen, cutoff, float("inf"))
            long_model = bench.make_scorer(pop, stacker, store, sc2, im2, li2, cal)
        started = {e["mal_id"] for e in full_hist if e["status"] != "plan_to_watch"}
        skip = (listed | rel.exclusions(full_hist) | sequels
                | {x for m in started for x in retells.get(m, ())})
        rows = [bench.row_of(store, m) for m in pool_all if m not in skip]
        gems_rows = [bench.row_of(store, m) for m in gems_all if m not in skip]
        profile = bench.profile_of(li, store)
        ages = rank.age_mix(seen, bench.year_of(store), cutoff.year)
        tails = {x for x in liked if (store.rows[x].get("mal_popularity") or 99999)
                 > popularity.GEMS_FROM}
        out: dict[str, dict] = {}

        def add(name, top):
            out[name] = metrics(top, liked, disliked, watched, tails, store)

        sb_pool, sb = bench.ranked(scorer, rows, li, fam, store, history=seen,
                                   long_model=long_model, cutoff=cutoff)
        sb_top = [c.mal_id for c in sb]
        add("sb prod", sb_top)
        taken = set(sb_top)
        # known but passed over: popular, out for years, and the user has had
        # their list for years - every one of those they did not pick up says
        # a little "not for me" (exposure, Liang et al. 2016)
        expo = exposure(full_hist, cutoff, [c.mal_id for c in sb_pool])
        for g in EXPO:
            cands = [dataclasses.replace(c, bonus=c.bonus - g * expo.get(c.mal_id, 0.0))
                     for c in sb_pool]
            add(f"sb expo{g:g}", relist(cands, "safe_bets", SPECS["safe_bets"].novelty,
                                        profile, ages))
        # Safe Bets: the learned order's share, and without the long-memory mix
        for w in SB_W:
            saved = CFG.order_ranker_weight
            CFG.order_ranker_weight = w
            try:
                _, top = bench.ranked(scorer, rows, li, fam, store, history=seen,
                                      long_model=long_model, cutoff=cutoff)
            finally:
                CFG.order_ranker_weight = saved
            add(f"sb w{w:g}", [c.mal_id for c in top])
        _, top = bench.ranked(scorer, rows, li, fam, store, history=seen, cutoff=cutoff)
        add("sb nomix", [c.mal_id for c in top])
        if dislike_ranker is not None:
            real, saved = bench.RANKERS["safe_bets"], CFG.order_ranker_weight
            bench.RANKERS["safe_bets"] = dislike_ranker
            try:
                for w in (0.5, 1.0):
                    CFG.order_ranker_weight = w
                    _, top = bench.ranked(scorer, rows, li, fam, store, history=seen,
                                          long_model=long_model, cutoff=cutoff)
                    add(f"sb dis w{w:g}", [c.mal_id for c in top])
            finally:
                bench.RANKERS["safe_bets"], CFG.order_ranker_weight = real, saved
        # Discover: one scored pool per learned-order weight, novelty in the rerank
        for w in (CFG.discover_ranker_weight, *DISC_W):
            saved = CFG.discover_ranker_weight
            CFG.discover_ranker_weight = w
            try:
                pool, top = bench.ranked(scorer, rows, li, fam, store, "discover", taken=taken,
                                         history=seen, cutoff=cutoff)
            finally:
                CFG.discover_ranker_weight = saved
            if w == saved:
                add("disc prod", [c.mal_id for c in top])
                dexpo = exposure(full_hist, cutoff, [c.mal_id for c in pool])
                for g in EXPO:
                    cands = [dataclasses.replace(c, bonus=c.bonus - g * dexpo.get(c.mal_id, 0.0))
                             for c in pool]
                    add(f"disc expo{g:g}", relist(cands, "discover", SPECS["discover"].novelty,
                                                  profile, ages))
                for nov in DISC_NOV:
                    add(f"disc nov{nov:g}", relist(pool, "discover", nov, profile, ages))
            else:
                add(f"disc w{w:g}", [c.mal_id for c in top])
        if ips_ranker is not None:
            real = bench.RANKERS["discover"]
            bench.RANKERS["discover"] = ips_ranker
            try:
                _, top = bench.ranked(scorer, rows, li, fam, store, "discover", taken=taken,
                                      history=seen, cutoff=cutoff)
            finally:
                bench.RANKERS["discover"] = real
            add(f"disc ips{ips:g}", [c.mal_id for c in top])
        # Hidden Gems
        for w in (CFG.gems_ranker_weight, *GEMS_W):
            saved = CFG.gems_ranker_weight
            CFG.gems_ranker_weight = w
            try:
                pool, top = bench.ranked(scorer, gems_rows, li, fam, store, "hidden_gems",
                                         history=seen, cutoff=cutoff)
            finally:
                CFG.gems_ranker_weight = saved
            if w == saved:
                add("gems prod", [c.mal_id for c in top])
                for nov in GEMS_NOV:
                    add(f"gems nov{nov:g}", relist(pool, "hidden_gems", nov, profile, ages))
            else:
                add(f"gems w{w:g}", [c.mal_id for c in top])
        return out

    results: dict[str, dict[str, dict]] = {}
    for budget in bench.BUDGETS:
        per: dict[str, dict] = {}
        urng = np.random.default_rng(bench.SEED + budget)
        for u in C:
            if len(per) >= max_eval:
                break
            es = entries[u]
            scored_all = [(e["mal_id"], float(e["score"]), e["at"]) for e in es if e["score"] > 0]
            _, test_s, cutoff = split_user(scored_all, urng)
            mean = float(np.mean([s for _, s, _ in scored_all]))
            test_ids = {m for m, _, _ in test_s}
            history = [e for e in es if e["mal_id"] not in test_ids and e["at"] < cutoff]
            if len(history) < budget:
                continue
            seen = [history[i] for i in urng.permutation(len(history))[:budget]]
            liked = {m for m, s, _ in test_s if s >= max(mean, 7.0)}
            dropped = {e["mal_id"] for e in es if e["status"] == "dropped" and e["at"] >= cutoff}
            disliked = {m for m, s, _ in test_s if s < mean - 1} | dropped
            r = lists_for(seen, cutoff, {e["mal_id"] for e in history}, history, liked, disliked,
                          test_ids | dropped, (1.0, 0.0))
            if r is not None:
                per[str(u)] = r
        results[f"sampled {budget}"] = per
        print(f"  sampled {budget}: {len(per)} users [{time.time() - t0:.0f}s]", flush=True)
        table(results)
    print(f"done [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=150)
    ap.add_argument("--ips", type=float, default=None)
    ap.add_argument("--dislike", type=float, default=None)
    a = ap.parse_args()
    main(a.users, a.ips, a.dislike)
