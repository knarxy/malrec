"""What each part of the order key earns, on the benchmark (2026-11-06).

The shipped key adds about ten terms to the predicted score, and the learned
orders - trained on what people went on to watch and like - lean on MAL
score, age, popularity and co-occurrence. Same users, pool, franchise
collapse and genre / age balance as production (rank.rerank); only the key
differs:

  prod      the tab as served (bench.ranked: hand key, long-memory mix,
            learned order)
  hand      the hand key without the learned order and the long-memory mix
  pred      the calibrated predicted score alone
  rel       relevance alone (co-occurrence + EASE, model.relevance)
  pop       MAL popularity alone
  hyb<b>    z(predicted) + b * z(relevance): two terms
  learn1    the learned order alone (weight 1 over the hand key's shortlist)

Keys are put on the predicted score's scale (its mean and spread over the
pool), so Discover's novelty bonus means what it means in production.
Metrics per list, besides the benchmark's r50 / ips50 / hit10 / bad10:

  like50    of the top 50 titles the user went on to rate or drop, the share
            they liked: how often a pick lands once it is watched
  tail50    recall@50 of the liked titles past popularity #1200
  pop20     median MAL popularity rank of the top 20

  python -m experiments.exp_core [--users 150]
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import pickle
import time

import numpy as np

from experiments import bench
from malrec import rank
from malrec.recsys import ltr, popularity
from malrec.recsys import pool as discovery_pool
from malrec.recsys.hybrid import split_user
from malrec.surfaces import AGED, SPECS

CFG = bench.CFG
HYB = (0.5, 1.0, 2.0)


def z(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    ok = np.isfinite(v)
    out = np.full(len(v), -9.0)
    if ok.sum() > 2:
        sd = float(v[ok].std())
        out[ok] = (v[ok] - v[ok].mean()) / (sd if sd > 1e-9 else 1.0)
    return out


def relist(pool, key: dict[int, float], surface: str, profile, ages) -> list[int]:
    """The tab's list from `pool` (rank.Candidates) ordered by `key`: the
    production rerank (franchise collapse, genre and age balance, novelty
    for Discover and Hidden Gems) on that key alone."""
    spec = SPECS[surface]
    cands = [dataclasses.replace(c, predicted=key[c.mal_id], relevance=0.0, bonus=0.0)
             for c in pool if c.mal_id in key]
    top = rank.rerank(cands, spec.novelty, spec.diversity_weight, bench.LIMIT,
                      considered=[], profile=profile, ages=ages)
    return [c.mal_id for c in top]


def metrics(top: list[int], liked: set[int], disliked: set[int], watched: set[int],
            tails: set[int], store) -> dict:
    out = {}
    if len(liked) >= 3:
        out["r50"] = len(set(top[:50]) & liked) / len(liked)
        out["ips50"] = bench.ips50(top, liked)
    if len(top) >= 10:
        out["hit10"] = len(set(top[:10]) & liked) / 10
        out["bad10"] = len(set(top[:10]) & disliked) / 10
    w50 = set(top[:50]) & watched
    if w50:
        out["like50"] = len(w50 & liked) / len(w50)
    if tails:
        out["tail50"] = len(set(top[:50]) & tails) / len(tails)
    if len(top) >= 20:
        out["pop20"] = float(np.median([store.rows[m].get("mal_popularity") or 99999
                                        for m in top[:20]]))
    return out


def main(max_eval: int) -> None:
    t0 = time.time()
    bench.LIVE = pickle.loads(bench.FROZEN.read_bytes()) if bench.FROZEN.exists() else {}
    entries, static = bench.load_snapshot()
    store, derived = static["store"], static["derived"]
    bench.GROUPS = bench.groupings(store)
    bench.SNAP_DAY = __import__("datetime").datetime.fromisoformat(static["created"]).date()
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
    _, ma, _ = entries.columns(A)
    bench.PROP = (np.bincount(ma.astype(np.int64)) + 1.0) / (len(A) + 2.0)
    bench.RANKERS.clear()
    pools = {"safe_bets": (pool_all, None), "discover": (pool_all, pool_all),
             "hidden_gems": ([m for m in gems_all if bench.gem(store.rows[m])], None)}
    for tab, setting in ltr.SURFACES.items():
        if getattr(CFG, setting) > 0:
            bench.RANKERS[tab], rhow = bench.order_ranker(entries, store, pop, stacker, B,
                                                          pools[tab][0], tab, pools[tab][1])
            how += f", {tab} order {rhow}"
    print(f"setup: {how} [{time.time() - t0:.0f}s]", flush=True)

    def genres(ids):
        return {g for m in ids for g in ((store.rows.get(m) or {}).get("mal_genres") or [])}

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
        skip = listed | rel.exclusions(full_hist)
        rows = [bench.row_of(store, m) for m in pool_all if m not in skip]
        profile = bench.profile_of(li, store)
        tails = {x for x in liked if (store.rows[x].get("mal_popularity") or 99999)
                 > popularity.GEMS_FROM}
        out: dict[str, dict] = {}

        def add(name, top):
            out[name] = metrics(top, liked, disliked, watched, tails, store)

        # production, as served
        _, sb = bench.ranked(scorer, rows, li, fam, store, history=seen, long_model=long_model,
                             cutoff=cutoff)
        sb_top = [c.mal_id for c in sb]
        add("sb prod", sb_top)
        _, disc = bench.ranked(scorer, rows, li, fam, store, "discover", taken=set(sb_top),
                               history=seen, cutoff=cutoff)
        add("disc prod", [c.mal_id for c in disc])
        gems_rows = [bench.row_of(store, m) for m in gems_all if m not in skip]
        _, gems = bench.ranked(scorer, gems_rows, li, fam, store, "hidden_gems", history=seen,
                               cutoff=cutoff)
        add("gems prod", [c.mal_id for c in gems])
        # without the learned order (and Safe Bets without the long-memory mix)
        saved = dict(bench.RANKERS)
        bench.RANKERS.clear()
        try:
            _, sbh = bench.ranked(scorer, rows, li, fam, store, history=seen, cutoff=cutoff)
            add("sb hand", [c.mal_id for c in sbh])
            _, dh = bench.ranked(scorer, rows, li, fam, store, "discover", taken=set(sb_top),
                                 history=seen, cutoff=cutoff)
            add("disc hand", [c.mal_id for c in dh])
            _, gh = bench.ranked(scorer, gems_rows, li, fam, store, "hidden_gems",
                                 history=seen, cutoff=cutoff)
            add("gems hand", [c.mal_id for c in gh])
        finally:
            bench.RANKERS.update(saved)

        # single-term and two-term keys over the whole pool
        ref_year = cutoff.year
        ages = rank.age_mix(seen, bench.year_of(store), ref_year)
        real = rank.familiar_genres
        rank.familiar_genres = lambda _uid: fam
        try:
            pool = rank.score_candidates(None, scorer, rows, shortlist=len(rows), enrich=False,
                                         **ltr.surface_key("safe_bets"))
        finally:
            rank.familiar_genres = real
        ids = [c.mal_id for c in pool]
        shown = np.array([c.predicted for c in pool])
        m, s = float(shown.mean()), float(shown.std() or 1.0)
        zp, zr = z(shown), z([c.relevance_z for c in pool])
        zpop = z([-math.log10(max(store.rows[i].get("mal_popularity") or 99999, 1)) for i in ids])
        keys = {"pred": shown, "rel": m + s * zr, "pop": m + s * zpop,
                **{f"hyb{b:g}": m + s * (zp + b * zr) for b in HYB}}
        # the learned order alone, over the hand key's shortlist
        terms = rank.order_terms(scorer, rows, familiar=fam, **ltr.surface_key("safe_bets"))
        rid = [r["mal_id"] for r in rows]
        if "safe_bets" in bench.RANKERS:
            ctx = ltr.RankContext(bench.RANKERS["safe_bets"], fam, profile, len(sc), 1.0,
                                  ltr.user_taste(seen, store), ltr.age_taste(seen, store, ref_year))
            k1 = terms.key + ltr.learned_shift(scorer, terms, rid, ctx, store)
            pos = {x: k for k, x in enumerate(rid)}
            keys["learn1"] = np.array([k1[pos[x]] for x in ids])
        sb_ages = ages if "safe_bets" in AGED else None
        for name, key in keys.items():
            add(f"sb {name}", relist(pool, dict(zip(ids, key.tolist())), "safe_bets", profile,
                                     sb_ages))
        # Discover: the same keys on what Safe Bets left, with its novelty bonus
        taken = set(sb_top)
        for name in ("pred", "hyb1"):
            key = {i: k for i, k in zip(ids, keys[name].tolist()) if i not in taken}
            add(f"disc {name}", relist(pool, key, "discover", profile, ages))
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
            listed = {e["mal_id"] for e in history}
            liked = {m for m, s, _ in test_s if s >= max(mean, 7.0)}
            dropped = {e["mal_id"] for e in es if e["status"] == "dropped" and e["at"] >= cutoff}
            disliked = {m for m, s, _ in test_s if s < mean - 1} | dropped
            watched = test_ids | dropped
            r = lists_for(seen, cutoff, listed, history, liked, disliked, watched, (1.0, 0.0))
            if r is not None:
                per[str(u)] = r
        results[f"sampled {budget}"] = per
        print(f"  sampled {budget}: {len(per)} users [{time.time() - t0:.0f}s]", flush=True)
        table(results)
    ref = static["ref"]
    le = ref["le"]
    rated = sorted([r for r in le if r["score"] > 0], key=lambda r: r["at"])
    mean = float(np.mean([r["score"] for r in rated]))
    per = {}
    for h in bench.REF_SPLITS:
        test = rated[-h:]
        cutoff = test[0]["at"]
        test_ids = {r["mal_id"] for r in test}
        hist = [r for r in le if r["mal_id"] not in test_ids and r["at"] < cutoff]
        dropped = {r["mal_id"] for r in le if r["status"] == "dropped" and r["at"] >= cutoff}
        res = lists_for(hist, cutoff, {r["mal_id"] for r in hist}, hist,
                        {r["mal_id"] for r in test if r["score"] >= max(mean, 7.0)},
                        {r["mal_id"] for r in test if r["score"] < mean - 1} | dropped,
                        test_ids | dropped, ref["cal"])
        if res is not None:
            per[f"split {h}"] = res
    results["reference"] = per
    table(results)
    print(f"done [{time.time() - t0:.0f}s]", flush=True)


METRICS = ("r50", "ips50", "hit10", "bad10", "like50", "tail50", "pop20")


def table(results: dict[str, dict[str, dict]]) -> None:
    for g, per in results.items():
        if not per:
            continue
        arms = list(next(iter(per.values())).keys())
        print(f"\n== {g} ({len(per)})")
        print(f"   {'arm':<12}" + "".join(f"{m:>16}" for m in METRICS))
        for arm in arms:
            base = arm.split()[0] + " prod"
            cells = []
            for mt in METRICS:
                pairs = [(v[arm][mt], v[base][mt]) for v in per.values()
                         if mt in v.get(arm, {}) and mt in v.get(base, {})]
                if not pairs:
                    cells.append(f"{'':>16}")
                    continue
                now = float(np.mean([a for a, _ in pairs]))
                if arm == base or len(pairs) < 3:
                    cells.append(f"{now:16.4f}" if mt != "pop20" else f"{now:16.0f}")
                    continue
                d = np.array([a - b for a, b in pairs])
                se = float(d.std(ddof=1) / math.sqrt(len(d)))
                flag = "*" if se > 0 and abs(d.mean()) > 2 * se else " "
                if mt == "pop20":
                    cells.append(f"{now:9.0f}{d.mean():+6.0f}{flag}")
                else:
                    cells.append(f"{now:8.4f}{d.mean():+7.4f}{flag}")
            print(f"   {arm:<12}" + "".join(cells))
    print("\n(change against the tab's prod arm, paired; * beyond two standard errors)",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=150)
    main(ap.parse_args().users)
