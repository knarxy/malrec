"""More columns for the dump (exp_dump.py), from the list alone.

What a title's content says to a user needs no fitted model: the list the
query was formed from and the item store are enough. This replays how
exp_dump.py formed each query (the same users, splits and random streams,
no model fitted) and writes, beside every dump file, the XCOLS of its rows
(x-<file>): experiments/exp_objective.py reads them as further columns.
Small enough to run on a laptop (the snapshot's entries, no population
model).

Why: a third of the titles users go on to like are at most a year old, and
for those the co-occurrence signals know nothing (AUC 0.47-0.51 for "liked
later" among a shortlist's new titles, 2026-11-12) - no list held them when
the population model was fitted. What is left to tell one new title from
another for this user is its content.

  tag_cos       the title's tag vector against the user's taste vector
                (store.taste_vector, as the personal model's tag_cosine)
  tag_knn/3     its closest favourite of the user's by tags (cosine), and
                the mean of the closest three
  fr_known      a title of the franchise is on the list (started)
  fr_lift       the best score in it, over the user's mean
  studio_share  share of the started titles by one of its studios
  studio_lift   how the user rates that studio against their mean (shrunk)
  staff_lift    the same for its director / writer / creator (staff_signal)
  ptw_then      share of the fit users' Plan to Watch entries before the
                cutoff that are this title (still planned at the snapshot)
  ptw_trend     the same over the half year before the cutoff
  src_share     share of the started titles with its source (manga, ...)

  python -m experiments.exp_dump_extra [--only eval-std]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pickle
import time

import numpy as np

from experiments import bench
from malrec.recsys import backlog as bl
from malrec.recsys import ltr
from malrec.recsys.hybrid import split_user

DUMP = bench.HERE / "dump"
XCOLS = ("tag_cos", "tag_knn", "tag_knn3", "fr_known", "fr_lift", "studio_share", "studio_lift",
         "staff_lift", "ptw_then", "ptw_trend", "src_share")
SHRINK = 3.0
PTW = bench.STATUS.index("plan_to_watch")
FULL_MIN = 60


def light():
    """The snapshot as bench.setup cuts it, without the population model:
    entries, the ones before the cutoff, the store (with the frozen
    franchises), the cutoff and the fit / stack / eval users."""
    entries, static = bench.load_snapshot()
    store = static["store"]
    bench.LIVE = pickle.loads(bench.FROZEN.read_bytes())
    bench.GROUPS = bench.groupings(store)
    cutoff = dt.datetime.fromisoformat(static["created"]) - dt.timedelta(days=182)
    rng = np.random.default_rng(bench.SEED)
    users = entries.users_with_scored(15)
    rng.shuffle(users)
    nA, nB = int(len(users) * 0.72), int(len(users) * 0.13)
    return (entries, entries.before(cutoff.timestamp()), store, cutoff,
            users[:nA], users[nA:nA + nB], users[nA + nB:])


def planned_activity(past, users) -> ltr.Activity:
    idx = np.concatenate([np.arange(*past._span[u]) for u in users if u in past._span])
    keep = idx[past.status[idx] == PTW]
    return ltr.Activity(past.mal_id[keep], past.at[keep])


def content(seen: list[dict], cutoff, store, ids: list[int], plans: ltr.Activity) -> np.ndarray:
    """XCOLS for the titles `ids`, for a list of the entries `seen`."""
    out = np.zeros((len(ids), len(XCOLS)), dtype=np.float32)
    c = {n: j for j, n in enumerate(XCOLS)}
    sc, _, _ = ltr.history_examples(seen, cutoff)
    ratings = {e.mal_id: e.score for e in sc}
    weights = {e.mal_id: e.weight for e in sc}
    mu = float(np.mean(list(ratings.values()))) if ratings else 7.0
    pos = [k for k, m in enumerate(ids) if m in store.vec_index]
    if pos and ratings:
        V = store.vecs[[store.vec_index[ids[k]] for k in pos]].astype(np.float64)
        taste = store.taste_vector(ratings, weights)
        if taste is not None:
            out[pos, c["tag_cos"]] = V @ taste
        fav = sorted((m for m in ratings if m in store.vec_index), key=lambda m: -ratings[m])
        top = [m for m in fav if ratings[m] >= max(mu + 1.0, 8.0)] or fav[:5]
        if top:
            S = V @ store.vecs[[store.vec_index[m] for m in top]].astype(np.float64).T
            S = -np.sort(-S, axis=1)
            out[pos, c["tag_knn"]] = S[:, 0]
            out[pos, c["tag_knn3"]] = S[:, :3].mean(1)
    started = [e for e in seen if e["status"] != "plan_to_watch"]
    n = max(len(started), 1)
    fr: dict[int, float] = {}
    studio_n: dict[str, int] = {}
    studio_l: dict[str, list[float]] = {}
    src_n: dict[str, int] = {}
    for e in started:
        r = store.rows.get(e["mal_id"]) or {}
        f = r.get("franchise_id") or e["mal_id"]
        lift = float(e["score"]) - mu if e["score"] > 0 else 0.0
        fr[f] = max(fr.get(f, -9.0), lift)
        for s in r.get("mal_studios") or []:
            studio_n[s] = studio_n.get(s, 0) + 1
            if e["score"] > 0:
                studio_l.setdefault(s, []).append(lift)
        if r.get("source"):
            src_n[r["source"]] = src_n.get(r["source"], 0) + 1
    for k, m in enumerate(ids):
        r = store.rows.get(m) or {}
        f = r.get("franchise_id") or m
        if f in fr:
            out[k, c["fr_known"]] = 1.0
            out[k, c["fr_lift"]] = fr[f]
        ss = r.get("mal_studios") or []
        if ss:
            out[k, c["studio_share"]] = max(studio_n.get(s, 0) for s in ss) / n
            out[k, c["studio_lift"]] = max(
                (sum(studio_l.get(s, [])) / (len(studio_l.get(s, [])) + SHRINK) for s in ss),
                key=abs)
        out[k, c["src_share"]] = src_n.get(r.get("source"), 0) / n
    rated = list(ratings)
    if rated:
        try:
            out[:, c["staff_lift"]] = store.staff_signal(
                rated, np.array([ratings[m] - mu for m in rated]),
                np.array([weights[m] for m in rated]), ids)
        except TypeError:
            pass        # staff_signal's empty overlap (an integer bincount); left at 0
    t = plans.features(ids, cutoff.timestamp())
    out[:, c["ptw_then"]], out[:, c["ptw_trend"]] = t["pop_then"], t["trend_then"]
    return out


def eval_lists(entries, cutoff, C, wanted: dict[tuple[int, int], None], whole: bool
               ) -> dict[tuple[int, int], list[dict]]:
    """(user, budget) -> the entries the model was shown, as exp_dump.dump_eval
    drew them; `whole`: the whole list before the cutoff (budget = its length)."""
    def history_of(u):
        es = entries[u]
        scored = [(e["mal_id"], e["at"]) for e in es if e["score"] > 0]
        logged = bl.backlog(es, bench.BACKLOG_EVAL)
        test_ids = {m for m, at in scored if at >= cutoff and m not in logged}
        if len(test_ids) < 3:
            return None
        return [e for e in es if e["mal_id"] not in test_ids and e["at"] < cutoff]
    out: dict[tuple[int, int], list[dict]] = {}
    cache: dict[int, list[dict] | None] = {}

    def cached(u):
        if u not in cache:
            cache[u] = history_of(u)
        return cache[u]
    if whole:
        for u, n in wanted:
            history = cached(u)
            if history is not None and len(history) == n:
                out[(u, n)] = history
        return out
    for budget in sorted({b for _, b in wanted}):
        urng = np.random.default_rng(bench.SEED + budget)
        for u in C:
            history = cached(u)
            if history is None or len(history) < budget:
                continue
            seen = [history[i] for i in urng.permutation(len(history))[:budget]]
            if (u, budget) in wanted:
                out[(u, budget)] = seen
    return out


def train_lists(past, B, wanted: dict[tuple[int, int], None], whole: bool
                ) -> dict[tuple[int, int], tuple[list[dict], dt.datetime]]:
    """(user, budget) -> (the entries shown, the cutoff), as ltr.train_tabs
    and exp_dump.dump_train drew them."""
    out = {}
    trng = np.random.default_rng(ltr.SEED + 11)
    for u in sorted(B):
        es = past[u]
        scored_all = [(e["mal_id"], float(e["score"]), e["at"]) for e in es if e["score"] > 0]
        if len(scored_all) < 20:
            continue
        _, test_s, cutoff = split_user(scored_all, trng)
        test_ids = {m for m, _, _ in test_s}
        history = [e for e in es if e["mal_id"] not in test_ids and e["at"] < cutoff]
        for budget in trng.choice(ltr.TRAIN_BUDGETS, 2, replace=False):
            if len(history) < budget:
                continue
            seen = [history[i] for i in trng.permutation(len(history))[:budget]]
            if not whole and (u, int(budget)) in wanted:
                out[(u, int(budget))] = (seen, cutoff)
        if whole and (u, len(history)) in wanted:
            out[(u, len(history))] = (history, cutoff)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="a set's name (eval-std, train-std, ...)")
    a = ap.parse_args()
    t0 = time.time()
    entries, past, store, cutoff, A, B, C = light()
    plans = planned_activity(past, A)
    print(f"snapshot read, cutoff {cutoff.date()} [{time.time() - t0:.0f}s]", flush=True)
    files = sorted(p for p in DUMP.glob("*.npz") if not p.name.startswith("x-")
                   and (not a.only or p.name.startswith(a.only)))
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
            lists = train_lists(past, B, wanted, whole)
        missing = [k for k in wanted if k not in lists]
        if missing:
            raise SystemExit(f"{tag}: {len(missing)} of {len(wanted)} queries not replayed, "
                             f"e.g. {missing[:3]}")
        for p in paths:
            z = np.load(p)
            cols = [str(x) for x in z["cols"]]
            ids = z["F"][:, cols.index("mal_id")].astype(np.int64)
            parts, a0 = [], 0
            for x in qs[p]:
                seen, at = lists[(x["user"], x["budget"])]
                if "cutoff" in x and abs(x["cutoff"] - at.timestamp()) > 1:
                    raise SystemExit(f"{tag}: user {x['user']} replayed at another cutoff")
                parts.append(content(seen, at, store, ids[a0:a0 + x["rows"]].tolist(), plans))
                a0 += x["rows"]
            np.savez_compressed(p.with_name("x-" + p.name), X=np.vstack(parts),
                                cols=np.array(XCOLS))
            print(f"  {p.name}: {len(qs[p])} queries [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
