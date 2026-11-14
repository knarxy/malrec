"""Safe Bets' candidates per query, with features, labels and extras, as files.

Every change to what the learned orders learn from costs a retraining of
all of them (ltr.train_tabs, about two hours on the benchmark), because the
features are rebuilt from each user's fitted model. This writes them once:

  train   the stacker users' queries exactly as ltr.train_tabs forms them
          for Safe Bets (same split, budgets, random stream, features and
          labels), so a ranker fitted on the dump is the benchmark's ranker
  eval    the held-out users' queries at the benchmark's cutoff (ASOF), with
          the key as served (long-memory mix) and the place in the served
          list (bench.ranked)

Beside each a second set ("inc", an incomplete list): the entries of
the user's history that the model was not shown stay candidates, flagged
`hidden` - titles the user has seen and the list does not say so, which is
what a short list in production is. The standard sets remove them with the
whole list, so neither training nor the benchmark ever meets a known title.
A third set ("full") reads each user on their whole list before the cutoff
(from FULL_MIN entries), not a random 10 to 400 entries of it: how
production meets a list - every app account's has more than 60 ratings, the
median about 500 (2026-11-12).

Per candidate: ltr's features (FEATURES, SIGNAL_FEATURES, TIME_FEATURES),
EXTRA (the key, finer age, where in a list the sample holds the title, the
sample's own mean before the cutoff, user-level activity and how well the
personal model orders the user's own ratings) and LABELS (what became of the
title after the cutoff). Rows: the key's first SHORTLIST, and every title
with an event after the cutoff further down. experiments/exp_objective.py
reads the files.

  python -m experiments.exp_dump [--train-users N] [--eval-users N] [--sets std,inc,full]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time

import numpy as np

from experiments import bench
from malrec import rank
from malrec.config import settings
from malrec.recsys import backlog as bl
from malrec.recsys import ltr
from malrec.recsys.hybrid import fit_user, split_user
from malrec.recsys.scorer import HybridScorer
from malrec.recsys.service import blend_mode, blend_opts

OUT = bench.HERE / "dump"
NAMES = ltr.FEATURES + ltr.SIGNAL_FEATURES + ltr.TIME_FEATURES
EXTRA = ("key", "key_rank", "ranker", "start_days", "item_pos", "item_pos_frac", "asof_mean",
         "asof_n", "sig_bias", "sig_support", "u_listed", "u_ptw", "u_recent", "u_recent_new",
         "u_alpha", "u_cv_r", "u_lam", "u_mean")
LABELS = ("y_std", "score", "liked", "loved", "hated", "began", "ptw_after", "backlog", "dated",
          "days_after", "hidden", "aired", "served_rank", "franchise", "mal_id")
COLS = NAMES + EXTRA + LABELS
PART = 400            # queries per file
PTW = bench.STATUS.index("plan_to_watch")


def item_stats(past, users, store) -> dict[str, dict[int, float]]:
    """Per title, from the fit users' entries before the cutoff: the median
    place it holds among a list's started titles in time order (log10 of the
    1-based position, and as a share of the list), and the mean score and
    number of scores it has from them."""
    idx = np.concatenate([np.arange(*past._span[u]) for u in users if u in past._span])
    real = (past.status[idx] != PTW).astype(np.int64)
    us = past.user[idx]
    first = np.r_[True, us[1:] != us[:-1]]
    c = np.cumsum(real)
    before = np.maximum.accumulate(np.where(first, c - real, 0))
    pos = c - real - before                         # 0-based among the user's started titles
    starts = np.flatnonzero(first)
    n_user = np.repeat(np.add.reduceat(real, starts), np.diff(np.r_[starts, len(us)]))
    keep = real.astype(bool)
    mal = past.mal_id[idx][keep].astype(np.int64)
    out: dict[str, dict[int, float]] = {}
    for name, val in (("item_pos", np.log10(pos[keep] + 1.0)),
                      ("item_pos_frac", pos[keep] / np.maximum(n_user[keep] - 1, 1))):
        order = np.lexsort((val, mal))
        m, v = mal[order], val[order]
        uniq, start, count = np.unique(m, return_index=True, return_counts=True)
        out[name] = dict(zip(uniq.tolist(), v[start + count // 2].tolist()))
    sc = past.score[idx].astype(np.float64)
    rated = sc > 0
    ids = past.mal_id[idx][rated].astype(np.int64)
    n = np.bincount(ids)
    tot = np.bincount(ids, weights=sc[rated])
    out["asof_n"] = {int(m): float(np.log1p(n[m])) for m in np.flatnonzero(n)}
    out["asof_mean"] = {int(m): float(tot[m] / n[m]) for m in np.flatnonzero(n)}
    return out


def cv_skill(um, examples) -> tuple[float, float]:
    """(log10 of the personal ridge's penalty, the correlation of its
    10-fold out-of-fold predictions with the user's own scores): how much the
    personal model knows about this user. (nan, nan) without one."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    inner = um.inner if um.inner is not None else um
    if inner is None or inner.ridge is None or inner.alpha is None or um.lam <= 1e-3:
        return float("nan"), float("nan")
    rows = inner.rows([e.mal_id for e in examples])
    by = {e.mal_id: e for e in examples}
    ex = [by[r["mal_id"]] for r in rows]
    if len(ex) < 10:
        return float(np.log10(inner.alpha)), float("nan")
    X = inner._features(rows)
    y = np.array([e.score for e in ex])
    w = np.array([e.weight for e in ex])
    pred = np.zeros(len(y))
    for tr, te in KFold(min(10, len(y)), shuffle=True, random_state=0).split(X):
        pred[te] = Ridge(alpha=inner.alpha).fit(X[tr], y[tr], sample_weight=w[tr]).predict(X[te])
    r = float(np.corrcoef(pred, y)[0, 1]) if pred.std() > 1e-9 and y.std() > 1e-9 else 0.0
    return float(np.log10(inner.alpha)), r


def user_extras(seen: list[dict], cutoff, store, um, examples, mean: float) -> dict[str, float]:
    real = [e for e in seen if e["status"] != "plan_to_watch"]
    recent = [e for e in real if (cutoff - e["at"]).days <= 182]
    year = [e for e in real if (cutoff - e["at"]).days <= 365
            and (store.rows.get(e["mal_id"]) or {}).get("season_year") is not None]
    new = [e for e in year if e["at"].year - store.rows[e["mal_id"]]["season_year"] <= 1]
    alpha, r = cv_skill(um, examples)
    return {"u_listed": float(len(seen)), "u_ptw": float(len(seen) - len(real)),
            "u_recent": float(len(recent)),
            "u_recent_new": len(new) / len(year) if year else float("nan"),
            "u_alpha": alpha, "u_cv_r": r, "u_lam": float(um.lam), "u_mean": mean}


class Writer:
    def __init__(self, tag: str):
        self.tag, self.part = tag, 0
        self.rows: list[np.ndarray] = []
        self.q: list[dict] = []
        OUT.mkdir(parents=True, exist_ok=True)
        for old in OUT.glob(f"{tag}-*.npz"):
            old.unlink()

    def add(self, F: np.ndarray, meta: dict) -> None:
        self.rows.append(F)
        self.q.append(meta | {"rows": len(F)})
        if len(self.q) >= PART:
            self.flush()

    def flush(self) -> None:
        if not self.q:
            return
        np.savez_compressed(OUT / f"{self.tag}-{self.part:03d}.npz",
                            F=np.vstack(self.rows).astype(np.float32),
                            cols=np.array(COLS), q=json.dumps(self.q))
        self.part += 1
        self.rows, self.q = [], []


def matrix(scorer, terms, ids, order, ctx, store, stats, extras, labels, at, ranker) -> np.ndarray:
    """One query's rows `order` of the pool: COLS. `ctx` = (familiar,
    profile, n_scored, taste, ages); `labels`: column -> {mal_id: value} or a
    per-row array."""
    fam, profile, n_scored, taste, ages = ctx
    X = ltr.features(scorer, terms, order, ids, fam, profile, n_scored, store, taste, NAMES, ages,
                     bench.ACTIVITY, at.timestamp())
    sid = [ids[k] for k in order]
    place = np.empty(len(ids))
    place[np.argsort(-terms.key)] = np.arange(len(ids))
    sig = scorer.um.fold.signals(sid)
    day = at.date()
    ex = np.zeros((len(sid), len(EXTRA)), dtype=np.float32)
    col = {n: j for j, n in enumerate(EXTRA)}
    ex[:, col["key"]] = terms.key[order]
    ex[:, col["key_rank"]] = place[order]
    if ranker is not None:
        use = [NAMES.index(n) for n in ranker.meta["features"]]
        ex[:, col["ranker"]] = ranker.predict(X[:, use])
    ex[:, col["sig_bias"]], ex[:, col["sig_support"]] = sig["bias"], sig["support"]
    for j, m in enumerate(sid):
        sd = (store.rows.get(m) or {}).get("start_date")
        ex[j, col["start_days"]] = (day - sd).days if sd is not None else np.nan
        for n in ("item_pos", "item_pos_frac", "asof_mean", "asof_n"):
            ex[j, col[n]] = stats[n].get(m, np.nan)
    for n, v in extras.items():
        ex[:, col[n]] = v
    lab = np.zeros((len(sid), len(LABELS)), dtype=np.float32)
    for j, n in enumerate(LABELS):
        v = labels.get(n)
        if isinstance(v, dict):
            lab[:, j] = [v.get(m, 0.0) for m in sid]
        elif v is not None:
            lab[:, j] = v
    return np.hstack([X, ex, lab])


def rows_of(terms, ids, events: set[int]) -> list[int]:
    """The shortlist, then every title with an event past it."""
    order = ltr.shortlist(terms)
    inside = set(order)
    return order + [k for k, m in enumerate(ids) if m in events and k not in inside and terms.ok[k]]


def entry_labels(es: list[dict], cutoff, logged: set[int], mean: float, test: dict[int, float]
                 ) -> dict[str, dict[int, float]]:
    """What became of each title after the cutoff, from the user's entries;
    `test`: the ratings that count as the future (title -> score)."""
    hi, ok, bad = max(mean + 1.5, 9.0), max(mean, 7.0), mean - 1.0
    after = {e["mal_id"]: e for e in es if e["at"] >= cutoff}
    out: dict[str, dict[int, float]] = {n: {} for n in LABELS}
    for m, e in after.items():
        late = m in logged
        out["backlog"][m] = float(late)
        out["dated"][m] = float(bl.dated(e["at"]))
        out["days_after"][m] = (e["at"] - cutoff).days + 1.0
        out["ptw_after"][m] = float(e["status"] == "plan_to_watch")
        out["began"][m] = float(e["status"] != "plan_to_watch" and not late)
        if e["status"] == "dropped" and not late:
            out["hated"][m] = 1.0
    for m, s in test.items():
        out["score"][m] = s
        out["liked"][m] = float(s >= ok)
        out["loved"][m] = float(s >= hi)
        if s < bad:
            out["hated"][m] = 1.0
    return out


FULL_MIN = 60         # entries from which a list is read whole (the app's shortest has 61 ratings)


def dump_train(s, max_users: int, sets: set[str], stats) -> None:
    """The stacker users' Safe Bets queries, as ltr.train_tabs forms them
    ("std", and "inc" with the entries the model was not shown as candidates);
    "full": one more query per user on their whole list before the cutoff."""
    cfg, store = settings(), s.store
    key = ltr.surface_key("safe_bets")
    pool = s.pool_all
    in_pool = set(pool)
    started = {m: r["start_date"] for m, r in store.rows.items() if r.get("start_date")}
    years = {m: (store.rows.get(m) or {}).get("season_year") for m in pool}
    trng = np.random.default_rng(ltr.SEED + 11)
    writers = {k: Writer(f"train-{k}") for k in sets}
    t0, done = time.time(), 0
    for u in sorted(s.B):
        if done >= max_users:
            break
        es = s.past[u]
        scored_all = [(e["mal_id"], float(e["score"]), e["at"]) for e in es if e["score"] > 0]
        if len(scored_all) < 20:
            continue
        done += 1
        bulk = bl.backlog(es, bl.BACKLOG_DAY)
        _, test_s, cutoff = split_user(scored_all, trng)
        mean = float(np.mean([x for _, x, _ in scored_all]))
        test_ids = {m for m, _, _ in test_s}
        test = {m: x for m, x, _ in test_s}
        history = [e for e in es if e["mal_id"] not in test_ids and e["at"] < cutoff]
        dropped = {e["mal_id"] for e in es if e["status"] == "dropped" and e["at"] >= cutoff}
        listed = {e["mal_id"] for e in es} - test_ids
        lab = entry_labels(es, cutoff, bulk, mean, test)
        day = cutoff.date()
        lab["aired"] = {m: float(ltr.aired_by(started.get(m), years.get(m), day)) for m in pool}
        lab["franchise"] = {m: float(store.rows[m].get("franchise_id") or m) for m in pool}
        lab["mal_id"] = {m: float(m) for m in pool}
        rows = [ltr._row(store, m) for m in pool if m not in listed]
        # the budgets draw from the shared stream whatever is written, as in training
        cuts = []
        for budget in trng.choice(ltr.TRAIN_BUDGETS, 2, replace=False):
            if len(history) >= budget:
                cuts.append((int(budget), [history[i] for i in
                                           trng.permutation(len(history))[:budget]], False))
        cuts = cuts if sets & {"std", "inc"} else []
        if "full" in sets and len(history) >= FULL_MIN:
            cuts.append((len(history), history, True))
        for budget, seen, whole in cuts:
            sc, im, li = ltr.history_examples(seen, cutoff)
            if len(sc) < 5:
                continue
            um = fit_user(s.pop, s.stacker, store, sc, im, mode=blend_mode(len(sc)),
                          blend_of="personal", **blend_opts(), listed=li)
            scorer = HybridScorer(um, cfg.model_mode, {}, {}, (1.0, 0.0),
                                  {e.mal_id: e.score for e in sc}, {})
            fam = {g for e in seen for g in ((store.rows.get(e["mal_id"]) or {})
                                             .get("mal_genres") or [])}
            ctx = (fam, ltr.genre_mix(li, store), len(sc), ltr.user_taste(seen, store),
                   ltr.age_taste(seen, store, cutoff.year))
            extras = user_extras(seen, cutoff, store, um, sc + im, mean)
            meta = {"user": int(u), "budget": budget, "cutoff": cutoff.timestamp(),
                    "mean": mean, "n_scored": len(sc), "n_liked": int(sum(lab["liked"].values()))}
            shown = {e["mal_id"] for e in seen}
            hidden = {e["mal_id"] for e in history if e["mal_id"] not in shown
                      and e["status"] != "plan_to_watch" and e["mal_id"] in in_pool}
            todo = []
            if whole:
                todo.append((writers["full"], rows, {}))
            else:
                if "std" in sets:
                    todo.append((writers["std"], rows, {}))
                if "inc" in sets and hidden:
                    todo.append((writers["inc"], rows + [ltr._row(store, m) for m in sorted(hidden)],
                                 {"hidden": dict.fromkeys(hidden, 1.0)}))
            for writer, q_rows, more in todo:
                terms = rank.order_terms(scorer, q_rows, familiar=fam, **key)
                ids = [r["mal_id"] for r in q_rows]
                order = rows_of(terms, ids, test_ids)
                if len(order) < 3:
                    continue
                y = ltr._labels([ids[k] for k in order], test, mean, None,
                                cfg.ranker_dislike_gain, dropped)
                F = matrix(scorer, terms, ids, order, ctx, store, stats, extras,
                           lab | more | {"y_std": y, "served_rank": -1.0}, cutoff,
                           bench.RANKERS.get("safe_bets"))
                writer.add(F, meta | {"n_pool": len(ids)})
        if done % 50 == 0:
            print(f"  train: {done} users [{time.time() - t0:.0f}s]", flush=True)
    for w in writers.values():
        w.flush()
    print(f"train: {done} users [{time.time() - t0:.0f}s]", flush=True)


def skip_of(s, hist: list[dict], on_list: set[int]) -> set[int]:
    """What production keeps out of the tabs for a list of `hist` entries
    (bench.run's evaluate): the list, unmet prerequisites and Up Next's
    continuations, every sequel, the film retellings of what was started."""
    begun = {e["mal_id"] for e in hist if e["status"] != "plan_to_watch"}
    return (on_list | s.rel.exclusions(hist) | s.sequels
            | {x for m in begun for x in s.retells.get(m, ())})


def dump_eval(s, max_eval: int, sets: set[str], stats) -> None:
    """The held-out users at the benchmark's cutoff, as bench.run reads them
    ("std", "inc"); "full": each on their whole list before the cutoff, from
    FULL_MIN entries - how production meets a list."""
    cfg, store = settings(), s.store
    key = ltr.surface_key("safe_bets")
    cutoff = bench.ASOF
    if cutoff is None:
        raise SystemExit("the dump reads the benchmark at one cutoff (--asof > 0)")
    writers = {k: Writer(f"eval-{k}") for k in sets}
    t0 = time.time()
    pool_all = s.pool_all
    in_pool = set(pool_all)
    franchise = {m: float(store.rows[m].get("franchise_id") or m) for m in pool_all}
    ident = {m: float(m) for m in pool_all}

    def future(u):
        """The user's entries, the ratings that are their future, their mean,
        what they logged in bulk and their list before the cutoff - or None."""
        es = s.entries[u]
        scored_all = [(e["mal_id"], float(e["score"]), e["at"]) for e in es if e["score"] > 0]
        logged = bl.backlog(es, bench.BACKLOG_EVAL)
        test_s = [x for x in scored_all if x[2] >= cutoff and x[0] not in logged]
        if len(test_s) < 3:
            return None
        test_ids = {m for m, _, _ in test_s}
        history = [e for e in es if e["mal_id"] not in test_ids and e["at"] < cutoff]
        return es, test_s, float(np.mean([x for _, x, _ in scored_all])), logged, history

    def one(u, budget: int, seen, found, todo) -> bool:
        es, test_s, mean, logged, history = found
        listed = {e["mal_id"] for e in history}
        sc, im, li = bench.examples(seen, cutoff)
        if len(sc) < 5:
            return False
        test = {m: x for m, x, _ in test_s}
        lab = entry_labels(es, cutoff, logged, mean, test)
        late = {m for m in s.reach | set(lab["days_after"])
                if bench.later(store, m, cutoff.date())}
        liked = {m for m, v in lab["liked"].items() if v} - late
        lab["franchise"], lab["mal_id"] = franchise, ident
        fam = {g for e in seen for g in ((store.rows.get(e["mal_id"]) or {})
                                         .get("mal_genres") or [])}
        scorer = bench.make_scorer(s.pop, s.stacker, store, sc, im, li, (1.0, 0.0))
        long_model = None
        if cfg.safe_bets_memory_mix > 0:
            sc2, im2, li2 = ltr.history_examples(seen, cutoff, float("inf"))
            long_model = bench.make_scorer(s.pop, s.stacker, store, sc2, im2, li2, (1.0, 0.0))
        ctx = (fam, bench.profile_of(li, store), len(scorer._scores),
               ltr.user_taste(seen, store), ltr.age_taste(seen, store, cutoff.year))
        extras = user_extras(seen, cutoff, store, scorer.um, sc + im, mean)
        meta = {"user": int(u), "budget": budget, "cutoff": cutoff.timestamp(),
                "mean": mean, "n_scored": len(sc), "n_liked": len(liked),
                "n_history": len(history)}
        events = set(lab["days_after"])
        shown = {e["mal_id"] for e in seen}
        hidden = {e["mal_id"] for e in history if e["mal_id"] not in shown
                  and e["status"] != "plan_to_watch" and e["mal_id"] in in_pool}
        planned = {e["mal_id"] for e in history if e["mal_id"] not in shown
                   and e["status"] == "plan_to_watch"}
        for name in todo:
            if name == "inc":
                if not hidden:
                    continue
                skip = skip_of(s, seen, shown | planned) | late
                more = {"hidden": dict.fromkeys(hidden, 1.0)}
            else:
                skip, more = skip_of(s, history, listed) | late, {}
            rows = [bench.row_of(store, m) for m in pool_all if m not in skip]
            terms = rank.order_terms(scorer, rows, long_model,
                                     cfg.safe_bets_memory_mix if long_model else 0.0,
                                     familiar=fam, **key)
            ids = [r["mal_id"] for r in rows]
            order = rows_of(terms, ids, events | hidden)
            if len(order) < 3:
                continue
            _, top = bench.ranked(scorer, rows, li, fam, store, history=seen,
                                  long_model=long_model, cutoff=cutoff)
            served = {c.mal_id: float(k) for k, c in enumerate(top)}
            F = matrix(scorer, terms, ids, order, ctx, store, stats, extras,
                       lab | more | {"aired": 1.0, "y_std": 0.0,
                                     "served_rank": [served.get(ids[k], -1.0) for k in order]},
                       cutoff, bench.RANKERS.get("safe_bets"))
            writers[name].add(F, meta | {"n_pool": len(ids)})
        return True

    if sets & {"std", "inc"}:
        for budget in bench.BUDGETS:
            urng = np.random.default_rng(bench.SEED + budget)
            n = 0
            for u in s.C:
                if n >= max_eval:
                    break
                found = future(u)
                if found is None or len(found[4]) < budget:
                    continue
                history = found[4]
                seen = [history[i] for i in urng.permutation(len(history))[:budget]]
                n += one(u, budget, seen, found, [k for k in ("std", "inc") if k in sets])
                if n % 50 == 0:
                    print(f"  eval {budget}: {n} users [{time.time() - t0:.0f}s]", flush=True)
            print(f"eval {budget}: {n} users [{time.time() - t0:.0f}s]", flush=True)
    if "full" in sets:
        n = 0
        for u in s.C:
            if n >= max_eval:
                break
            found = future(u)
            if found is None or len(found[4]) < FULL_MIN:
                continue
            n += one(u, len(found[4]), found[4], found, ["full"])
            if n % 50 == 0:
                print(f"  eval full: {n} users [{time.time() - t0:.0f}s]", flush=True)
        print(f"eval full: {n} users [{time.time() - t0:.0f}s]", flush=True)
    for w in writers.values():
        w.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-users", type=int, default=100_000)
    ap.add_argument("--eval-users", type=int, default=300)
    ap.add_argument("--asof", type=int, default=182)
    ap.add_argument("--sets", default="std,inc", help="std, inc, full (comma-separated)")
    a = ap.parse_args()
    sets = set(a.sets.split(","))
    import pickle
    bench.LIVE = pickle.loads(bench.FROZEN.read_bytes()) if bench.FROZEN.exists() else {}
    bench.ASOF_DAYS = a.asof
    s = bench.setup()
    stats = item_stats(s.past, s.A, s.store)
    print(f"item stats: {len(stats['item_pos'])} titles placed, {len(stats['asof_n'])} scored",
          flush=True)
    if a.eval_users > 0:
        dump_eval(s, a.eval_users, sets, stats)
    if a.train_users > 0:
        dump_train(s, a.train_users, sets, stats)
    print(f"written to {OUT} at {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()
