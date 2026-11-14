"""What Safe Bets' learned order learns from, and what a change to it would do.

Reads the candidate files of experiments/exp_dump.py (bench/dump): no user
model is fitted here, so a question about labels, features or the objective
takes minutes instead of a retraining of every learned order.

  --diag     what the labels are made of (watched / liked once watched), and
             what each signal knows about either (AUC within a user's query)
  --slots    the served top 10 and top 50 by release age and popularity: what
             became of each kind of slot (liked, begun, planned, disliked,
             logged in bulk = known already)
  --fit V..  variants of the ranker, fitted on the training files and read on
             the held-out users as the benchmark mixes them (z(key) and
             z(ranker) at the tab's weight, one title per franchise; without
             the genre and age balance of rank.rerank, so a screen for the
             benchmark, not a substitute)

  python -m experiments.exp_objective --diag --slots
  python -m experiments.exp_objective --fit skill time content+plans honest like
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from experiments import bench
from malrec.recsys import ltr

DUMP = bench.HERE / "dump"
SIGNALS = ("key", "ranker", "shown", "pred_pop", "pred_personal", "pred_gap", "mal_mean",
           "asof_mean", "sig_bias", "log_scorers", "log_pop_rank", "novelty", "age", "start_days",
           "rel_z", "sig_knn", "sig_mf", "sig_cooc", "sig_ease", "sig_evidence", "genre_fit",
           "pop_then", "trend_then", "item_pos", "item_pos_frac", "user_age_share")
SERVED = ltr.FEATURES + ltr.SIGNAL_FEATURES          # what Safe Bets' ranker reads as shipped
SHORT = 40                                           # config.order_ranker_short in compose
DEPTH = 300                                          # titles an arm's order is kept to
SEASON = 120                                         # days: begun airing this season or the last
WELL_KNOWN = 300                                     # popularity rank up to which a title is one everyone has met
WEIGHT = 0.5                                         # config.order_ranker_weight in compose


class Dump:
    """One set of the dump: F (rows x columns), the queries and their rows."""

    def __init__(self, tag: str, budgets: tuple[int, ...] | None = None, every: int = 1,
                 part: int = 0):
        """`every`: only each `every`-th user's queries (a laptop's memory), the
        `part`-th such share of them (a second draw to repeat a reading on)."""
        Fs, self.q = [], []
        # several sets joined by "," read as one (train-std,train-full)
        for p in [p for t in tag.split(",") for p in sorted(DUMP.glob(f"{t}-*.npz"))]:
            z = np.load(p)
            self.cols = [str(c) for c in z["cols"]]
            F = z["F"]
            for prefix in ("x-", "xn-"):            # exp_dump_extra.py, exp_next.py
                more = p.with_name(prefix + p.name)
                if more.exists():
                    x = np.load(more)
                    F = np.hstack([F, x["X"]])
                    self.cols += [str(c) for c in x["cols"]]
            q = [x | {"set": p.name.rsplit("-", 1)[0]} for x in json.loads(str(z["q"]))]
            if every > 1:
                ends = np.cumsum([x["rows"] for x in q])
                keep = [k for k, x in enumerate(q) if x["user"] % every == part]
                F = (np.vstack([F[(ends[k] - q[k]["rows"]):ends[k]] for k in keep]) if keep
                     else F[:0])
                q = [q[k] for k in keep]
            Fs.append(F)
            self.q += q
        if not Fs:
            raise SystemExit(f"no {tag} files in {DUMP}: run experiments.exp_dump first")
        self.F = np.vstack(Fs)
        self.c = {n: j for j, n in enumerate(self.cols)}
        ends = np.cumsum([x["rows"] for x in self.q])
        self.span = list(zip(np.r_[0, ends[:-1]].tolist(), ends.tolist()))
        if budgets is not None:
            keep = [k for k, x in enumerate(self.q) if x["budget"] in budgets]
            self.q = [self.q[k] for k in keep]
            self.span = [self.span[k] for k in keep]

    def col(self, name: str) -> np.ndarray:
        return self.F[:, self.c[name]]

    def X(self, names) -> np.ndarray:
        return self.F[:, [self.c[n] for n in names]]


def auc(s: np.ndarray, y: np.ndarray) -> float | None:
    """P(a positive's signal > a negative's), ties a half."""
    from scipy.stats import rankdata
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(np.where(np.isnan(s), np.nanmedian(s) if not np.isnan(s).all() else 0.0, s))
    return float((r[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def diag(d: Dump) -> None:
    """Per budget: what the labels hold, and each signal's AUC for 'begun
    after the cutoff' among the shortlist and for 'liked' among the rated."""
    short = d.col("key_rank") < ltr.SHORTLIST
    began, liked, score = d.col("began") > 0, d.col("liked") > 0, d.col("score") > 0
    for budget in sorted({x["budget"] for x in d.q}):
        qs = [k for k, x in enumerate(d.q) if x["budget"] == budget]
        nb, nr, nl, rows = [], [], [], []
        aw: dict[str, list[float]] = {s: [] for s in SIGNALS}
        al: dict[str, list[tuple[float, int]]] = {s: [] for s in SIGNALS}
        for k in qs:
            a, b = d.span[k]
            sl = slice(a, b)
            sh = short[sl]
            rows.append(int(sh.sum()))
            nb.append(int((began[sl] & sh).sum()))
            nr.append(int((score[sl] & sh).sum()))
            nl.append(int((liked[sl] & sh).sum()))
            rated = score[sl]
            pairs = int(liked[sl][rated].sum()) * int((~liked[sl][rated]).sum())
            for s in SIGNALS:
                v = d.col(s)[sl]
                x = auc(v[sh], began[sl][sh])
                if x is not None:
                    aw[s].append(x)
                x = auc(v[rated], liked[sl][rated])
                if x is not None:
                    al[s].append((x, pairs))
        print(f"\n== budget {budget}: {len(qs)} users; per shortlist of {np.mean(rows):.0f}: begun "
              f"{np.mean(nb):.2f} ({np.mean(nb) / np.mean(rows):.2%}), rated {np.mean(nr):.2f}, "
              f"liked {np.mean(nl):.2f}; liked of rated {np.sum(nl) / max(np.sum(nr), 1):.2f}")
        print(f"   {'signal':<16}{'AUC begun':>10}{'users':>7}{'AUC liked|rated':>17}{'pairs':>8}")
        for s in SIGNALS:
            w = np.array([p for _, p in al[s]], dtype=float)
            x = np.array([v for v, _ in al[s]])
            print(f"   {s:<16}{np.mean(aw[s]):10.3f}{len(aw[s]):7d}"
                  f"{float((x * w).sum() / w.sum()) if w.sum() else float('nan'):17.3f}"
                  f"{int(w.sum()):8d}")


AGES = ((0, 1, "0-1y"), (2, 4, "2-4y"), (5, 9, "5-9y"), (10, 999, "10y+"))
POPS = ((0, 200, "#1-200"), (201, 1000, "#201-1000"), (1001, 99999, "#1001+"))


def slots(d: Dump, tops=(10, 50)) -> None:
    """The served list's slots by release age and popularity rank."""
    age = d.col("age")
    pop = 10 ** d.col("log_pop_rank")
    sr = d.col("served_rank")
    lab = {n: d.col(n) > 0 for n in ("liked", "began", "ptw_after", "hated", "backlog", "hidden")}
    rated = d.col("score") > 0
    for budget in sorted({x["budget"] for x in d.q}):
        rows = np.zeros(len(d.F), dtype=bool)
        qs = [k for k, x in enumerate(d.q) if x["budget"] == budget]
        for k in qs:
            rows[slice(*d.span[k])] = True
        for top in tops:
            m = rows & (sr >= 0) & (sr < top)
            print(f"\n== budget {budget}, served top {top} ({len(qs)} users): share of slots | "
                  f"liked  begun  planned  disliked  logged-in-bulk  hidden | liked of rated")

            def line(name, sel, m=m):
                n = int(sel.sum())
                if not n:
                    return
                r = int((sel & rated).sum())
                print(f"   {name:<22}{n / max(int(m.sum()), 1):6.2f} |"
                      + "".join(f"{float(lab[x][sel].mean()):8.3f}" for x in lab)
                      + f" | {float(lab['liked'][sel & rated].mean()) if r else float('nan'):6.2f}"
                        f" ({r})")
            line("all", m)
            for lo, hi, name in AGES:
                line(f"age {name}", m & (age >= lo) & (age <= hi))
            for lo, hi, name in POPS:
                line(f"pop {name}", m & (pop >= lo) & (pop <= hi))
            for lo, hi, an in AGES:
                for plo, phi, pn in POPS:
                    line(f"{an} {pn}", m & (age >= lo) & (age <= hi) & (pop >= plo) & (pop <= phi))
        # the truth by age: where the titles users went on to like and to plan are
        m = rows
        tot_l, tot_p = int((m & lab["liked"]).sum()), int((m & lab["ptw_after"]).sum())
        print(f"   candidates liked later ({tot_l}) / planned later ({tot_p}) by age: "
              + "  ".join(f"{name} {int((m & lab['liked'] & (age >= lo) & (age <= hi)).sum()) / max(tot_l, 1):.2f}"
                          f"/{int((m & lab['ptw_after'] & (age >= lo) & (age <= hi)).sum()) / max(tot_p, 1):.2f}"
                          for lo, hi, name in AGES))


# ------------------------------------------------------------ the screen --

def z(v: np.ndarray) -> np.ndarray:
    sd = float(np.std(v))
    return (v - np.mean(v)) / sd if sd > 1e-9 else np.zeros_like(v)


def order_of(d: Dump, k: int, score: np.ndarray | None, weight: float | None = None,
             adjust: np.ndarray | None = None) -> np.ndarray:
    """Row numbers of query `k` as the tab would order them: the shortlist by
    (1 - w) z(key) + w z(score) (ltr.learned_shift), one title per franchise;
    `score` None: the key alone. `adjust` is added to the mixed z-score."""
    a, b = d.span[k]
    idx = np.arange(a, b)
    idx = idx[d.col("key_rank")[a:b] < ltr.SHORTLIST]
    key = z(d.col("key")[idx])
    if score is not None:
        w = weight if weight is not None else (1.0 if d.q[k]["n_scored"] < SHORT else WEIGHT)
        key = (1 - w) * key + w * z(score[idx])
    if adjust is not None:
        key = key + adjust[idx]
    out, seen = [], set()
    fr = d.col("franchise")
    for r in idx[np.argsort(-key, kind="stable")]:
        if fr[r] not in seen:
            seen.add(fr[r])
            out.append(r)
        if len(out) >= DEPTH:
            break
    return np.array(out)


def matched(d: Dump, top: np.ndarray, base: np.ndarray, n: int = 60) -> np.ndarray:
    """`top` reordered to `base`'s release-age mix at every length: place by
    place the best title left in `top` of the age bucket (rank.AGE_EDGES)
    `base` has there. What an arm changes within an age class, without what
    it moves between them - the age balance of rank.rerank holds a served
    list to the user's mix anyway, and a move to the new season is no gain."""
    from malrec.rank import age_bucket
    age = d.col("age")
    bucket = {int(r): age_bucket(float(age[r])) if not np.isnan(age[r]) else -1 for r in top}
    left = [int(r) for r in top]
    out = []
    for r in base[:n]:
        b = age_bucket(float(age[r])) if not np.isnan(age[r]) else -1
        pick = next((x for x in left if bucket[x] == b), left[0] if left else None)
        if pick is None:
            break
        out.append(pick)
        left.remove(pick)
    return np.array(out)


def metrics(d: Dump, k: int, top: np.ndarray) -> dict[str, float]:
    a, b = d.span[k]
    liked = d.col("liked")[a:b] > 0
    age = d.col("age")[a:b]
    t = top - a
    t10, t50 = t[:10], t[:50]
    out = {"hit10": float(liked[t10].mean()), "bad10": float((d.col("hated")[a:b][t10] > 0).mean()),
           "q10": float((d.col("ptw_after")[a:b][t10] > 0).mean()),
           "known10": float((d.col("hidden")[a:b][t10] > 0).mean()),
           "log10": float((d.col("backlog")[a:b][t10] > 0).mean()),
           "pop20": float(np.median(10 ** d.col("log_pop_rank")[a:b][t[:20]])),
           "old20": float((age[t[:20]] >= 5).mean()), "new20": float((age[t[:20]] <= 1).mean())}
    if liked.sum() >= 3:
        out["r50"] = float(liked[t50].sum() / liked.sum())
    days = d.col("start_days")[a:b]
    out["cur20"] = float((days[t[:20]] <= SEASON).mean())
    # without the titles of this season and the last (This Season's): what a
    # list finds beyond what is airing
    past = liked & ~(days <= SEASON)
    out["hit10p"] = float(past[t10].mean())
    if past.sum() >= 3:
        out["r50p"] = float(past[t50].sum() / past.sum())
    for name, part in (("new", liked & (age <= 1)), ("old", liked & (age >= 2)),
                       ("cur", liked & (days <= SEASON)),
                       ("yr", liked & (age <= 1) & ~(days <= SEASON))):
        if part.sum() >= 2:
            out[f"r50{name}"] = float(part[t50].sum() / part.sum())
    # beyond the titles everyone has come across (the WELL_KNOWN most popular)
    rare = liked & (d.col("log_pop_rank")[a:b] > np.log10(WELL_KNOWN))
    out["hit10u"] = float(rare[t10].mean())
    if rare.sum() >= 3:
        out["r50u"] = float(rare[t50].sum() / rare.sum())
    planned = d.col("ptw_after")[a:b] > 0
    if planned.sum() >= 2:
        out["q50"] = float(planned[t50].sum() / planned.sum())
    watched = (d.col("score")[a:b] > 0) | (d.col("hated")[a:b] > 0)
    if watched[t50].any():
        out["like50"] = float(liked[t50][watched[t50]].mean())
    return out


def served_top(d: Dump, k: int) -> np.ndarray:
    a, b = d.span[k]
    sr = d.col("served_rank")[a:b]
    idx = np.flatnonzero(sr >= 0)
    return a + idx[np.argsort(sr[idx])]


ORDER = ("hit10", "hit10p", "hit10u", "r50", "r50p", "r50u", "r50cur", "r50yr", "r50old", "like50",
         "bad10", "q10", "q50", "known10", "log10", "pop20", "old20", "new20", "cur20")


def table(d: Dump, arms: dict[str, list[np.ndarray]], base: str, match: bool = False,
          groups: dict[str, list[int]] | None = None) -> None:
    """Each arm's metrics per budget (or `groups` of queries), paired against
    `base`; `match`: every arm in `base`'s age mix (matched)."""
    if groups is None:
        groups = {f"budget {b}": [k for k, x in enumerate(d.q) if x["budget"] == b]
                  for b in sorted({x["budget"] for x in d.q})}
    for title, qs in groups.items():
        per = {name: [metrics(d, k, matched(d, tops[k], arms[base][k])
                              if match and name not in (base, "served") else tops[k])
                      for k in qs] for name, tops in arms.items()}
        print(f"\n== {title} ({len(qs)} users){', each arm in the age mix of ' + base if match else ''}")
        print("   " + f"{'arm':<18}" + "".join(f"{m:>16}" for m in ORDER))
        for name, ms in per.items():
            line = f"   {name:<18}"
            for m in ORDER:
                pairs = [(x[m], y[m]) for x, y in zip(ms, per[base]) if m in x and m in y]
                if not pairs:
                    line += f"{'':>16}"
                    continue
                v = np.array([p[0] for p in pairs])
                dv = v - np.array([p[1] for p in pairs])
                if name == base:
                    line += f"{v.mean():>16.4f}"
                else:
                    se = dv.std(ddof=1) / np.sqrt(len(dv)) if len(dv) > 1 else 0.0
                    mark = "*" if abs(dv.mean()) > 2 * se and se > 0 else " "
                    line += f"{dv.mean():>+9.4f}±{2 * se:.4f}{mark}"
            print(line)


def fit(tr: Dump, names, y: np.ndarray, rows: np.ndarray, params: dict | None = None,
        label_gain=None, objective: str = "lambdarank", eval_at=(10, 50), patience: int = 50):
    """LightGBM on the training queries' `rows`, a fifth of the users kept for
    early stopping (ltr._fit_ranker)."""
    import lightgbm as lgb
    users = sorted({x["user"] for x in tr.q})
    val_u = set(users[::5])
    parts: dict[bool, list] = {True: [], False: []}
    for k, x in enumerate(tr.q):
        a, b = tr.span[k]
        idx = np.arange(a, b)[rows[a:b]]
        if len(idx) >= 3 and y[idx].min() != y[idx].max():
            parts[x["user"] in val_u].append(idx)
    cols = [tr.c[n] for n in names]

    def take(ps):
        idx = np.concatenate(ps)
        return tr.F[np.ix_(idx, cols)], y[idx], [len(p) for p in ps]
    Xt, yt, gt = take(parts[False])
    Xv, yv, gv = take(parts[True])
    p = dict(ltr.LGBM) | (params or {})
    if objective == "binary":
        p = {k: v for k, v in p.items() if k not in ("label_gain", "lambdarank_truncation_level")}
        p["objective"] = "binary"
        m = lgb.LGBMClassifier(**p)
        m.fit(Xt, yt, eval_set=[(Xv, yv)], eval_metric="auc",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    else:
        p["label_gain"] = label_gain or [0.0, ltr.settings().ranker_dislike_gain,
                                         1.0 + ltr.settings().ranker_dislike_gain,
                                         3.0 + ltr.settings().ranker_dislike_gain]
        m = lgb.LGBMRanker(**p)
        m.fit(Xt, yt.astype(np.int32), group=gt, eval_set=[(Xv, yv.astype(np.int32))],
              eval_group=[gv], eval_at=list(eval_at),
              callbacks=[lgb.early_stopping(patience, verbose=False)])
    gain = m.booster_.feature_importance("gain")
    top = sorted(zip(names, gain / max(gain.sum(), 1e-9)), key=lambda kv: -kv[1])[:10]
    print(f"   {len(gt)} + {len(gv)} queries, {len(yt)} rows, {int(m.best_iteration_ or 0)} trees; "
          + " ".join(f"{n}:{g:.2f}" for n, g in top), flush=True)
    return m


def score(m, d: Dump, names) -> np.ndarray:
    X = d.X(names)
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X, num_iteration=m.best_iteration_)[:, 1]
    return m.predict(X, num_iteration=m.best_iteration_)


SKILL = ("u_cv_r", "u_alpha", "u_lam")
TIME = ("pop_then", "trend_then")
FINE = ("start_days",)
PLACE = ("item_pos", "item_pos_frac", "u_listed", "u_recent", "u_recent_new")
CONTENT = ("tag_cos", "tag_knn", "tag_knn3", "src_share", "staff_lift")       # exp_dump_extra.py
PLANS = ("ptw_then", "ptw_trend")
GROUPS = {"skill": SKILL, "time": TIME, "fine": FINE, "place": PLACE, "content": CONTENT,
          "plans": PLANS}


def size_groups(d: Dump) -> dict[str, list[int]] | None:
    """Whole lists (a "-full" set) by length, in thirds; None for the budgets."""
    if not all(x["set"].endswith("-full") for x in d.q):
        return None
    n = np.array([x["budget"] for x in d.q])
    lo, hi = np.quantile(n, [1 / 3, 2 / 3])
    return {f"whole lists, {a:.0f}-{b:.0f} entries": [k for k in range(len(n)) if a <= n[k] <= b]
            for a, b in ((n.min(), lo), (lo + 1, hi), (hi + 1, n.max()))} | {
            "whole lists, all": list(range(len(n)))}


def variants(tr: Dump, ev: Dump, which: list[str]) -> None:
    """Fit the named variants and read them on the held-out users, each
    paired against the ranker fitted here on the shipped features and labels
    ("base"; "cached" is the benchmark's own ranker, "served" the list as the
    benchmark builds it, with the genre and age balance)."""
    short = tr.col("key_rank") < ltr.SHORTLIST
    y = tr.col("y_std").copy()
    arms: dict[str, list[np.ndarray]] = {}
    nq = len(ev.q)
    arms["served"] = [served_top(ev, k) for k in range(nq)]
    arms["key"] = [order_of(ev, k, None) for k in range(nq)]
    arms["cached"] = [order_of(ev, k, ev.col("ranker")) for k in range(nq)]
    t0 = time.time()

    def arm(name, names, labels=y, rows=short, weight=None, **kw):
        print(f"{name}: [{time.time() - t0:.0f}s]", flush=True)
        m = fit(tr, names, labels, rows, **kw)
        s = score(m, ev, names)
        arms[name] = [order_of(ev, k, s, weight) for k in range(nq)]
        return s
    arm("base", SERVED)
    for name in which:
        # one group of further features, or several joined by "+"
        if all(g in GROUPS for g in name.split("+")):
            arm(name, SERVED + tuple(f for g in name.split("+") for f in GROUPS[g]))
    if "honest" in which:
        # what was logged in bulk is no label (ranker_skip_backlog, bt2_T): grade "not rated"
        yh = np.where(tr.col("backlog") > 0, 1.0, y)
        arm("honest", SERVED, yh)
    if "aired" in which:
        arm("aired", SERVED, y, short & (tr.col("aired") > 0))
    if "curve" in which:
        # how much more training users would give: a quarter and a half of them
        users = np.repeat([x["user"] for x in tr.q], [x["rows"] for x in tr.q])
        for part in (4, 2):
            arm(f"users 1/{part}", SERVED, y, short & (users % part == 0))
    if "long" in which:
        # ltr.LONG_FIT_*: up to 2,000 trees, stopped on NDCG@50 alone
        arm("long", SERVED, params={"n_estimators": ltr.LONG_FIT_TREES}, eval_at=(50,),
            patience=ltr.LONG_FIT_PATIENCE)
    if "leaves" in which:
        arm("leaves31", SERVED, params={"num_leaves": 31, "min_child_samples": 50})
        arm("leaves7", SERVED, params={"num_leaves": 7})
    if "trunc" in which:
        # what LambdaMART optimises: the first 10 or 20 places, not the first 60
        arm("trunc10", SERVED, params={"lambdarank_truncation_level": 10})
        arm("trunc20", SERVED, params={"lambdarank_truncation_level": 20})
        arm("trunc200", SERVED, params={"lambdarank_truncation_level": 200})
    if "nomal" in which:
        arm("nomal", tuple(n for n in SERVED if n != "mal_mean"))
    if "like" in which:
        # two models: begun after the cutoff among the shortlist, liked among the rated
        rated = tr.col("score") > 0
        names = SERVED + SKILL
        like = fit(tr, names, (tr.col("liked") > 0).astype(float), rated, objective="binary")
        pl = score(like, ev, names)
        base = score(fit(tr, SERVED, y, short), ev, SERVED)
        for beta in (0.25, 0.5, 1.0):
            adj = np.zeros(len(ev.F))
            for k in range(nq):
                a, b = ev.span[k]
                adj[a:b] = beta * z(pl[a:b])
            arms[f"like b{beta:g}"] = [order_of(ev, k, base, adjust=adj) for k in range(nq)]
    if "whole" in which:
        # the regime production is in: the queries on whole lists alone, and with the others
        full = np.repeat([x["set"].endswith("-full") for x in tr.q], [x["rows"] for x in tr.q])
        if full.any() and not full.all():
            arm("std only", SERVED, y, short & ~full)
            arm("whole only", SERVED, y, short & full)
    table(ev, arms, "base", groups=size_groups(ev))
    table(ev, arms, "base", match=True, groups=size_groups(ev))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--slots", action="store_true")
    ap.add_argument("--fit", nargs="*", default=None)
    ap.add_argument("--eval", default="eval-std")
    ap.add_argument("--train", default="train-std")
    ap.add_argument("--every", type=int, default=1,
                    help="train on each N-th user's queries only (memory)")
    ap.add_argument("--part", type=int, default=0, help="which of those N shares of the users")
    a = ap.parse_args()
    ev = Dump(a.eval)
    print(f"{a.eval}: {len(ev.q)} queries, {len(ev.F)} rows")
    if a.diag:
        diag(ev)
    if a.slots:
        slots(ev)
    if a.fit is not None:
        tr = Dump(a.train, every=a.every, part=a.part)
        print(f"{a.train}: {len(tr.q)} queries, {len(tr.F)} rows")
        variants(tr, ev, a.fit)


if __name__ == "__main__":
    main()
