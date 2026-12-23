"""One evaluation report: `malrec report` (run monthly by the refresh job).

For every app user with enough history:
  gate        rank correlation on the 8 temporal splits, next to two trivial
              baselines on the same splits - the community score and the
              user's mean plus the population item bias - so a change can
              never be judged only against its own predecessor
  coverage    how often actual ratings fell inside the shown "likely" range,
              strictly out of sample: error quantiles from the 4 older
              splits, checked on the 4 newer ones (target 0.80)
  gate_new    the same on the first title of each series new to the user -
              what the discovery tabs recommend; a sequel's score follows
              from the season before, which flatters the plain gate (16-51 %
              of the app users' newest ratings, 2026-11-06)
  prospective predictions as shown vs scores given afterwards
Leading the report, `lists`: what happened to each tab's top 10 within four
weeks of being shown (learn.tab_quality) - the one part that judges the
lists themselves rather than predicted scores - and `since_change`: the same
before and after the last change of the lists (config.learning_since), in
two-week windows and paired by account (learn.list_outcomes), so a deploy's
real-world effect can be read off once those windows have closed.
Plus the active population model, its per-size range coverage, and the
prospective check (the active model refitted as of the first recommendation,
on the ratings given since) - the test a candidate model has to pass.
Comparisons on held-out users are the benchmark's (experiments/bench.py).
"""
from __future__ import annotations

import numpy as np

from .config import settings
from .db import one, query, require_one
from .eval import prospective, spearman
from .recsys.service import (
    GATE_SPLITS,
    active_global,
    fit_for_user,
    item_store,
    prospective_compare,
)
from .uncertainty import coverage, likely_coverage, residual_quantiles

# the before/after of the last change (report's since_change): each tab's
# top 10, what happened within two weeks of its first showing
CHANGE_TOP, CHANGE_DAYS = 10, 14

RATED_SQL = """SELECT mal_id, score::float AS score,
                      coalesce(finished_at::timestamptz, updated_at, now()) AS at
                 FROM list_entry WHERE user_id=%s AND score>0 ORDER BY at"""
ENTRIES_SQL = """SELECT mal_id, status, coalesce(finished_at::timestamptz, updated_at, now()) AS at
                   FROM list_entry WHERE user_id=%s"""


def new_series_mask(test: list[dict], entries: list[dict], cutoff,
                    series: dict[int, int]) -> np.ndarray:
    """Per test rating: is it the first title of a series the user had not
    started before the cutoff (plan-to-watch does not count as started)?
    Later entries of a series begun inside the test are left out too."""
    known = {series.get(e["mal_id"], e["mal_id"]) for e in entries
             if e["at"] < cutoff and e["status"] != "plan_to_watch"}
    out, begun = [], set()
    for r in test:
        s = series.get(r["mal_id"], r["mal_id"])
        out.append(s not in known and s not in begun)
        begun.add(s)
    return np.array(out, dtype=bool)


def user_report(user_id: int, series: dict[int, int] | None = None) -> dict:
    run = one("SELECT params, metrics FROM model_run WHERE user_id=%s ORDER BY id DESC LIMIT 1",
              (user_id,)) or {}
    params, metrics = run.get("params") or {}, run.get("metrics") or {}
    cal = metrics.get("calibration") or {}
    a, b = float(cal.get("slope", 1.0)), float(cal.get("intercept", 0.0))
    rated = query(RATED_SQL, (user_id,))
    out: dict = {"ratings": len(rated), "half_life": params.get("half_life"),
                 "prospective": prospective(user_id)}
    if len(rated) < max(GATE_SPLITS) + 25:
        out["gate"] = "not enough history"
        return out
    store = item_store()
    series = series if series is not None else {
        r["mal_id"]: r["series_id"] for r in query("SELECT mal_id, series_id FROM series")}
    entries = query(ENTRIES_SQL, (user_id,))
    rho = {"model": [], "community score": [], "mean + item bias": []}
    rho_new: dict[str, list] = {k: [] for k in rho}
    known_share = []
    old_err, new_shown, new_truth = [], [], []
    for h in GATE_SPLITS:
        test = rated[-h:]
        um = fit_for_user(user_id, cutoff=test[0]["at"], half_life=params.get("half_life"))
        if um is None:
            continue
        items = [r["mal_id"] for r in test]
        truth = np.array([r["score"] for r in test])
        p = um.predict(items)
        mal = np.array([(store.rows.get(m) or {}).get("mal_mean") or 7.5 for m in items], float)
        mb = um.fold.mu + um.fold.signals(items)["bias"]
        ok = ~np.isnan(p)
        fresh = new_series_mask(test, entries, test[0]["at"], series) & ok
        known_share.append(1.0 - float(fresh.sum()) / max(int(ok.sum()), 1))
        for k, v in (("model", p), ("community score", mal), ("mean + item bias", mb)):
            rho[k].append(round(spearman(v[ok], truth[ok]), 4))
            if fresh.sum() >= 5 and truth[fresh].std() > 0:
                rho_new[k].append(round(spearman(v[fresh], truth[fresh]), 4))
        shown = np.clip(a * p[ok] + b, 1, 10)
        if h >= 45:
            old_err.append((shown, truth[ok]))
        else:
            new_shown.extend(shown.tolist()); new_truth.extend(truth[ok].tolist())
    out["gate"] = {k: {"mean": round(float(np.mean(v)), 4), "per_split": v}
                   for k, v in rho.items()}
    if rho_new["model"]:
        out["gate_new"] = {k: {"mean": round(float(np.mean(v)), 4)} for k, v in rho_new.items()}
        out["known_share"] = round(float(np.mean(known_share)), 3)
    if old_err:
        q = residual_quantiles(np.concatenate([s for s, _ in old_err]),
                               np.concatenate([t for _, t in old_err]))
        out["range_coverage_80"] = round(coverage(q, new_shown, new_truth), 3)
        out["likely_coverage"] = round(likely_coverage(q, new_shown, new_truth), 3)
    return out


def report() -> dict:
    from .learn import REPORT_TABS, list_outcomes, tab_quality
    gm = active_global()
    out: dict = {"lists": tab_quality(), "population_model": None}
    if day := settings().learning_since:
        import datetime as dt
        cut = dt.datetime.fromisoformat(day)
        cut = cut if cut.tzinfo else cut.replace(tzinfo=dt.UTC)
        out["since_change"] = {"cut": day, "top": CHANGE_TOP, "days": CHANGE_DAYS, "tabs": {
            s: list_outcomes(cut, s, CHANGE_TOP, CHANGE_DAYS) for s in REPORT_TABS}}
    if gm is not None:
        gid = require_one("SELECT id FROM global_model WHERE active")["id"]
        out["population_model"] = {
            "id": gid, "users": gm.meta.get("users"),
            "range_coverage_80_by_size": {r["n"]: r.get("coverage80")
                                         for r in gm.meta.get("size_calibration", [])}}
        if settings().malrec_user:
            out["prospective_check"] = prospective_compare(gm, gm, settings().malrec_user)
    series = {r["mal_id"]: r["series_id"] for r in query("SELECT mal_id, series_id FROM series")}
    out["users"] = {r["mal_username"]: user_report(r["id"], series)
                    for r in query("SELECT id, mal_username FROM app_user ORDER BY id")}
    return out
