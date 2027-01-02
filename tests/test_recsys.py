"""The population model, the hybrid user model and the ranking rules.

The synthetic tests need no database: two groups of viewers who each love
one half of a catalogue and dislike the other. A new user who rates a few
items of group A highly must then see the *rest* of group A ranked above
group B - that is the whole point of fold-in, and it must hold with only a
handful of ratings.
"""
from __future__ import annotations

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from malrec.recsys.cf import CFParams, PopulationModel, knn_contributors
from malrec.recsys.hybrid import size_weight
from malrec.recsys.scorer import novelty_scale

N_ITEMS = 40
A_ITEMS = list(range(1000, 1000 + N_ITEMS // 2))       # loved by group A
B_ITEMS = list(range(1000 + N_ITEMS // 2, 1000 + N_ITEMS))


def _item_store(rows: dict[int, dict]):
    """An item store over `rows` alone (no tag vectors): the columns the
    feature paths read are built from them."""
    from malrec.recsys.items import ItemStore
    return ItemStore(rows=rows, vec_ids=np.zeros(0, dtype=np.int64), vecs=np.zeros((0, 1)))


def _two_tribes(n_users: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    users, items, scores = [], [], []
    for u in range(n_users):
        likes, dislikes = (A_ITEMS, B_ITEMS) if u % 2 == 0 else (B_ITEMS, A_ITEMS)
        for m in rng.choice(likes, 14, replace=False):
            users.append(u); items.append(m); scores.append(rng.integers(8, 11))
        for m in rng.choice(dislikes, 8, replace=False):
            users.append(u); items.append(m); scores.append(rng.integers(3, 6))
    return np.array(users), np.array(items), np.array(scores, dtype=float)


@pytest.fixture(scope="module")
def pop():
    u, i, s = _two_tribes()
    p = CFParams(min_item_raters=5, sim_shrink=5, knn_k=15, mf_rank=4, mf_reg=1.0, mf_iters=8)
    m = PopulationModel(p).fit(u, i, s)
    m.fit_occurrence(u, i)
    return m


def test_fold_in_ranks_the_users_tribe_first(pop):
    seen = A_ITEMS[:4]
    fold = pop.fold_in({m: 10.0 for m in seen}, {m: 1.0 for m in seen})
    rest_a, all_b = A_ITEMS[4:], B_ITEMS
    sig = fold.signals(rest_a + all_b)
    for name in ("knn", "mf"):
        a, b = sig[name][:len(rest_a)], sig[name][len(rest_a):]
        assert a.mean() > b.mean(), f"{name} did not prefer the user's own tribe"


def test_fold_in_works_from_dislikes_alone(pop):
    """Low scores are information too: hating group B should lift group A."""
    seen = B_ITEMS[:4]
    fold = pop.fold_in({m: 3.0 for m in seen} | {A_ITEMS[0]: 8.0},
                       {m: 1.0 for m in [*seen, A_ITEMS[0]]})
    sig = fold.signals(A_ITEMS[1:] + B_ITEMS[4:])
    n = len(A_ITEMS) - 1
    assert sig["knn"][:n].mean() > sig["knn"][n:].mean()


def test_relevance_follows_the_list_not_the_scores(pop):
    """Co-occurrence relevance must work from list membership alone."""
    listed = {m: 1.0 for m in A_ITEMS[:5]}
    fold = pop.fold_in({}, {}, listed=listed)
    rel = fold.signals(A_ITEMS[5:] + B_ITEMS)["rel"]
    assert rel[:len(A_ITEMS) - 5].mean() > rel[len(A_ITEMS) - 5:].mean()


def test_unknown_items_get_neutral_signals(pop):
    fold = pop.fold_in({A_ITEMS[0]: 9.0}, {A_ITEMS[0]: 1.0})
    sig = fold.signals([999_999])
    assert sig["known"][0] == 0 and sig["bias"][0] == 0 and sig["knn"][0] == 0


def test_knn_contributors_only_name_rated_items_that_helped(pop):
    seen = {A_ITEMS[0]: 10.0, A_ITEMS[1]: 10.0, B_ITEMS[0]: 3.0}
    fold = pop.fold_in(seen, {m: 1.0 for m in seen})
    for mid, contrib in knn_contributors(fold, A_ITEMS[5], top=3):
        assert mid in seen and contrib > 0


# ------------------------------------------------------------------ rules --

def test_size_weight_hands_over_smoothly():
    ws = [size_weight(n, 80, 15) for n in (5, 25, 60, 80, 100, 143, 400)]
    assert all(a < b for a, b in pairwise(ws)), "must increase with list size"
    assert ws[0] < 0.01 and ws[-1] > 0.99
    assert abs(size_weight(80, 80, 15) - 0.5) < 1e-9


def test_novelty_scale_never_lets_novelty_decide_a_flat_ranking():
    assert novelty_scale(np.full(50, 8.3), 0.5) == 0.0      # a thin-list failure
    assert novelty_scale(np.linspace(6, 9, 50), 0.5) == 1.0  # a confident model is untouched
    assert 0 < novelty_scale(np.linspace(8.0, 8.4, 50), 0.5) < 1


def test_relevance_bonus_follows_the_personal_share(monkeypatch):
    from malrec import rank
    from malrec.config import settings
    cfg = settings()
    monkeypatch.setattr(cfg, "relevance_weight", 0.5)
    monkeypatch.setattr(cfg, "relevance_weight_personal", 0.0)
    z = np.array([-3.0, 0.0, 4.0])

    class M:
        personal_share = 1.0
    assert np.allclose(rank.relevance_bonus(M(), z), 0), "long histories must be left alone"
    M.personal_share = 0.0
    assert np.allclose(rank.relevance_bonus(M(), z), 0.5 * z), "thin lists get the full pull"
    monkeypatch.setattr(cfg, "relevance_weight_personal", 1.0)
    M.personal_share = 1.0
    assert rank.relevance_bonus(M(), z).max() == 2.0, "the personal dial is bounded"


# --------------------------------------------------------- against the DB --

def test_item_store_reproduces_the_sql_features():
    """The in-memory path must produce the production feature vectors, or
    every comparison against the old model is meaningless."""
    from malrec.config import settings
    from malrec.db import one, query, scalar
    from malrec.features import build_vocabulary, load_rows, vectorise
    from malrec.recsys.items import ItemStore
    try:
        scalar("SELECT 1")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    row = one("SELECT id FROM app_user WHERE mal_username = %s", (settings().malrec_user,))
    if not row:
        pytest.skip("no synced user")
    cfg = settings()
    scored = query("""SELECT mal_id, score, recency_weight(finished_at, updated_at, %s::real,
                             %s::real) w FROM list_entry WHERE user_id=%s AND score>0""",
                   (cfg.recency_half_life_years, cfg.recency_floor, row["id"]))
    ids = [r["mal_id"] for r in scored]
    prod = load_rows(row["id"], ids)
    store = ItemStore.load(ids)
    taste = store.taste_vector({r["mal_id"]: float(r["score"]) for r in scored},
                               {r["mal_id"]: float(r["w"]) for r in scored})
    mem = {r["mal_id"]: r for r in store.user_rows(ids, taste)}
    common = [i for i in ids if i in prod and i in mem]
    vocab = build_vocabulary([prod[i] for i in common])
    diff = np.abs(vectorise([prod[i] for i in common], vocab)
                  - vectorise([mem[i] for i in common], vocab))
    assert diff.max() < 1e-4


# ------------------------------------------------ app features (offline) --

def test_filters_keep():
    from malrec.surfaces import Filters
    tv = {"media_type": "tv", "num_episodes": 12, "season_year": 2019, "mal_genres": ["Drama"]}
    film = {"media_type": "movie", "num_episodes": 1, "season_year": 2005, "mal_genres": ["Horror"]}
    assert Filters().keep(tv) and not Filters().active()
    assert not Filters(media_types=["movie"]).keep(tv)
    assert Filters(eps_max=13).keep(tv) and not Filters(eps_min=13).keep(tv)
    assert Filters(eps_min=13).keep(film)                  # films ignore episode filters
    assert not Filters(year_min=2010).keep(film)
    assert not Filters(exclude_genres=["Horror"]).keep(film)


def test_size_calibration_interpolates_in_log_n():
    from malrec.recsys.service import size_calibration
    t = [{"n": 10, "slope": 0.5, "intercept": 3.0}, {"n": 100, "slope": 0.9, "intercept": 1.0}]
    assert size_calibration(None, 50) is None
    assert size_calibration(t, 3) == (0.5, 3.0)
    assert size_calibration(t, 1000) == (0.9, 1.0)
    a, b = size_calibration(t, 31.6227766)     # halfway in log space
    assert a == pytest.approx(0.7, abs=1e-6) and b == pytest.approx(2.0, abs=1e-6)


def test_size_calibration_is_fitted_on_the_blend_accounts_get(monkeypatch):
    """Not on fit_user's defaults (handover 80, no cap): audit P1-4."""
    import datetime as dt
    from types import SimpleNamespace

    from malrec.config import settings
    from malrec.recsys import service
    cfg = settings()
    monkeypatch.setattr(cfg, "model_mode", "sized")
    calls: list[tuple[int, dict]] = []

    class UM:
        def predict(self, items):
            return np.full(len(items), 7.0)

    def fit_user(pop, stacker, store, ex, implicit, **kw):
        calls.append((len(ex), kw))
        return UM()
    monkeypatch.setattr(service, "fit_user", fit_user)
    at = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
    users = {u: [(m, float(5 + m % 5), at + dt.timedelta(days=m)) for m in range(600)]
             for u in range(3)}
    service.fit_size_calibration(None, None, SimpleNamespace(rows={}), users, sizes=(25, 400))
    modes = {n: kw["mode"] for n, kw in calls}
    assert modes == {25: "sized", 400: "blend"}           # chosen_blend_min 300
    for _, kw in calls:
        assert (kw["size_n0"], kw["lam_max"], kw["lam_min"]) == (
            cfg.blend_size_n0, cfg.blend_lam_max, cfg.blend_lam_min)


def test_learn_weights_needs_enough_feedback_and_recovers_the_rate(monkeypatch):
    from malrec import learn
    rng = np.random.default_rng(0)

    def rows(n):
        out = []
        for k in range(n):
            pred, z, nov = rng.normal(7.5, 0.7), rng.normal(), rng.uniform()
            # people act as if one sd of relevance were worth 0.5 points
            p = 1 / (1 + np.exp(-2.0 * ((pred - 7.5) + 0.5 * z)))
            pos = bool(rng.uniform() < p)
            out.append({"user_id": k % 10, "predicted": pred, "relevance_z": z, "novelty": nov,
                        "positive": pos, "negative": not pos})
        return out

    monkeypatch.setattr(learn, "query", lambda sql, params=None: rows(50))
    assert learn.learn_weights()["status"].startswith("not enough")
    monkeypatch.setattr(learn, "query", lambda sql, params=None: rows(4000))
    r = learn.learn_weights(boot=50)
    assert r["status"] == "ok"
    assert 0.35 < r["relevance_points_per_sd"] < 0.65
    lo, hi = r["relevance_ci90"]
    assert lo < 0.5 < hi


def test_top_of_list_calibration_is_optional_per_size():
    from malrec.recsys.service import size_calibration
    t = [{"n": 10, "slope": 0.8, "intercept": 1.5, "top_slope": 0.5, "top_intercept": 4.0},
         {"n": 100, "slope": 0.9, "intercept": 1.0}]            # no top line fitted
    assert size_calibration(t, 10, prefix="top_") == (0.5, 4.0)
    assert size_calibration(t, 1000, prefix="top_") == (0.5, 4.0)   # held flat
    assert size_calibration([{"n": 5, "slope": 1, "intercept": 0}], 5, prefix="top_") is None


def test_weekly_upcoming_rebuild_survives_a_broken_account(monkeypatch):
    import json

    from typer.testing import CliRunner

    from malrec import cli, model, surfaces
    from malrec.ingest import jobs
    built = []

    def fake_model(uid):
        if uid == 2:
            raise ValueError("user 2 has no scored entries to learn from")
        return f"model{uid}", uid

    def fake_build(uid, surface, limit, model=None, run_id=None):
        assert model == f"model{uid}"              # one model load serves all lists
        built.append((uid, surface))
        return []

    monkeypatch.setattr(cli, "_setup", lambda *a, **k: None)
    monkeypatch.setattr(cli, "query", lambda sql, *a: [
        {"id": i, "mal_username": f"u{i}"} for i in (1, 2, 3)])
    monkeypatch.setattr(jobs, "sync_upcoming", lambda: {"catalog": 0, "related": 0})
    monkeypatch.setattr(model, "load_or_train", fake_model)
    monkeypatch.setattr(surfaces, "build_surface", fake_build)
    r = CliRunner().invoke(cli.app, ["sync", "upcoming"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output[r.output.index("{"):])
    assert built == [(u, s) for u in (1, 3)
                     for s in ("next_up", "side_stories", "this_season", "coming_soon")]
    assert list(out["failed"]) == ["u2"]


def test_uncertainty_band_and_coverage():
    from malrec.uncertainty import band, coverage, likely_coverage, residual_quantiles
    rng = np.random.default_rng(0)
    pred = rng.uniform(6, 8.5, 4000)
    truth = np.clip(np.round(pred + rng.normal(0, 1.0, 4000)), 1, 10)
    q = residual_quantiles(pred[:2000], truth[:2000])
    assert 0.82 < coverage(q, pred[2000:], truth[2000:]) < 0.97   # 5-95 % band
    b = band(8.0, q)
    assert b["low"] <= 8 <= b["high"] and b["high"] - b["low"] <= 1 and 0.2 < b["p9"] < 0.5
    assert band(8.0, None) is None and band(float("nan"), q) is None
    assert band(6.0, q)["p9"] < band(8.0, q)["p9"]
    # the shown set holds at least half of later ratings, and is narrower
    assert 0.5 <= likely_coverage(q, pred[2000:], truth[2000:]) < 0.8
    assert band(1.2, q)["low"] == 1 and band(9.9, q)["high"] == 10


def test_calibrated_list_is_ordered_by_score_not_by_genre_fit():
    from malrec.rank import Candidate, calibrated
    cands = [Candidate(mal_id=i, title=str(i), franchise_id=i, predicted=p, novelty=0.0,
                       final=p, row={"mal_genres": g})
             for i, (p, g) in enumerate([(8.3, ["Comedy"]), (8.0, ["Action"]),
                                         (6.8, ["Action", "Drama", "Fantasy"]), (7.5, ["Comedy"])])]
    out = calibrated(cands, {"Action": 0.4, "Drama": 0.3, "Fantasy": 0.3}, 0.7, 3)
    finals = [c.final for c in out]
    assert finals == sorted(finals, reverse=True)
    assert out[0].predicted == max(c.predicted for c in out)


def test_tokens_are_sealed_at_rest(monkeypatch):
    from cryptography.fernet import Fernet

    from malrec import tokenbox
    from malrec.config import settings
    monkeypatch.setattr(settings(), "token_key", Fernet.generate_key().decode())
    tokenbox._fernet.cache_clear()
    try:
        sealed = tokenbox.seal("secret-token")
        assert sealed.startswith("enc:v1:") and "secret-token" not in sealed
        assert tokenbox.open_(sealed) == "secret-token"
        assert tokenbox.seal(sealed) == sealed            # never double-sealed
        assert tokenbox.open_("legacy-plain") == "legacy-plain"
    finally:
        tokenbox._fernet.cache_clear()


def test_gate_lets_the_exam_decide_and_keeps_a_user_veto():
    from malrec.recsys.refit import gate_decision
    user = [0.75, 0.70, 0.74, 0.72, 0.77, 0.80, 0.82, 0.76]
    # one noisy split down 0.03, mean down 0.005: the old rule would refuse;
    # an exam that says the candidate is better lets it through
    noisy = [u - (0.03 if k == 2 else 0.002) for k, u in enumerate(user)]
    assert gate_decision(user, noisy, None) == (False, "user_worse")
    assert gate_decision(user, noisy, {"delta": 0.004}) == (True, "exam_passed")
    assert gate_decision(user, user, None) == (True, "no_exam")
    # the exam alone can refuse ...
    assert gate_decision(user, user, {"delta": -0.005}) == (False, "exam_worse")
    # ... the gate user can veto a clear loss on their own splits while the
    # exam is within the noise ...
    worse = [u - 0.02 for u in user]
    assert gate_decision(user, worse, {"delta": 0.01}) == (False, "user_worse")
    assert gate_decision(user, worse, {"delta": 0.004, "se": 0.003}) == (False, "user_worse")
    # ... but not against a clearly better exam (2026-10-10: +.010 vs -.022)
    assert gate_decision(user, [u - 0.022 for u in user], {"delta": 0.0101, "se": 0.002}
                         ) == (True, "exam_clearly_better")
    # a far larger loss refuses whatever the exam says
    assert gate_decision(user, [u - 0.06 for u in user], {"delta": 0.02, "se": 0.002}
                         ) == (False, "user_far_worse")


def test_lists_that_find_clearly_less_refuse_a_model_that_predicts_well():
    from malrec.recsys.refit import gate_decision
    user, good = [0.75] * 8, {"delta": 0.01, "se": 0.001}
    assert gate_decision(user, user, good, {"delta": -0.03, "se": 0.006}) == (False, "lists_worse")
    # within two standard errors, or too little to matter
    assert gate_decision(user, user, good, {"delta": -0.03, "se": 0.016})[0]
    assert gate_decision(user, user, good, {"delta": -0.009, "se": 0.001})[0]


def test_blend_options_follow_config(monkeypatch):
    from malrec.config import settings
    from malrec.recsys.service import blend_opts
    monkeypatch.setattr(settings(), "blend_size_n0", 150.0)
    monkeypatch.setattr(settings(), "blend_lam_max", 0.5)
    monkeypatch.setattr(settings(), "blend_lam_min", 0.3)
    monkeypatch.setattr(settings(), "blend_holdout", "newest")
    monkeypatch.setattr(settings(), "blend_criterion", "mse")
    assert blend_opts() == {"size_n0": 150.0, "lam_max": 0.5, "lam_min": 0.3, "holdout": "newest",
                            "criterion": "mse"}


def test_ranking_share_can_follow_list_size_instead_of_the_blend(monkeypatch):
    from malrec import rank
    from malrec.config import settings
    from malrec.recsys.scorer import HybridScorer
    cfg = settings()
    monkeypatch.setattr(cfg, "relevance_weight", 0.5)
    monkeypatch.setattr(cfg, "relevance_weight_personal", 0.5)

    class UM:                       # a blend that gives the personal model 43%
        mode, lam, inner = "sized", 0.43, None
    s = HybridScorer.__new__(HybridScorer)
    s.um, s._scores = UM(), {m: 8.0 for m in range(146)}
    z = np.array([0.0, 3.0, 7.0])
    monkeypatch.setattr(cfg, "ranking_share_n0", 0.0)
    assert s.ranking_share == s.personal_share == 0.43
    coupled = rank.relevance_bonus(s, z)
    monkeypatch.setattr(cfg, "ranking_share_n0", 80.0)
    assert s.ranking_share > 0.98            # 146 ratings on the n0=80 curve
    decoupled = rank.relevance_bonus(s, z)
    # coupled, the unbounded thin-list pull would take over this long list
    assert coupled[2] - coupled[1] > 0.8 and decoupled[2] - decoupled[1] < 0.05


def test_feature_importance_is_empty_without_a_personal_model():
    """A short list under the late handover never fits a personal ridge; the
    CLI and the "Your taste" panel must not crash on it."""
    from malrec.model import feature_importance
    from malrec.recsys.scorer import HybridScorer

    class UM:
        mode, lam, inner = "sized", 0.0, None
    s = HybridScorer.__new__(HybridScorer)
    s.um = UM()
    assert s.personal is None and feature_importance(s) == []


def test_exam_tolerance_allows_for_noise():
    from malrec.recsys.refit import gate_decision
    user = [0.75] * 8
    # the 2026-10-03 dry run: -.0029 with a standard error of .0031 is noise
    assert gate_decision(user, user, {"delta": -0.0029, "se": 0.0031})[0]
    # a loss beyond both the tolerance and the noise still fails
    assert not gate_decision(user, user, {"delta": -0.008, "se": 0.003})[0]


def test_roles_and_draws_do_not_depend_on_who_else_is_sampled():
    from malrec.recsys.hybrid import unit_hash, user_rng
    a = [unit_hash("role", 0, u) for u in range(500)]
    assert a == [unit_hash("role", 0, u) for u in range(500)]
    share = np.mean([x < 0.15 for x in a])
    assert 0.10 < share < 0.20, "about the configured share goes to the stacker"
    assert user_rng("cal", 0, 7, 25).random() == user_rng("cal", 0, 7, 25).random()
    assert user_rng("cal", 0, 7, 25).random() != user_rng("cal", 0, 8, 25).random()


def test_no_single_user_decides_the_stacker(pop):
    """What an unknown title gets is learned from few ratings: one person who
    rates hundreds of them 1 must weigh as much as anyone else."""
    import datetime as dt

    from malrec.recsys.hybrid import fit_stacker
    unknown = list(range(5000, 5400))
    store = _item_store({m: {"mal_id": m} for m in (*A_ITEMS, *B_ITEMS, *unknown)})
    t0 = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)

    def ratings(old, new):
        return [(m, s, t0 + dt.timedelta(days=k)) for k, (m, s) in enumerate([*old, *new])]
    known = [(m, 8.0 if k % 2 else 7.0) for k, m in enumerate(A_ITEMS)]
    users = {u: ratings(known[:16], [(unknown[u], 7.5), (A_ITEMS[17], 8.0), (A_ITEMS[18], 7.0),
                                     (unknown[u + 50], 7.5)]) for u in range(40)}
    calm = fit_stacker(pop, users, store)
    loud = fit_stacker(pop, {**users, 99: ratings(
        [(m, 7.0) for m in unknown[:320]], [(m, 1.0) for m in unknown[320:]])}, store)
    assert abs(loud.intercept_ - calm.intercept_) < 0.5


def test_als_start_values_belong_to_the_item(pop):
    """Adding a user must not change where the factorisation starts."""
    u, i, s = _two_tribes()
    p = CFParams(min_item_raters=5, sim_shrink=5, knn_k=15, mf_rank=4, mf_reg=1.0, mf_iters=8)
    m1 = PopulationModel(p).fit(u, i, s)
    extra = np.array([u.max() + 1] * 3)
    m2 = PopulationModel(p).fit(np.concatenate([u, extra]), np.concatenate([i, A_ITEMS[:3]]),
                                np.concatenate([s, [9.0, 9.0, 9.0]]))
    assert np.allclose(m1.V, m2.V, atol=0.05), "one extra user moved the factors far"


def test_evidence_is_zero_without_rated_neighbours(pop):
    fold = pop.fold_in({A_ITEMS[0]: 9.0, A_ITEMS[1]: 8.0}, {A_ITEMS[0]: 1.0, A_ITEMS[1]: 1.0})
    ev = fold.evidence([A_ITEMS[2], B_ITEMS[0], 999_999])
    assert ev[0] > 0 and ev[2] == 0
    assert pop.fold_in({}, {}).evidence([A_ITEMS[2]])[0] == 0


def test_risk_penalty_hits_only_population_optimism_and_follows_trust(monkeypatch):
    from malrec.config import settings
    from malrec.recsys.scorer import HybridScorer
    cfg = settings()
    monkeypatch.setattr(cfg, "disagreement_penalty", 1.0)
    monkeypatch.setattr(cfg, "disagreement_scale", "raw")
    monkeypatch.setattr(cfg, "unfamiliar_genre_penalty", 0.0)
    monkeypatch.setattr(cfg, "long_series_penalty", 0.0)
    monkeypatch.setattr(cfg, "acclaim_penalty", 0.0)
    monkeypatch.setattr(cfg, "blend_lam_max", 0.5)

    class UM:
        mode, inner = "sized", object()
        lam = 0.5

        def predict_parts(self, ids):          # population 9.0 / 7.0, personal 8.0
            return np.array([9.0, 7.0]), np.array([8.0, 8.0])
    s = HybridScorer.__new__(HybridScorer)
    s.um, s.calibration = UM(), (1.2, -1.0)
    r = s.risk_penalty([1, 2])
    assert np.allclose(r, [1.2, 0.0]), "only where the population is the optimist, in display points"
    UM.lam = 0.25
    assert np.allclose(s.risk_penalty([1, 2]), [0.6, 0.0]), "half the trust, half the penalty"
    monkeypatch.setattr(cfg, "disagreement_penalty", 0.0)
    assert not s.risk_penalty([1, 2]).any()


def _disagree_scorer(rho: float):
    """A scorer whose two predictions on 500 reference titles spread 1.3 and
    0.5 points around 7.0 and 7.2, correlated `rho`; titles 1-3 are asked."""
    from types import SimpleNamespace

    from malrec.recsys.scorer import HybridScorer
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal(500), rng.standard_normal(500)
    x, y = (x - x.mean()) / x.std(), y - y.mean()
    y -= (y @ x) / (x @ x) * x                      # orthogonal to x
    y /= y.std()
    ref = {100 + k: (7.0 + 1.3 * x[k], 7.2 + 0.5 * (rho * x[k] + (1 - rho ** 2) ** 0.5 * y[k]))
           for k in range(500)}
    asked = {1: (7.0 + 1.3 * 2, 7.2 + 0.5 * 2),       # both two spreads above: agree
             2: (7.0 + 1.3 * 2, 7.2),                 # population high, personal average
             3: (7.0 + 1.3 * 2, 7.2 + 0.5 * rho * 2)}  # personal where it usually is
    preds = ref | asked
    store = SimpleNamespace(rows={m: {"format_class": "main", "mal_num_scoring_users": 10_000 - m}
                                  for m in ref})

    class UM:
        mode, inner, lam = "sized", object(), 0.5

        def predict_parts(self, ids):
            return (np.array([preds[m][0] for m in ids]), np.array([preds[m][1] for m in ids]))
    UM.store = store
    s = HybridScorer.__new__(HybridScorer)
    s.um, s.calibration, s._scores = UM(), (1.0, 0.0), {}
    return s


@pytest.mark.parametrize("rho", [1.0, 0.5])
def test_disagreement_on_each_models_own_spread(monkeypatch, rho):
    """P1-10: point for point, the ridge's narrow spread makes every title the
    population rates high a disagreement; "z" compares each in its own
    spread, "resid" against where the personal model usually is."""
    from malrec.config import settings
    cfg = settings()
    for k in ("unfamiliar_genre_penalty", "long_series_penalty", "acclaim_penalty"):
        monkeypatch.setattr(cfg, k, 0.0)
    monkeypatch.setattr(cfg, "disagreement_penalty", 1.0)
    monkeypatch.setattr(cfg, "blend_lam_max", 0.5)
    s = _disagree_scorer(rho)
    monkeypatch.setattr(cfg, "disagreement_scale", "raw")
    raw = s.risk_parts([1, 2, 3])["disagree"]
    assert raw[0] == pytest.approx(1.4) and raw[1] == pytest.approx(2.4)
    monkeypatch.setattr(cfg, "disagreement_scale", "z")
    z = s.risk_parts([1, 2, 3])["disagree"]
    assert z[0] == pytest.approx(0.0, abs=1e-9), "both two spreads above their mean: no disagreement"
    assert z[1] == pytest.approx(2 * 1.3, rel=1e-6), "two population spreads, in its points"
    monkeypatch.setattr(cfg, "disagreement_scale", "resid")
    r = s.risk_parts([1, 2, 3])["disagree"]
    assert r[2] == pytest.approx(0.0, abs=1e-9), "where the personal model usually is"
    assert r[1] == pytest.approx(rho * 2 * 1.3, rel=1e-6)
    if rho < 1:
        assert z[2] > 0.5, "z still reads the usual regression to the mean as disagreement"


def test_disagreement_reference_ignores_the_asked_ids_and_rated_titles(monkeypatch):
    from malrec.config import settings
    monkeypatch.setattr(settings(), "disagreement_scale", "z")
    s = _disagree_scorer(1.0)
    one = s.disagreement(*s.um.predict_parts([2]), "z")
    s2 = _disagree_scorer(1.0)
    many = s2.disagreement(*s2.um.predict_parts([1, 2, 3]), "z")
    assert one[0] == pytest.approx(many[1]), "one title or many, the same reference"
    s3 = _disagree_scorer(1.0)
    s3._scores = {m: 8.0 for m in range(100, 600)}       # every reference title rated
    assert not s3.disagreement(*s3.um.predict_parts([2]), "z").any(), "no reference, no penalty"


def _lambda_choice(monkeypatch, criterion: str, truth_sd: float = 1.2,
                   holdout: str = "newest") -> float:
    """hybrid._choose_lambda on 1000 dated ratings whose newest fifth the
    personal side orders exactly but shrunk and 1.5 points too low, and the
    stack gets right on average with noise."""
    import datetime as dt

    from malrec.recsys import hybrid
    rng = np.random.default_rng(1)
    t0 = dt.datetime(2020, 1, 1, tzinfo=dt.UTC)
    y = 7.5 + truth_sd * rng.standard_normal(1000)
    scored = [hybrid.Example(k, float(y[k]), 1.0, t0 + dt.timedelta(days=k)) for k in range(1000)]
    noise = 0.8 * rng.standard_normal(1000)

    class Fit:
        def __init__(self, mode):
            self.mode = mode

        def predict(self, items):
            v = np.array([y[m] for m in items])
            if self.mode == "stack":
                return 7.5 + noise[items]
            return 6.0 + 0.3 * (v - 7.5)
    monkeypatch.setattr(hybrid, "fit_user", lambda *a, mode, **kw: Fit(mode))
    return hybrid._choose_lambda(None, None, None, scored, [], None, 40.0, 40,
                                 False, holdout, criterion)


def test_blend_share_chosen_by_order_not_level(monkeypatch):
    """P1-11: squared error rewards the stack for its level; the order is
    the personal side's."""
    assert _lambda_choice(monkeypatch, "mse") <= 0.5
    assert _lambda_choice(monkeypatch, "corr") == 1.0
    assert _lambda_choice(monkeypatch, "corr", truth_sd=0.0) == pytest.approx(1000 / 1040), \
        "flat ratings say nothing about the order: the size rule"
    assert _lambda_choice(monkeypatch, "mse", holdout="folds") <= 0.5
    assert _lambda_choice(monkeypatch, "corr", holdout="folds") == 1.0


def test_blend_splits_hold_each_rating_out_once():
    import datetime as dt

    from malrec.recsys import hybrid
    t0 = dt.datetime(2020, 1, 1, tzinfo=dt.UTC)
    scored = [hybrid.Example(k, 7.0, 1.0, t0 + dt.timedelta(days=k)) for k in range(103)]
    implicit = [hybrid.Example(5, 6.0, 0.5, t0), hybrid.Example(500, 6.0, 0.5, t0)]
    folds = hybrid._blend_splits(scored, implicit, "folds")
    assert len(folds) == hybrid.BLEND_FOLDS
    held = [e.mal_id for _, _, va in folds for e in va]
    assert sorted(held) == list(range(103)), "every rating validated exactly once"
    for tr, imp, va in folds:
        assert not {e.mal_id for e in tr} & {e.mal_id for e in va}
        assert all(e.mal_id not in {v.mal_id for v in va} for e in imp)
    (tr, imp, va), = hybrid._blend_splits(scored, implicit, "newest")
    assert [e.mal_id for e in va] == list(range(82, 103)), "the newest fifth"
    assert {e.mal_id for e in imp} == {5, 500}, "implicit rows from before it stay"


def test_risk_penalty_for_unfamiliar_genres_and_long_series(monkeypatch):
    from malrec.config import settings
    from malrec.recsys.scorer import HybridScorer
    cfg = settings()
    monkeypatch.setattr(cfg, "disagreement_penalty", 0.0)
    monkeypatch.setattr(cfg, "unfamiliar_genre_penalty", 0.3)
    monkeypatch.setattr(cfg, "long_series_penalty", 0.2)
    monkeypatch.setattr(cfg, "acclaim_penalty", 0.0)
    monkeypatch.setattr(cfg, "blend_lam_max", 0.5)

    store = _item_store({
        1: {"mal_genres": ["Sports", "Shounen"], "num_episodes": 75},   # Ippo
        2: {"mal_genres": ["Comedy", "Seinen"], "num_episodes": 12},
        3: {"mal_genres": ["Comedy", "Kids"], "num_episodes": 60}})

    class UM:
        mode, inner, lam = "sized", object(), 0.5
    UM.store = store
    s = HybridScorer.__new__(HybridScorer)
    s.um, s.calibration = UM(), (1.0, 0.0)
    r = s.risk_penalty([1, 2, 3], familiar={"Comedy"})
    # demographics (Shounen, Seinen, Kids) never count as unfamiliar
    assert np.allclose(r, [0.5, 0.0, 0.2])
    UM.inner = None
    # no personal model: no genre judgement, but length counts at any size
    assert np.allclose(s.risk_penalty([1, 2, 3], familiar={"Comedy"}), [0.2, 0.0, 0.2])


def test_long_series_includes_long_running_ongoing_shows():
    from malrec.recsys.scorer import is_long_series
    assert is_long_series({"num_episodes": 75})
    assert not is_long_series({"num_episodes": 24})
    conan = {"num_episodes": 0, "status": "currently_airing", "season_year": 1996}
    fresh = {"num_episodes": 0, "status": "currently_airing", "season_year": 2026}
    assert is_long_series(conan, year=2026) and not is_long_series(fresh, year=2026)
    assert not is_long_series({"num_episodes": 0, "status": "finished_airing",
                               "season_year": 1996}, year=2026)


def test_memory_adjustment_can_be_capped(monkeypatch):
    from malrec import rank
    from malrec.config import settings
    cfg = settings()

    class Long:                      # long memory loves item 2, which the key ranks last
        personal_share = ranking_share = 1.0

        def predict_ids(self, ids):
            return np.array([7.0, 7.2, 9.5])

        def calibrate(self, raw):
            return np.asarray(raw)

        def relevance(self, ids):
            return np.zeros(len(ids))
    key = np.array([8.0, 7.8, 6.9])
    monkeypatch.setattr(cfg, "safe_bets_memory_cap", 0.0)
    free = rank._mix_bonus(None, Long(), [1, 2, 3], key, 0.5)
    assert free[2] > 0.3
    monkeypatch.setattr(cfg, "safe_bets_memory_cap", 0.3)
    capped = rank._mix_bonus(None, Long(), [1, 2, 3], key, 0.5)
    assert np.abs(capped).max() <= 0.3 + 1e-9 and capped[2] == 0.3


def test_side_contributions_recombine_to_the_blend():
    """The "two voices" reasons are each side's own contributions; weighted by
    the blend share they must add back up to the combined drivers."""
    from types import SimpleNamespace

    from malrec.recsys.hybrid import STACK_FEATURES
    from malrec.recsys.scorer import HybridScorer

    rng = np.random.default_rng(0)
    nf = len(STACK_FEATURES)
    names = ["g:Drama", "g:Comedy", "mal_mean"]
    personal = SimpleNamespace(
        ridge=SimpleNamespace(coef_=np.array([0.4, -0.3, 0.5])),
        vocab=SimpleNamespace(names=names), stacker=SimpleNamespace(),
        _features=lambda rows: np.array([[1.0, 1.0, 1.2]] * len(rows)))
    um = SimpleNamespace(
        mode="sized", lam=0.4, inner=personal,
        stacker=SimpleNamespace(coef_=rng.normal(0, 0.3, nf)),
        stack_inputs=lambda ids: rng.normal(0, 1, (len(ids), nf)))
    sc = HybridScorer.__new__(HybridScorer)
    sc.um = um
    stack, pers = sc._side_contributions([7], [{"mal_id": 7}])
    assert pers[0] and stack[0]
    assert all(v != 0 for v in pers[0].values())
    fixed = rng.normal(0, 1, (1, nf))      # same inputs for both calls below
    um.stack_inputs = lambda ids: fixed
    stack, pers = sc._side_contributions([7], [{"mal_id": 7}])
    combined = sc._contributions([7], [{"mal_id": 7}])[0]
    for lbl in set(stack[0]) | set(pers[0]):
        want = 0.6 * stack[0].get(lbl, 0.0) + 0.4 * pers[0].get(lbl, 0.0)
        assert combined[lbl] == pytest.approx(want)


def test_negative_reasons_read_as_their_opposite():
    from malrec.recsys.scorer import signed_label
    assert signed_label("highly rated on AniList", -0.3) == "modest AniList score"
    assert signed_label("highly rated on AniList", 0.3) == "highly rated on AniList"
    assert signed_label("Revenge", -0.1) == "Revenge"


def test_the_populations_taste_line_is_read_from_the_users_usual_value():
    """"Bunny Girl Senpai" (2026-12-27): kNN and matrix factorisation at
    -0.14 read "unlike shows you rated highly" and "outside your usual
    taste", beside three genres the user rates above their average and the
    favourites whose fans like it - while the median title stood at -0.18."""
    from types import SimpleNamespace

    from malrec.recsys.hybrid import STACK_FEATURES
    from malrec.recsys.scorer import HybridScorer

    inputs = {1: {"known": 1, "bias": 0.5, "knn": -0.02, "mf": -0.12},          # as usual
              2: {"known": 1, "bias": 0.5, "knn": -0.2, "mf": -0.2},            # below it
              3: {"known": 1, "bias": 0.5, "knn": 0.1, "mf": -0.1, "mal_c": -0.03},
              4: {"bias": 0.5}}                                                 # hardly rated
    usual = {m: {"known": 1, "mf": -0.18 + d} for m, d in zip(range(10, 15), (-.3, -.1, 0, .1, .3))}
    usual |= {15: {}, 16: {"known": 1, "mf": 3.0}}       # not known; rated by the user
    inputs |= usual

    def stack_inputs(ids):
        return np.array([[inputs[m].get(f, 0.0) for f in STACK_FEATURES] for m in ids])
    um = SimpleNamespace(
        mode="stack", lam=0.0, inner=None, ridge=None, vocab=None, stack_inputs=stack_inputs,
        stacker=SimpleNamespace(coef_=np.array([0.0 if f == "known" else 1.0
                                                for f in STACK_FEATURES])),
        stack=lambda ids: np.array([7.5]), predict=lambda ids: np.array([7.5]),
        rows=lambda ids: [{"mal_id": m} for m in ids],
        store=SimpleNamespace(_disagree_titles=list(usual)),
        fold=SimpleNamespace(mu=7.0, J=np.zeros(0), model=SimpleNamespace(index={})))
    sc = HybridScorer(um, "stack", {}, {}, (1.0, 0.0), {16: 9.0}, {})

    def crowd(mal_id):
        side = sc.breakdown(mal_id)["sides"]["population"]
        return [[r["label"] for r in side[k]] for k in ("up", "down")]
    assert sc.taste_lift(1) == pytest.approx(0.04)
    loved = "loved by those who've seen it"
    assert crowd(1) == [[loved], []]                     # neither for nor against
    assert crowd(2) == [[loved], ["less liked by viewers with your taste"]]
    # one line, and none for what the shown score rounds away (mal_c)
    assert crowd(3) == [[loved, "better liked by viewers with your taste"], []]
    assert crowd(4) == [[loved], []]


def test_acclaim_penalty_hits_lift_from_acclaim_and_fades_with_evidence(monkeypatch):
    """Cowboy Bebop for the reference profile: the personal model's lift was
    almost all MAL/AniList score, with no rated title linked to it."""
    from types import SimpleNamespace

    from malrec.config import settings
    from malrec.recsys.scorer import HybridScorer
    cfg = settings()
    for k in ("disagreement_penalty", "unfamiliar_genre_penalty", "long_series_penalty"):
        monkeypatch.setattr(cfg, k, 0.0)
    monkeypatch.setattr(cfg, "acclaim_penalty", 0.6)
    monkeypatch.setattr(cfg, "acclaim_evidence_e0", 0.1)
    monkeypatch.setattr(cfg, "blend_lam_max", 0.5)
    feats = {10: [1.0, 0.0], 11: [0.0, 0.0],      # rated: average [0.5, 0]
             1: [0.0, 2.0],                       # acclaimed, unlike the rated ones
             2: [1.0, -1.0]}                      # below-average acclaim
    inner = SimpleNamespace(
        ridge=SimpleNamespace(coef_=np.array([0.5, 0.4])),
        vocab=SimpleNamespace(names=["g:Drama", "mal_mean"]),
        _known=lambda ids: [m for m in ids if m in feats],
        _features_ids=lambda ids, items: np.array([feats[m] for m in ids]))
    evidence = {"v": np.array([0.0, 0.0])}
    um = SimpleNamespace(mode="sized", lam=0.5, inner=inner, store=SimpleNamespace(rows={}),
                         fold=SimpleNamespace(evidence=lambda ids: evidence["v"]))
    s = HybridScorer.__new__(HybridScorer)
    s.um, s.calibration, s._scores = um, (1.0, 0.0), {10: 8.0, 11: 7.0}
    assert np.allclose(s.acclaim_lift([1, 2]), [0.8, -0.4])
    parts = s.risk_parts([1, 2])
    assert np.allclose(parts["acclaim"], [0.48, 0.0]), "only acclaim above the rated average"
    evidence["v"] = np.array([0.1, 0.0])
    assert np.allclose(s.risk_penalty([1, 2]), [0.24, 0.0]), "co-rating evidence halves it"
    um.lam = 0.125
    assert np.allclose(s.risk_penalty([1, 2]), [0.06, 0.0]), "follows the trust"


def test_predict_parts_puts_each_prediction_at_its_item():
    from types import SimpleNamespace

    from malrec.recsys.hybrid import UserModel
    inner = SimpleNamespace(
        _known=lambda ids: [m for m in reversed(ids) if m != 3],      # unordered, 3 unknown
        _predict_known_ids=lambda ids, items: np.array([m * 10.0 for m in ids]))
    um = SimpleNamespace(inner=inner, lam=0.5,
                         stack=lambda ids: np.array([m + 0.5 for m in ids]))
    st, pe = UserModel.predict_parts(um, [1, 2, 3, 4])
    assert np.allclose(st[[0, 1, 3]], [1.5, 2.5, 4.5]) and np.isnan(st[2])
    assert np.allclose(pe[[0, 1, 3]], [10, 20, 40]) and np.isnan(pe[2])


def test_other_tabs_tag_titles_safe_bets_also_lists(monkeypatch):
    from malrec import surfaces
    monkeypatch.setattr(surfaces, "query", lambda sql, p=None: [{"mal_id": 2}])
    out = surfaces.mark_shared(7, "hidden_gems", [{"mal_id": 1}, {"mal_id": 2}])
    assert [it.get("also_in") for it in out] == [None, "safe_bets"]
    # Safe Bets itself carries no tag
    assert surfaces.mark_shared(7, "safe_bets", [{"mal_id": 2}]) == [{"mal_id": 2}]


def test_planned_titles_leave_the_other_tabs(monkeypatch):
    """A title queued from a card moves to the Plan to Watch tab at the next
    load; only Plan to Watch itself keeps it."""
    from malrec import surfaces
    rows = [{"mal_id": 1, "list_status": None}, {"mal_id": 2, "list_status": "plan_to_watch"}]
    monkeypatch.setattr(surfaces, "query", lambda sql, p=None: [])
    monkeypatch.setattr(surfaces, "read_surface", lambda *a, **k: [dict(r) for r in rows])
    assert [r["mal_id"] for r in surfaces.read_ranked(7, "safe_bets")] == [1]
    assert [r["mal_id"] for r in surfaces.read_ranked(7, "plan_to_watch")] == [1, 2]


def test_own_calibration_needs_a_holdout_with_signal():
    from malrec.model import own_calibration_usable
    good = {"slope": 1.1, "intercept": -0.5, "rmse_raw": 0.9}
    assert own_calibration_usable({"spearman": 0.78}, good)
    # an imported list: newest ratings all alike, the line squeezes everything
    assert not own_calibration_usable({"spearman": 0.03}, {**good, "slope": 0.23})
    assert not own_calibration_usable({"spearman": 0.6}, {**good, "slope": 0.4})
    assert not own_calibration_usable({"spearman": 0.2}, good)
    assert not own_calibration_usable({"spearman": 0.9}, {"slope": 1.0, "intercept": 0.0})


def test_training_reuses_the_half_life_until_the_list_outgrows_it(monkeypatch):
    from malrec import model
    monkeypatch.setattr(model, "one", lambda sql, p=None: {"id": 9, "hl": "0.35"})
    monkeypatch.setattr(model, "outgrown", lambda uid, run_id: False)
    assert model.kept_half_life(1) == 0.35
    monkeypatch.setattr(model, "outgrown", lambda uid, run_id: True)
    assert model.kept_half_life(1) is None                 # grown: search again
    monkeypatch.setattr(model, "one", lambda sql, p=None: None)
    assert model.kept_half_life(1) is None                 # first training: search


def test_the_fast_penalty_search_picks_what_a_fit_per_alpha_picks():
    """choose_alpha solves every alpha from one decomposition per fold; it must
    agree with fitting sklearn's Ridge for each alpha and fold."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    from malrec.model import RIDGE_ALPHAS, choose_alpha

    def slow(X, y, w, folds=10):
        best, best_err = RIDGE_ALPHAS[0], float("inf")
        for a in RIDGE_ALPHAS:
            errs = []
            for tr, te in KFold(min(folds, len(y)), shuffle=True, random_state=0).split(X):
                r = Ridge(alpha=a).fit(X[tr], y[tr], sample_weight=w[tr]).predict(X[te]) - y[te]
                errs.append(float(np.average(r ** 2, weights=w[te])))
            if np.mean(errs) < best_err:
                best, best_err = a, float(np.mean(errs))
        return best

    rng = np.random.default_rng(0)
    for n, p, noise in ((60, 30, 1.0), (200, 120, 0.3), (40, 80, 2.0), (500, 20, 0.1)):
        X = rng.normal(size=(n, p))
        y = X @ rng.normal(size=p) * 0.1 + 7 + rng.normal(scale=noise, size=n)
        w = rng.uniform(0.2, 1.0, n)
        assert choose_alpha(X, y, w) == slow(X, y, w)


def test_not_for_me_becomes_a_rating_under_the_mean(monkeypatch):
    """A dismissed title is an implicit example below the user's mean; one on
    the list is left to its real entry, and one dismissed after the cutoff
    does not leak into a holdout."""
    import datetime as dt

    from malrec.recsys import service

    now = dt.datetime(2026, 10, 1, tzinfo=dt.UTC)
    old = now - dt.timedelta(days=30)
    rows = [{"mal_id": 1, "score": 8, "status": "completed", "at": old},
            {"mal_id": 2, "score": 6, "status": "completed", "at": old},
            {"mal_id": 3, "score": 0, "status": "plan_to_watch", "at": old}]
    fb = [{"mal_id": 9, "at": old}, {"mal_id": 3, "at": old},
          {"mal_id": 7, "at": now + dt.timedelta(days=1)}]
    monkeypatch.setattr(service, "query",
                        lambda sql, p=None: fb if "feedback" in sql else rows)
    cfg = service.settings()
    monkeypatch.setattr(cfg, "not_interested_offset", -2.0)
    monkeypatch.setattr(cfg, "not_interested_weight", 0.8)
    _, implicit = service.user_examples(1, cutoff=now)
    dis = [e for e in implicit if e.mal_id in (3, 7, 9)]
    assert [e.mal_id for e in dis] == [9]               # 3 is listed, 7 is after the cutoff
    assert dis[0].score == pytest.approx(7.0 - 2.0, abs=0.01)
    monkeypatch.setattr(cfg, "not_interested_weight", 0.0)
    assert not [e for e in service.user_examples(1, cutoff=now)[1] if e.mal_id == 9]


@pytest.fixture()
def refitted(monkeypatch):
    """recsys/refit.py with the work replaced: what it does, in order."""
    import datetime as dt

    from malrec.recsys import refit as r
    did: list = []
    ids = iter(range(11, 99))
    told = SimpleNamespace(did=did, missing=[], live={"id": 7, "created_at": dt.datetime.now(dt.UTC)},
                           verdict={"passed": True, "reason": "exam_passed"}, exam=set(range(200)))

    def fit_global(activate=True, exclude=None, candidate=False):
        assert candidate
        did.append(("fit", activate, exclude))
        return {"id": next(ids), "users": 5000}
    monkeypatch.setattr(r, "require_one", lambda sql, p=None: {"id": 1})
    monkeypatch.setattr(r, "one", lambda sql, p=None: told.live)
    monkeypatch.setattr(r, "exam_users", lambda since: told.exam)
    monkeypatch.setattr(r, "fit_global", fit_global)
    monkeypatch.setattr(r.parallel, "apart", lambda fn, *a, **k: fn(*a, **k))
    monkeypatch.setattr(r.ltr, "train_orders", lambda gid: did.append(("orders", gid)))
    monkeypatch.setattr(r.ltr, "missing_orders", lambda gid: told.missing)
    monkeypatch.setattr(r, "_examined", lambda live, new, *a: did.append(("exam", live, new))
                        or told.verdict)
    monkeypatch.setattr(r, "activate_global", lambda gid: did.append(("live", gid)))
    monkeypatch.setattr(r, "execute", lambda sql, p=None: did.append(("drop", *p))
                        if p and sql.startswith("DELETE") else None)
    told.run = lambda **k: r.refit("ref", **k)
    return told


def test_a_refit_goes_live_whole_and_as_examined(refitted):
    """One fit, without the exam's people; its orders before the exam; live last."""
    out = refitted.run()
    assert refitted.did == [("fit", False, refitted.exam), ("orders", 11), ("exam", 7, 11),
                            ("live", 11)]
    assert out["candidate"] == out["activated"] == 11 and out["left_out"] == 200


def test_a_refused_refit_changes_nothing(refitted):
    refitted.verdict = {"passed": False, "reason": "lists_worse"}
    out = refitted.run()
    assert ("live", 11) not in refitted.did and out["kept"] == 7 and "activated" not in out


def test_a_refit_that_breaks_off_leaves_no_candidate_behind(refitted):
    refitted.missing = ["discover"]
    with pytest.raises(RuntimeError, match="discover"):
        refitted.run()
    assert refitted.did == [("fit", False, refitted.exam), ("orders", 11), ("drop", 11)]


def test_a_dry_refit_decides_and_leaves_nothing(refitted):
    out = refitted.run(dry_run=True)
    assert out["passed"] and out["kept"] == 7
    assert refitted.did[-1] == ("drop", 11) and ("live", 11) not in refitted.did


def test_too_few_new_lists_train_the_model_instead_of_examining_it(refitted):
    refitted.exam = set(range(99))
    assert refitted.run()["left_out"] == 0
    assert refitted.did[0] == ("fit", False, None)


def test_the_first_refit_has_nothing_to_beat(refitted):
    refitted.live = None
    out = refitted.run()
    assert refitted.did == [("fit", False, None), ("orders", 11), ("live", 11)]
    assert out["reason"] == "first"


def test_up_next_learns_in_a_process_of_its_own(monkeypatch):
    """Both trainings in one process need more memory than the lab has."""
    from malrec.recsys import ltr, parallel
    did = []
    monkeypatch.setattr(parallel, "apart", lambda fn, *a: did.append((fn.__name__, *a))
                        or ([{"id": 1}, {"id": 2}] if fn is ltr._train_surfaces else {"id": 3}))
    assert ltr.train_orders(7, ["safe_bets", "discover", "next_up"]) == [
        {"id": 1}, {"id": 2}, {"id": 3}]
    assert did == [("_train_surfaces", 7, ["safe_bets", "discover"], None),
                   ("_train_next_up", 7, None)]
    did.clear()
    ltr.train_orders(7, ["next_up"])
    assert did == [("_train_next_up", 7, None)]


def test_two_states_are_compared_on_the_users_both_were_read_on():
    from malrec.recsys.refit import compare
    a = {u: 0.5 for u in range(150)}
    b = {u: 0.5 + (0.02 if u % 2 else -0.01) for u in range(20, 200)}
    c = compare(a, b)
    assert c["users"] == 130 and c["better"] == c["worse"] == 65
    assert c["delta"] == pytest.approx(0.005) and 0 < c["se"] < 0.002
    assert compare(a, {u: 0.5 for u in range(99)}) is None


def _terms(key):
    from malrec.rank import OrderTerms
    n = len(key)
    key = np.asarray(key, dtype=float)
    return OrderTerms(raw=key, ok=np.isfinite(key), shown=key, z=np.zeros(n), rel=np.zeros(n),
                      pop=np.zeros(n), mix=np.zeros(n), risk=np.zeros(n), key=key, lam=0.5)


class _FakeRanker:
    def __init__(self, s):
        self.s = np.asarray(s, dtype=float)
        self.meta: dict = {}

    def predict(self, X):
        return self.s[:len(X)]


def test_learned_order_mixes_the_shortlist_and_keeps_the_rest_below(monkeypatch):
    from malrec.recsys import ltr
    # 6 titles, the shortlist holds the best 4 by key; one cannot be scored
    monkeypatch.setattr(ltr, "SHORTLIST", 4)
    key = [8.0, 7.5, 7.0, 6.9, 6.8, -np.inf]
    ids = [1, 2, 3, 4, 5, 6]
    terms = _terms(key)
    monkeypatch.setattr(ltr, "features", lambda *a, **k: np.zeros((4, len(ltr.FEATURES))))

    def ctx(w, s):
        return ltr.RankContext(_FakeRanker(s), set(), {}, 50, w)
    # weight 0: the hand-tuned key, unchanged
    sh = ltr.learned_shift(None, terms, ids, ctx(0.0, [0, 1, 2, 3]), None)
    assert np.allclose(sh[:5], 0.0)
    # weight 1: the shortlist in the ranker's order (it ranks the key's 4th first),
    # on the key's scale, and the title below the shortlist still after it
    sh = ltr.learned_shift(None, terms, ids, ctx(1.0, [0.1, 0.2, 0.3, 0.9]), None)
    new = np.array(key[:5]) + sh[:5]
    assert list(np.argsort(-new[:4])) == [3, 2, 1, 0]
    assert new[4] < new[:4].min()
    assert abs(new[:4].mean() - np.mean(key[:4])) < 1e-9
    assert sh[5] == 0.0


def test_order_ranker_survives_storage():
    lgb = pytest.importorskip("lightgbm")
    from malrec.recsys.ltr import OrderRanker
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] > 0.5).astype(int)
    r = lgb.LGBMRanker(n_estimators=20, min_child_samples=5, verbose=-1)
    r.fit(X, y, group=[40] * 10)
    a = OrderRanker([r.booster_.model_to_string()], {"trees": 20})
    b = OrderRanker.loads(a.dumps())
    assert np.allclose(a.predict(X), b.predict(X))
    assert np.corrcoef(b.predict(X), X[:, 0])[0, 1] > 0.5


def test_long_series_taste_counts_what_was_watched():
    from types import SimpleNamespace

    from malrec.recsys.ltr import user_taste
    store = SimpleNamespace(rows={1: {"num_episodes": 12}, 2: {"num_episodes": 12},
                                  3: {"num_episodes": 148}, 4: {"num_episodes": 220},
                                  5: {"num_episodes": 64}})

    def e(m, sc, st="completed"):
        return {"mal_id": m, "score": sc, "status": st}
    # long series only planned: they do not watch them
    t = user_taste([e(1, 8), e(2, 6), e(3, 0, "plan_to_watch"), e(4, 0, "plan_to_watch")], store)
    assert t["user_long_share"] == 0.0 and t["user_long_lift"] == 0.0
    # watched, rated below their mean, one dropped
    t = user_taste([e(1, 9), e(2, 9), e(3, 5), e(4, 0, "dropped"), e(5, 6)], store)
    assert t["user_long_share"] == 3 / 5
    assert t["user_long_lift"] < 0 and t["user_long_drop"] == 1 / (3 + 3)


def test_consensus_and_mainstream_taste_tell_lists_apart():
    """user_consensus follows how the user's scores track MAL's, pulled
    toward the sample's 0.55 when there are few; user_mainstream is the mean
    log popularity rank of what they started (2026-11-06)."""
    from types import SimpleNamespace

    from malrec.recsys.ltr import CONSENSUS_PRIOR, user_taste
    rows = {m: {"mal_mean": 6.0 + 0.1 * m, "mal_popularity": 10 * m} for m in range(1, 41)}
    store = SimpleNamespace(rows=rows)

    def e(m, sc, st="completed"):
        return {"mal_id": m, "score": sc, "status": st}
    follows = user_taste([e(m, 4 + m // 6) for m in range(1, 41)], store)
    against = user_taste([e(m, 10 - m // 6) for m in range(1, 41)], store)
    assert follows["user_consensus"] > 0.5
    assert against["user_consensus"] < 0
    # three ratings say little: near the prior
    few = user_taste([e(1, 9), e(2, 5), e(3, 7)], store)
    assert abs(few["user_consensus"] - CONSENSUS_PRIOR[0]) < 0.2
    assert follows["user_mainstream"] == pytest.approx(against["user_mainstream"])
    niche = SimpleNamespace(rows={m: {**r, "mal_popularity": 1000 * m} for m, r in rows.items()})
    assert user_taste([e(m, 7) for m in range(1, 41)], niche)["user_mainstream"] > \
        follows["user_mainstream"]
    # nothing started yet: the priors
    assert user_taste([e(1, 0, "plan_to_watch")], store)["user_consensus"] == CONSENSUS_PRIOR[0]


def test_weighted_labels_favour_the_heavier_hit():
    from malrec.recsys import ltr
    test = {1: 8, 2: 8, 3: 10}                       # the user's mean is 7
    assert list(ltr._labels([1, 2, 3, 4], test, 7.0)) == [1, 1, 2, 0]
    got = ltr._labels([1, 2, 3, 4], test, 7.0, {1: 0.25, 2: 1.0, 3: 4.0})
    # a liked title of little weight still counts, a heavy one more, a miss is 0
    assert got[3] == 0 and 1 <= got[0] < got[1] < got[2] <= ltr.MAX_LABEL
    assert got[1] == ltr.LABEL_STEPS                 # weight 1, gain 1


def test_dislike_labels_rank_a_hated_title_below_an_unwatched_one():
    """ltr._labels with dislike > 0: rated a point under the mean, or
    dropped, grades below a title never rated; liked and loved above it."""
    from malrec.recsys import ltr
    test = {1: 9.5, 2: 8, 3: 5, 4: 6.5}               # mean 7: loved, liked, hated, so-so
    got = ltr._labels([1, 2, 3, 4, 5, 6], test, 7.0, dislike=0.25, dropped={6})
    assert list(got) == [3, 2, 0, 1, 1, 0]
    # with weights the same order in LABEL_STEPS-ths: hated 0 < unseen < liked
    w = dict.fromkeys(range(1, 7), 1.0)
    weighted = ltr._labels([1, 2, 3, 5], test, 7.0, w, dislike=0.25)
    assert weighted[2] == 0 < weighted[3] < weighted[1] < weighted[0]
    # off: hated and unseen are both 0, as before
    assert list(ltr._labels([3, 5], test, 7.0)) == [0, 0]


def test_age_balance_leaves_safe_bets_alone(monkeypatch):
    from malrec.config import settings
    from malrec.recsys import ltr
    monkeypatch.setattr(settings(), "ranker_age_balance", 1.0)
    assert [ltr.age_balance(s) for s in ("safe_bets", "discover", "hidden_gems")] == [0.0, 1.0, 1.0]
    fp = ltr.fingerprint()
    monkeypatch.setattr(settings(), "ranker_age_balance", 0.5)
    assert ltr.fingerprint() != fp, "another balance retires the stored rankers"


def test_age_balanced_labels_give_the_habit_its_weight():
    """A user who watched half new, half old titles, whose liked future
    titles are three new ones and one old one: the old one counts more, the
    new ones less, unliked titles not at all."""
    from types import SimpleNamespace

    from malrec.recsys import ltr
    share = np.zeros(5)
    share[0], share[3] = 0.5, 0.5                    # 0-1 years, 10-19 years
    ages = ltr.AgeTaste(share, np.zeros(5), 2026)
    store = SimpleNamespace(rows={1: {"season_year": 2026}, 2: {"season_year": 2025},
                                  3: {"season_year": 2026}, 4: {"season_year": 2012},
                                  5: {"season_year": 2026}, 6: {}})
    test = {1: 8, 2: 9, 3: 8, 4: 8, 5: 4, 6: 9}      # mean 7: 5 is not liked, 6 has no year
    w = ltr.age_weights(test, 7.0, ages, store, 1.0)
    assert set(w) == {1, 2, 3, 4}
    assert w[1] == pytest.approx(0.5 / 0.75) and w[4] == pytest.approx(0.5 / 0.25)
    half = ltr.age_weights(test, 7.0, ages, store, 0.5)
    assert half[4] == pytest.approx((0.5 / 0.25) ** 0.5)
    assert ltr.age_weights(test, 7.0, ltr.AgeTaste(np.zeros(5), np.zeros(5), 2026), store, 1.0) == {}
    labels = ltr._labels([1, 4, 5], test, 7.0, w)
    assert labels[2] == 0 and labels[0] < labels[1]


def test_key_risk_share_leaves_the_parts_to_the_learned_order(monkeypatch):
    from malrec import rank

    class M:
        calibration = (1.0, 0.0)
        personal_share = 1.0

        def predict_ids(self, ids):
            return np.array([8.0, 7.9, 7.8])

        def calibrate(self, raw):
            return np.asarray(raw, dtype=float)

        def relevance(self, ids):
            return np.zeros(len(ids))

        def risk_penalty(self, ids, familiar=None):
            return np.array([0.5, 0.0, 0.0])
    rows = [{"mal_id": m, "mal_popularity": 100} for m in (1, 2, 3)]
    monkeypatch.setattr(rank, "familiar_genres", lambda _uid: set())
    full = rank.order_terms(M(), rows)
    assert list(np.argsort(-full.key)) == [1, 2, 0]   # the risky title drops
    off = rank.order_terms(M(), rows, risk_scale=0.0)
    assert list(np.argsort(-off.key)) == [0, 1, 2] and np.all(off.risk == 0)


def test_age_mix_counts_how_old_a_title_was_when_it_was_watched():
    import datetime as dt

    from malrec.rank import age_bucket, age_mix
    years = {1: 2024, 2: 2005, 3: 1998, 4: 2020}
    at = dt.datetime(2025, 6, 1, tzinfo=dt.UTC)
    entries = ([{"mal_id": 1, "status": "completed", "at": at}] * 6     # 1 year old then
               + [{"mal_id": 2, "status": "completed", "at": at}] * 3   # 20 years old
               + [{"mal_id": 3, "status": "completed", "at": dt.datetime(2000, 1, 1, tzinfo=dt.UTC)}]
               + [{"mal_id": 4, "status": "plan_to_watch", "at": at}] * 5)   # says nothing
    mix = age_mix(entries, years.get, 2026)
    assert mix is not None and mix.share.sum() == pytest.approx(1.0)
    assert mix.share[age_bucket(1)] == pytest.approx(0.6)
    assert mix.share[age_bucket(20)] == pytest.approx(0.3)
    assert mix.share[age_bucket(2)] == pytest.approx(0.1)
    assert mix.bucket(1) == age_bucket(2) and mix.bucket(99) is None   # aged from 2026
    assert age_mix(entries[:9], years.get, 2026) is None      # too few to say


def test_age_balance_brings_older_titles_back_for_a_back_catalogue_watcher(monkeypatch):
    from malrec import rank
    from malrec.config import settings
    years = {i: (2026 if i < 6 else 2008) for i in range(10)}
    # the six newest titles score highest; the user watches old and new alike
    cands = [rank.Candidate(mal_id=i, title=str(i), franchise_id=i, predicted=9 - 0.1 * i,
                            novelty=0.0, final=9 - 0.1 * i, row={"mal_genres": ["Drama"]})
             for i in range(10)]
    share = np.zeros(len(rank.AGE_EDGES) + 1)
    share[rank.age_bucket(0)] = share[rank.age_bucket(18)] = 0.5
    ages = rank.AgeMix(share, 2026, years.get)
    plain = rank.calibrated(cands, {"Drama": 1.0}, 0.7, 6)
    assert all(years[c.mal_id] == 2026 for c in plain)
    held = rank.calibrated(cands, {"Drama": 1.0}, 0.7, 6, ages, 1.0)
    assert sum(years[c.mal_id] == 2008 for c in held) >= 2     # traded against the key
    strict = rank.calibrated(cands, {"Drama": 1.0}, 0.7, 6, ages, 10.0)
    assert sum(years[c.mal_id] == 2008 for c in strict) == 3   # the user's half-and-half
    finals = [c.final for c in held]
    assert finals == sorted(finals, reverse=True)       # still ordered by the key
    monkeypatch.setattr(settings(), "age_calibration", 0.0)
    assert [c.mal_id for c in rank.rerank(cands, 0.0, 0.0, 6, scale_novelty=False,
                                          profile={"Drama": 1.0}, ages=ages)] == \
        [c.mal_id for c in plain]                       # off by default


def test_ranker_sees_age_and_the_users_age_taste_not_the_year():
    import datetime as dt
    from types import SimpleNamespace

    from malrec.rank import age_bucket
    from malrec.recsys import ltr
    assert "year" not in ltr.FEATURES and set(ltr.AGE_FEATURES) <= set(ltr.FEATURES)
    store = SimpleNamespace(rows={1: {"season_year": 2010}, 2: {"season_year": 2024}})
    at = dt.datetime(2025, 1, 1, tzinfo=dt.UTC)
    entries = ([{"mal_id": 1, "score": 9, "status": "completed", "at": at}] * 3
               + [{"mal_id": 2, "score": 6, "status": "completed", "at": at}])
    t = ltr.age_taste(entries, store, 2026)
    old, new = age_bucket(15), age_bucket(1)
    assert t.share[old] == pytest.approx(0.75) and t.share[new] == pytest.approx(0.25)
    assert t.lift[old] > 0 > t.lift[new]                 # rates the older ones higher
    assert t.ref_year == 2026


def test_ranker_features_do_not_move_with_the_users_calibration():
    """Trained under the identity calibration, the ranker must see the same
    numbers for an account with its own line (audit P1-1)."""
    from types import SimpleNamespace

    from malrec.rank import OrderTerms
    from malrec.recsys import ltr
    raw = np.array([8.0, 7.0, 6.5, 5.0])
    rel = np.array([0.2, 0.0, -0.1, 0.3])
    popz = np.array([1.0, -0.5, 0.0, -0.5])

    def features_for(a, b):
        shown = np.clip(a * raw + b, 1, 10)
        pop = 0.3 * float((shown + rel).std()) * popz      # as rank.order_terms forms it
        terms = OrderTerms(raw=raw, ok=np.ones(4, dtype=bool), shown=shown, z=rel, rel=rel,
                           pop=pop, mix=np.zeros(4), risk=np.zeros(4), key=shown + rel + pop,
                           lam=0.5)

        class M:
            calibration = (a, b)
            um = SimpleNamespace(inner=None, predict=lambda ids: raw[:len(ids)])

            def risk_parts(self, ids, familiar):
                n = len(ids)                               # scorer.risk_parts: x slope
                return {"long": np.zeros(n), "disagree": a * np.full(n, 0.4),
                        "unfamiliar": np.zeros(n), "acclaim": a * np.full(n, 0.2)}
        return ltr.features(M(), terms, [0, 1, 2, 3], [1, 2, 3, 4], set(), {}, 50,
                            _item_store({}))
    assert np.allclose(features_for(0.64, 2.9), features_for(1.0, 0.0))
    assert not np.allclose(features_for(0.64, 2.9)[:, 0], np.clip(0.64 * raw + 2.9, 1, 10))


# ------------------------------------------------------- series, franchises --

def _relations():
    both = [("sequel", "prequel"), ("side_story", "parent_story"), ("summary", "full_story"),
            ("spin_off", "parent_story")]
    rel = []
    for a, b, (t, back) in [
            (1, 2, both[0]), (1, 3, both[1]),                   # Monogatari: 2 parts, a side story
            (10, 11, both[0]),                                  # Nisekoi
            (1, 99, both[1]), (10, 99, both[1]),                # the crossover short
            (20, 21, both[0]), (21, 22, both[0]), (20, 23, both[1]), (23, 24, both[2]),
            (20, 30, both[3]), (30, 31, both[0]),               # Gintama, its film, a recap; a spin-off
            (1, 40, both[3]), (10, 40, both[3])]:               # a spin-off of both shows
        rel += [(a, b, t), (b, a, back)]
    return rel + [(1, 50, "other"), (50, 1, "other")]


def test_a_crossover_attaches_to_one_series_and_bridges_none():
    from malrec.recsys.series import groups
    series, franchise = groups(range(1, 100), _relations())
    assert series[2] == series[3] == series[1] and series[11] == series[10]
    assert series[1] != series[10] and franchise[1] != franchise[10]   # not one franchise
    assert series[99] in (series[1], series[10])
    assert len({series[m] for m in (20, 21, 22, 23, 24)}) == 1     # recap of the film too
    assert series[30] == series[31] != series[20]                 # a spin-off: own series ...
    assert franchise[30] == franchise[20]                         # ... same franchise
    assert franchise[40] in (franchise[1], franchise[10])         # a crossover spin-off
    assert series[50] == 50                                       # 'other' links nothing


def test_a_long_series_counts_less_than_its_entries():
    from malrec.recsys.series import shares
    series = {m: 20 for m in range(20, 33)}                       # 13 entries of one show
    w = shares(list(range(20, 33)) + [5], series, 0.5)
    assert w[5] == 1.0 and w[20] == pytest.approx(13 ** -0.5)
    assert sum(w[m] for m in range(20, 33)) == pytest.approx(13 ** 0.5)
    assert shares([20, 21], series, 0.0) == {20: 1.0, 21: 1.0}


def test_profile_genres_need_several_series():
    from malrec.recsys.series import genre_lifts
    gintama = [{"mal_id": m, "score": 10, "mal_genres": ["Samurai", "Comedy"]} for m in range(20, 33)]
    other = [{"mal_id": m, "score": 7, "mal_genres": ["Comedy"]} for m in range(40, 45)]
    other.append({"mal_id": 45, "score": 6, "mal_genres": ["Samurai"]})
    series = {m: 20 for m in range(20, 33)}
    genres = {g["genre"]: g for g in genre_lifts(gintama + other, series)}
    assert "Samurai" not in genres                                # two series: one show's taste
    assert "Comedy" in genres and genres["Comedy"]["n"] == 18


def test_a_new_setting_at_its_neutral_value_keeps_stored_rankers_current(monkeypatch):
    from malrec.config import settings
    from malrec.recsys import ltr
    before = ltr.fingerprint()
    monkeypatch.setattr(ltr, "FINGERPRINT_SETTINGS",
                        tuple(k for k in ltr.FINGERPRINT_SETTINGS if k != "ranker_skip_backlog"))
    assert ltr.fingerprint() == before                 # as it was before the setting existed
    monkeypatch.undo()
    monkeypatch.setattr(settings(), "ranker_skip_backlog", 20)
    assert ltr.fingerprint() != before                 # switched on: rankers must be retrained


def test_an_unscored_drop_is_a_candidate_of_the_training_query(monkeypatch):
    """A title dropped after the cutoff ranks below one never watched, with a
    score or without (ranker_unscored_drops); off, it was no candidate."""
    import datetime as dt
    from types import SimpleNamespace

    from malrec.config import settings
    from malrec.recsys import ltr, parallel
    day = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
    es = [{"mal_id": m, "score": 8, "status": "completed", "at": day + dt.timedelta(days=m)}
          for m in range(1, 31)]
    es += [{"mal_id": m, "score": 0, "status": st, "at": day + dt.timedelta(days=at)}
           for m, st, at in ((50, "dropped", 40), (51, "watching", 40), (52, "dropped", 1))]
    work = []

    def queries(fn, items, state):
        work.extend(items)
        return [None] * len(items)

    monkeypatch.setattr(parallel, "run", queries)
    monkeypatch.setattr(ltr, "_fit_ranker", lambda *a: None)
    store = SimpleNamespace(rows={m: {} for m in range(1, 60)})
    for on in (False, True):
        monkeypatch.setattr(settings(), "ranker_unscored_drops", on)
        work.clear()
        ltr.train_tabs(None, None, store, {"safe_bets": (list(range(1, 60)), None)},
                       {u: es for u in range(20)})       # some draw a budget the list has
        assert work and all(50 in w.dropped and 51 not in w.dropped for w in work)
        for w in work:
            assert (50 in w.listed) is not on          # dropped after the cutoff
            assert 51 in w.listed and 52 in w.listed   # watching it; dropped long before
            y = ltr._labels([50, 58, *w.test], w.test, w.mean, None, 0.25, w.dropped)
            assert y[0] < y[1] < y[2]


def test_a_learned_order_of_several_rankers(monkeypatch):
    """config.ranker_members rankers, each stopped early on another fifth of
    the users, read as their mean; a user stays in their fifth whoever joins."""
    from malrec.config import Settings
    from malrec.recsys import ltr
    assert {ltr.fold(u) for u in range(200)} == set(range(ltr.FOLDS))
    cfg = Settings(_env_file=None, ranker_members=3)
    monkeypatch.setattr(ltr, "settings", lambda: cfg)
    rng = np.random.default_rng(0)
    Xs = [rng.normal(size=(60, 2)).astype(np.float32) for _ in range(120)]
    q = ltr._Queries([], None, {}, 0.0, Xs=list(Xs))
    for u, x in enumerate(Xs):
        q.ys.append((x[:, 0] > 0.8).astype(int))
        q.groups.append(60)
        q.qusers.append(u // 2)
    r = ltr._fit_ranker(q, "safe_bets", ["a", "b"], 0.0, 0.0)
    assert len(r.models) == len(r.meta["trees"]) == 3 and len(set(r.models)) == 3
    alone = [ltr.OrderRanker([m], r.meta).predict(Xs[0]) for m in r.models]
    assert np.allclose(r.predict(Xs[0]), np.mean(alone, axis=0))
    again = ltr.OrderRanker.loads(r.dumps())
    assert np.array_equal(again.predict(Xs[0]), r.predict(Xs[0]))
    assert np.corrcoef(r.predict(Xs[0]), Xs[0][:, 0])[0, 1] > 0.7


def test_removed_settings_keep_the_stored_rankers_current():
    """The rankers trained since 2027-01-01 carry this fingerprint of the
    deployed settings: removing the switched-off ones must not retire them.
    Change it together with a setting that retrains the rankers."""
    from malrec.config import Settings
    from malrec.recsys import ltr
    cfg = Settings(_env_file=None)
    from unittest import mock
    with mock.patch.object(ltr, "settings", lambda: cfg):
        assert ltr.fingerprint() == "ef230a9206bf"


def test_age_aim_scales_this_years_share():
    from malrec.rank import AgeMix, age_aim
    mix = AgeMix(np.array([0.6, 0.2, 0.1, 0.1, 0.0]), 2026, lambda m: None)
    assert age_aim(mix, 1.0) is mix
    aim = age_aim(mix, 0.5)
    assert aim.share.sum() == pytest.approx(1.0)
    assert aim.share[0] == pytest.approx(0.3 / 0.7)
    assert aim.share[1] / aim.share[2] == pytest.approx(2.0)
    assert age_aim(AgeMix(np.array([1.0, 0, 0, 0, 0]), 2026, lambda m: None), 0.0).share[0] == 1.0


def test_the_report_tells_a_new_series_from_a_known_one():
    """report.new_series_mask: a sequel of a series started before the cutoff
    is not a new series; a series begun inside the test counts once."""
    import datetime as dt

    from malrec.report import new_series_mask
    t0 = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    series = {1: 10, 2: 10, 3: 30, 4: 30, 5: 50}
    entries = [{"mal_id": 1, "status": "completed", "at": t0},
               {"mal_id": 5, "status": "plan_to_watch", "at": t0}]
    test = [{"mal_id": m} for m in (2, 3, 4, 5, 6)]
    got = new_series_mask(test, entries, t0 + dt.timedelta(days=1), series)
    # 2 continues series 10; 3 starts series 30, 4 continues it; 5 was only
    # planned; 6 has no series row
    assert got.tolist() == [False, True, False, True, True]


def test_the_ranker_can_see_the_population_models_parts(monkeypatch):
    """ltr.SIGNAL_FEATURES (config.ranker_signal_features): the fold-in's
    parts as columns, the two relevance parts z-scored over the shortlist,
    for the tabs named; the others, and every tab when it is off, train on
    FEATURES as before."""
    from types import SimpleNamespace

    from malrec.config import settings
    from malrec.rank import OrderTerms
    from malrec.recsys import ltr
    monkeypatch.setattr(settings(), "ranker_signal_features", "")
    assert ltr.feature_names("safe_bets") == ltr.FEATURES
    monkeypatch.setattr(settings(), "ranker_signal_features", "all")
    assert all(ltr.feature_names(t)[-len(ltr.SIGNAL_FEATURES):] == ltr.SIGNAL_FEATURES
               for t in ltr.SURFACES)
    monkeypatch.setattr(settings(), "ranker_signal_features", "nope")
    with pytest.raises(ValueError):
        ltr.feature_names("safe_bets")
    monkeypatch.setattr(settings(), "ranker_signal_features", "safe_bets")
    assert ltr.feature_names("hidden_gems") == ltr.FEATURES
    names = ltr.feature_names("safe_bets")
    assert names[-len(ltr.SIGNAL_FEATURES):] == ltr.SIGNAL_FEATURES
    fold = SimpleNamespace(
        signals=lambda ids: {"knn": np.array([0.5, -0.2, 0.0]), "mf": np.array([0.1, 0.2, 0.3]),
                             "rel": np.array([1.0, 2.0, 3.0])},
        ease_scores=lambda ids: np.array([np.nan, 1.0, 3.0]),
        evidence=lambda ids: np.array([0.0, 1.0, np.e - 1]))

    class M:
        calibration = (1.0, 0.0)
        um = SimpleNamespace(inner=None, predict=lambda ids: np.full(len(ids), 7.0), fold=fold)

        def risk_parts(self, ids, familiar):
            return {k: np.zeros(len(ids)) for k in ("long", "disagree", "unfamiliar", "acclaim")}
    z = np.zeros(3)
    terms = OrderTerms(raw=np.full(3, 7.0), ok=np.ones(3, dtype=bool), shown=np.full(3, 7.0),
                       z=z, rel=z, pop=z, mix=z, risk=z, key=np.array([3.0, 2.0, 1.0]), lam=0.5)
    X = ltr.features(M(), terms, [0, 1, 2], [1, 2, 3], set(), {}, 50, _item_store({}),
                     names=names)
    col = {n: X[:, k] for k, n in enumerate(names)}
    assert np.allclose(col["sig_knn"], [0.5, -0.2, 0.0])
    assert np.allclose(col["sig_evidence"], [0.0, np.log(2), 1.0])
    assert np.allclose(col["sig_cooc"], [-1.2247, 0.0, 1.2247], atol=1e-4)
    assert col["sig_ease"][0] == col["sig_ease"][1] < col["sig_ease"][2]   # unmodelled: the floor


def test_a_title_counts_as_aired_from_its_start_date():
    """ltr.aired_by (config.ranker_aired_only, the benchmark's AIRED_ONLY):
    what a tab could have shown at a cutoff."""
    import datetime as dt

    from malrec.recsys import ltr
    day = dt.date(2025, 3, 1)
    assert ltr.aired_by(dt.date(2025, 3, 1), 2025, day)
    assert not ltr.aired_by(dt.date(2025, 4, 1), 2025, day)
    assert ltr.aired_by(None, 2024, day) and not ltr.aired_by(None, 2025, day)
    assert not ltr.aired_by(None, None, day)


def test_activity_is_popularity_as_it_stood_then(monkeypatch):
    """ltr.Activity (config.ranker_time_features): a title's share of the
    sample's watching before a moment and in the half year before it; a
    ranker that reads them cannot be served without them."""
    from types import SimpleNamespace

    from malrec.config import settings
    from malrec.recsys import ltr
    day = 86400.0
    act = ltr.Activity([1, 1, 1, 2, 2], [0, 10 * day, 300 * day, 290 * day, 295 * day])
    f = act.features([1, 2, 3], 296 * day)          # day 300 is still to come
    assert f["pop_then"][0] == f["pop_then"][1] == pytest.approx(np.log10(2.5 / 5))
    assert f["trend_then"][1] == pytest.approx(np.log10(2.5 / 3))
    assert f["trend_then"][0] == f["trend_then"][2] == pytest.approx(np.log10(0.5 / 3))
    now = ltr.ActivityNow({1: (2, 0), 2: (2, 2)})   # serving's counts at day 296
    for k, v in now.features([1, 2, 3]).items():
        assert v == pytest.approx(f[k])
    monkeypatch.setattr(settings(), "ranker_time_features", True)
    assert ltr.feature_names("safe_bets")[-2:] == ltr.TIME_FEATURES
    with pytest.raises(ValueError):
        ltr.features(SimpleNamespace(), SimpleNamespace(), [], [], set(), {}, 0,
                     SimpleNamespace(rows={}), names=ltr.feature_names("safe_bets"))


def test_training_windows_are_back_to_back_and_newest_first(monkeypatch):
    """ltr.train_windows (ranker_train_window_days, ranker_train_windows):
    every training query at one moment; none set, each user's own split."""
    import datetime as dt

    from malrec.config import settings
    from malrec.recsys import ltr
    end = dt.datetime(2026, 4, 11, tzinfo=dt.UTC)
    assert ltr.train_windows(end) is None
    monkeypatch.setattr(settings(), "ranker_train_window_days", 100)
    assert ltr.train_windows(end) == [(end - dt.timedelta(days=100), end)]
    monkeypatch.setattr(settings(), "ranker_train_windows", 3)
    w = ltr.train_windows(end)
    assert [b - a for a, b in w] == [dt.timedelta(days=100)] * 3
    assert w[0][1] == end and all(w[k + 1][1] == w[k][0] for k in range(2))


def test_short_lists_take_safe_bets_learned_order_whole(monkeypatch):
    """ltr.mix_weight: below order_ranker_short ratings Safe Bets' learned
    order has the whole share; longer lists and the other tabs keep theirs,
    and a tab switched off stays off."""
    from malrec.config import settings
    from malrec.recsys import ltr
    cfg = settings()
    monkeypatch.setattr(cfg, "order_ranker_weight", 0.5)
    monkeypatch.setattr(cfg, "discover_ranker_weight", 0.75)
    monkeypatch.setattr(cfg, "order_ranker_short", 0)        # off
    assert ltr.mix_weight("safe_bets", 10) == 0.5
    monkeypatch.setattr(cfg, "order_ranker_short", 40)
    assert ltr.mix_weight("safe_bets", 39) == 1.0
    assert ltr.mix_weight("safe_bets", 40) == 0.5
    assert ltr.mix_weight("discover", 10) == 0.75
    monkeypatch.setattr(cfg, "order_ranker_weight", 0.0)
    assert ltr.mix_weight("safe_bets", 10) == 0.0


def test_one_discovery_tab_takes_every_third_slot_from_hidden_gems(monkeypatch):
    """config.discover_gems_every: Discover shows every Nth slot from Hidden
    Gems' own list (surfaces.interleave: nothing Safe Bets shows, nothing
    twice, the other list filling in when one runs out), Hidden Gems is no
    tab of its own, and its learned order still trains."""
    from malrec import surfaces
    from malrec.config import settings
    from malrec.recsys import ltr
    cfg = settings()
    monkeypatch.setattr(cfg, "gems_ranker_weight", 1.0)
    monkeypatch.setattr(cfg, "discover_gems_every", 0)
    assert "hidden_gems" in surfaces.shown_surfaces()
    monkeypatch.setattr(cfg, "discover_gems_every", 3)
    assert "hidden_gems" not in surfaces.shown_surfaces()
    assert "discover" in surfaces.shown_surfaces()
    assert "hidden_gems" in ltr.enabled_surfaces()
    disc, gems = [1, 2, 3, 4, 5], [9, 3, 8, 7]
    assert surfaces.interleave(disc, gems, set(), 3, 60) == [1, 2, 9, 3, 4, 8, 5, 7]
    assert surfaces.interleave(disc, gems, {9}, 3, 5) == [1, 2, 3, 4, 5]
    assert surfaces.interleave([], gems, set(), 3, 60) == gems
