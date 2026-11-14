"""recsys/next_order.py: Up Next's learned order - its features and that a
ranker fitted on queries where the fresh continuation is begun puts it
first."""
from __future__ import annotations

import datetime as dt

import numpy as np

from malrec.recsys import next_order

DAY = dt.date(2026, 4, 11).toordinal()
EPOCH = (DAY - 719163) * 86400.0


def cand(m, start_days_ago, prequel_days_ago, pscore=8, model=7.5):
    return {"mal_id": m, "franchise": m, "final": model, "model": model,
            "at": EPOCH - prequel_days_ago * 86400.0, "members": 10_000,
            "start": DAY - start_days_ago, "pscore": float(pscore), "delta": -0.1,
            "mal_mean": 7.8}


def test_features_describe_freshness_and_the_prequel():
    X = next_order.features([cand(1, 10, 400), cand(2, 900, 30, pscore=0)], 7.0, 120, DAY)
    f = dict(zip(next_order.FEATURES, X.T))
    assert X.shape == (2, len(next_order.FEATURES))
    assert np.isclose(f["fresh_days"][0], np.log1p(10)) and f["fresh_rank"].tolist() == [0, 1]
    assert f["prequel_rank"].tolist() == [1, 0]
    assert f["prequel_rated"].tolist() == [1, 0] and f["prequel_lift"].tolist() == [1.0, 0.0]
    assert next_order.features([], 7.0, 1, DAY).shape == (0, len(next_order.FEATURES))


def test_the_ranker_learns_that_the_fresh_one_comes_first():
    rng = np.random.default_rng(0)
    Xs, ys, us = [], [], []
    for u in range(200):
        cs = [cand(k, int(rng.integers(0, 2000)), int(rng.integers(0, 2000)),
                   model=float(rng.normal(7.5, 0.5))) for k in range(6)]
        fresh = min(range(6), key=lambda k: DAY - cs[k]["start"])
        Xs.append(next_order.features(cs, 7.0, 100, DAY))
        ys.append(np.array([next_order.BEGAN if k == fresh else 0 for k in range(6)]))
        us.append(u)
    model = next_order.fit(Xs, ys, us)
    hits = 0
    for X, y in zip(Xs[:40], ys[:40]):
        hits += int(np.argmax(model.score(X)) == int(np.argmax(y)))
    assert hits >= 36
    assert model.meta["queries"] == 200


def test_queries_label_what_was_begun_and_liked_after_each_moment():
    """next_order.queries: a query per user and moment whose offer held a
    continuation begun in the half year after; liked (rated at least
    max(mean, 7)) above begun above the rest; a list too short is left out."""
    end = dt.datetime(2026, 4, 11, tzinfo=dt.UTC)
    w0 = end - dt.timedelta(days=182)

    def e(m, days_before_end, score=8, status="completed"):
        return {"mal_id": m, "score": score, "status": status,
                "at": end - dt.timedelta(days=days_before_end)}
    old = [e(100 + k, 400 + k) for k in range(6)]          # six ratings before both moments
    users = {1: old + [e(1, 100, 9), e(2, 50, 0, "watching")],
             2: old[:3]}                                  # too short a list
    offer = {1: (100, old[0]), 2: (101, old[1]), 3: (102, old[2])}
    asked = []

    def offer_of(hist, listed, day):
        asked.append(day)
        return offer if day == w0.date() else {}
    Xs, ys, us = next_order.queries(
        users, end, offer_of, lambda hist, w: object(),
        lambda scorer, off, fam: [cand(m, 30 * m, 100) for m in off], lambda hist: set())
    assert us == [1] and asked[0] == w0.date()
    assert ys[0].tolist() == [next_order.LIKED, next_order.BEGAN, 0]
    assert Xs[0].shape == (3, len(next_order.FEATURES))


def test_a_ranker_without_a_feature_reads_the_rest():
    rng = np.random.default_rng(1)
    Xs = [rng.normal(size=(5, len(next_order.FEATURES))).astype(np.float32) for _ in range(120)]
    ys = [np.array([1, 0, 0, 0, 0]) for _ in range(120)]
    model = next_order.fit(Xs, ys, list(range(120)), drop=("mal_mean",))
    assert "mal_mean" not in model.meta["features"]
    assert model.score(Xs[0]).shape == (5,)


def test_up_next_serves_the_learned_order_and_falls_back(monkeypatch):
    """surfaces._learned_continuations: the active ranker's order over the
    scored candidates; None (the fresh rule) while there is no ranker."""
    from types import SimpleNamespace

    from malrec import surfaces

    class Freshest:
        def score(self, X):
            return -X[:, next_order.FEATURES.index("fresh_days")]
    today = dt.date(2026, 11, 8)
    at = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    by_id = {m: {"after_id": 100 + m, "after_score": 8, "after_at": at, "mal_mean": 7.5,
                 "start_date": today - dt.timedelta(days=d), "members": 1000, "franchise_id": m}
             for m, d in ((1, 400), (2, 20), (3, 90))}
    cands = [SimpleNamespace(mal_id=m) for m in (1, 2, 3)]
    pred = {1: 8.0, 2: 7.0, 3: 7.5}
    monkeypatch.setattr(surfaces, "scalar", lambda *a, **k: 120)
    monkeypatch.setattr(next_order, "active", lambda: Freshest())
    assert surfaces._learned_continuations(1, cands, by_id, pred, None, 7.0, today) == [1, 2, 0]
    monkeypatch.setattr(next_order, "active", lambda: None)
    assert surfaces._learned_continuations(1, cands, by_id, pred, None, 7.0, today) is None
