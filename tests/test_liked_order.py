"""Safe Bets by "liked" (2026-12-05): the order's shift toward the
prediction (rank.liked_shift), This Season's later seasons scored as where
their series starts (surfaces.season_sequels / as_sequels), and the stored
deep-cut flag read as of today (surfaces.current_reasons)."""
from __future__ import annotations

import numpy as np

from malrec import surfaces
from malrec.rank import Candidate, OrderTerms, liked_shift


def _terms(key, shown):
    key, shown = np.asarray(key, float), np.asarray(shown, float)
    n = len(key)
    z = np.zeros(n)
    return OrderTerms(raw=shown, ok=np.ones(n, bool), shown=shown, z=z, rel=z, pop=z, mix=z,
                      risk=z, key=key.copy(), lam=1.0)


def test_liked_shift_orders_the_head_by_the_prediction_and_keeps_the_rest_below():
    key = [5.0, 4.0, 3.0, 2.0, 1.0, 0.5]
    shown = [6.0, 9.0, 7.0, 8.0, 9.5, 9.9]       # the two last: high, but past the head
    t = _terms(key, shown)
    new = t.key + liked_shift(t, 1.0, 4)
    assert list(np.argsort(-new)) == [1, 3, 2, 0, 4, 5]
    # the head keeps the key's mean and spread, and nothing below it climbs
    assert abs(new[:4].mean() - np.mean(key[:4])) < 1e-9
    assert new[4] < new[:4].min() and new[4] > new[5]
    half = t.key + liked_shift(t, 0.5, 4)
    assert half[0] > half[3]                    # at half the key still counts
    assert not liked_shift(t, 0.0, 4).any()


def _cand(mid, title, franchise=1):
    return Candidate(mal_id=mid, title=title, franchise_id=franchise, predicted=7.0,
                     novelty=0.2, final=7.0)


def test_season_sequels_score_a_later_season_as_where_the_series_starts(monkeypatch):
    found = [
        {"mal_id": 30, "franchise_id": 3, "title": "Show 3rd Season", "mal_mean": 8.9,
         "mal_popularity": 1200, "start_id": 10, "start_title": "Show",
         "start_mean": 8.1, "start_popularity": 200},
        {"mal_id": 31, "franchise_id": 3, "title": "Show Movie", "mal_mean": 8.0,
         "mal_popularity": 5000, "start_id": 10, "start_title": "Show",
         "start_mean": 8.1, "start_popularity": 200},           # the same start: once
        {"mal_id": 40, "franchise_id": 4, "title": "Other S2", "mal_mean": 7.0,
         "mal_popularity": 3000, "start_id": None, "start_title": None,
         "start_mean": None, "start_popularity": None},          # nothing left to start
        {"mal_id": 50, "franchise_id": 5, "title": "Gone S2", "mal_mean": 7.0,
         "mal_popularity": 3000, "start_id": 55, "start_title": "Gone",
         "start_mean": 7.0, "start_popularity": 900},            # franchise turned down
    ]
    monkeypatch.setattr(surfaces, "query", lambda *a, **k: found)
    rows = [{"mal_id": 1, "franchise_id": 1, "title": "New", "mal_mean": 7.5,
             "mal_popularity": 2000}]
    out, alias = surfaces.season_sequels(7, surfaces.SPECS["this_season"], rows,
                                         frozenset(), {5}, 2026, "fall")
    assert [r["mal_id"] for r in out] == [1, 10, 40]
    assert out[1]["title"] == "Show" and alias[10]["mal_id"] == 30

    a, b = _cand(10, "Show", 3), _cand(1, "New")
    a.reasons = [{"kind": "tags", "tags": ["x"]}]
    surfaces.as_sequels([a, b, a], alias)
    assert (a.mal_id, a.title) == (30, "Show 3rd Season")
    assert a.reasons[0] == {"kind": "starts_with", "mal_id": 10, "title": "Show"}
    assert [r["kind"] for r in a.reasons].count("starts_with") == 1
    assert b.mal_id == 1 and not b.reasons


def test_stored_deep_cut_flags_are_read_as_of_today():
    reasons = [{"kind": "tags", "tags": ["x"]}, {"kind": "deep_cut"}]
    assert surfaces.current_reasons(reasons, 1, frozenset({1})) == reasons
    assert surfaces.current_reasons(reasons, 2, frozenset({1})) == [reasons[0]]
    assert surfaces.current_reasons(None, 2, frozenset()) is None


def test_similar_titles_rank_by_cosine_from_the_store(monkeypatch):
    """/similar from the item store's tag vectors: the cosine pgvector's
    <=> gives, the title itself left out."""
    from types import SimpleNamespace

    from malrec import api
    from malrec.recsys import service
    V = np.array([[1, 0, 0], [2, 0.2, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=np.float32)
    ids = np.array([10, 11, 12, 13, 14])
    store = SimpleNamespace(vecs=V, vec_ids=ids, vec_index={int(m): k for k, m in enumerate(ids)})
    monkeypatch.setattr(service, "item_store", lambda: store)
    monkeypatch.setattr(api, "query", lambda sql, p: [
        {"mal_id": m, "title": f"t{m}", "mal_mean": 7.0, "picture_medium": None} for m in p[0]])
    out = api.similar_titles(10, 3)
    assert [r["mal_id"] for r in out] == [11, 13, 12]
    assert abs(out[1]["similarity"] - 1 / np.sqrt(2)) < 1e-6
    assert api.similar_titles(99, 3) == []
