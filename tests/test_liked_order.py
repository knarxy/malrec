"""Safe Bets by "liked" (2026-12-05): the order's shift toward the
prediction (rank.liked_shift), This Season's later seasons scored as where
their series starts (surfaces.season_sequels / as_sequels), and the stored
deep-cut flag read as of today (surfaces.current_reasons)."""
from __future__ import annotations

import numpy as np
import pytest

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


def test_a_series_the_user_is_into_goes_on_instead_of_starting():
    """"Start with Bunny Girl Senpai" for someone who had it on hold
    (2026-12-27): also when the named part's prequel is finished."""
    from malrec.db import execute, scalar
    from malrec.ingest.store import get_or_create_user
    try:
        scalar("SELECT 1")
    except Exception as e:                      # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    name, base = "malrec_t_begun", 1_900_000_000       # ids no title has
    uid = get_or_create_user(name)
    try:
        for k, status in enumerate(("watching", "on_hold", "plan_to_watch")):
            execute("INSERT INTO list_entry (user_id, mal_id, status) VALUES (%s, %s, %s)",
                    (uid, base + k, status))
        # 4 follows a finished part, 5 one that is only planned
        execute("INSERT INTO list_entry (user_id, mal_id, status) VALUES (%s, %s, 'completed')",
                (uid, base + 10))
        execute("INSERT INTO relation (src, dst, relation_type, provider) VALUES"
                " (%s, %s, 'prequel', 'mal'), (%s, %s, 'prequel', 'mal')",
                (base + 4, base + 10, base + 5, base + 2))
        items = [{"reasons": [{"kind": "starts_with", "mal_id": base + k}, {"kind": "deep_cut"}]}
                 for k in range(6)] + [{"reasons": None}]
        surfaces.mark_begun(uid, items)
        assert [it["reasons"][0]["begun"] for it in items[:6]] == [
            True, True, False, False, True, False]
        assert "begun" not in items[0]["reasons"][1]
    finally:
        execute("DELETE FROM relation WHERE src BETWEEN %s AND %s", (base, base + 99))
        execute("DELETE FROM app_user WHERE mal_username=%s", (name,))


def test_the_panel_names_the_score_for_the_part_before():
    """SNAFU Climax! read "your ratings lean against it" for someone with an
    8 on the season before (2026-12-27)."""
    from malrec.db import execute, scalar
    from malrec.ingest.store import get_or_create_user
    try:
        scalar("SELECT 1")
    except Exception as e:                      # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    name, base = "malrec_t_previous", 1_900_000_100
    uid = get_or_create_user(name)
    try:
        # 9 follows a film rated higher (1) and a season (2); 8 follows a part
        # without a score (3); 7 is a side story of 2
        for k, media, status, score in ((1, "ova", "completed", 10), (2, "tv", "dropped", 8),
                                        (3, "tv", "completed", 0)):
            execute("INSERT INTO anime (mal_id, title, title_en, media_type) VALUES (%s, %s, %s, %s)",
                    (base + k, f"Part {k}", f"The Part {k}", media))
            execute("INSERT INTO list_entry (user_id, mal_id, status, score) VALUES (%s, %s, %s, %s)",
                    (uid, base + k, status, score))
        for src, dst, kind in ((1, 9, "sequel"), (2, 9, "sequel"), (3, 8, "sequel"),
                               (2, 7, "side_story")):
            execute("INSERT INTO relation (src, dst, relation_type, provider)"
                    " VALUES (%s, %s, %s, 'mal')", (base + src, base + dst, kind))
        part = {"mal_id": base + 2, "title": "Part 2", "title_en": "The Part 2", "your_score": 8}
        assert surfaces.previous_part(uid, base + 9) == {**part, "relation": "sequel"}
        assert surfaces.previous_part(uid, base + 7) == {**part, "relation": "side_story"}
        assert surfaces.previous_part(uid, base + 8) is None
    finally:
        execute("DELETE FROM relation WHERE src BETWEEN %s AND %s", (base, base + 99))
        execute("DELETE FROM anime WHERE mal_id BETWEEN %s AND %s", (base, base + 99))
        execute("DELETE FROM app_user WHERE mal_username=%s", (name,))


def test_the_panel_ends_on_the_score_up_next_shows(monkeypatch):
    """Up Next counts the score for the part before in for half; the panel
    stopped at the model's 7.57 under a card that said 7.7."""
    monkeypatch.setattr(surfaces, "sequel_deltas",
                        lambda: {"pairs": {(23847, 39547): (-20.0, 80)}, "global": 0.0})
    part = {"mal_id": 23847, "title": "Season 2", "your_score": 8}
    card = [{"kind": "continues", "title": "Season 2", "your_score": 8}]
    step = surfaces.explain_anchor(7.57, part, card, 39547)
    assert step == {"delta": -0.2, "shown": pytest.approx(0.5 * 7.57 + 0.5 * 7.8, abs=0.01)}
    # no such step on the card: finished without a score, or after another part
    assert surfaces.explain_anchor(7.57, part, [{**card[0], "your_score": 0}], 39547) is None
    assert surfaces.explain_anchor(7.57, part, [{**card[0], "title": "Film"}], 39547) is None
    assert surfaces.explain_anchor(7.57, None, card, 39547) is None
    assert surfaces.explain_anchor(7.57, part, None, 39547) is None


def test_reasons_name_titles_in_english_as_the_cards_do(monkeypatch):
    calls = []
    monkeypatch.setattr(surfaces, "query", lambda sql, p=None: calls.append(sql) or [
        {"title": "Show", "title_en": "The Show"}])
    monkeypatch.setattr(surfaces, "_english", {"at": 0.0, "names": {}})
    reasons = [{"kind": "starts_with", "mal_id": 10, "title": "Show"},
               {"kind": "because_you_liked", "title": "Only Romaji", "your_score": 9.0},
               {"kind": "tags", "tags": ["x"]}]
    surfaces.add_title_en(reasons)
    assert [r.get("title_en") for r in reasons] == ["The Show", None, None]
    assert "title_en" not in reasons[2]
    surfaces.add_title_en(reasons)
    assert len(calls) == 1                       # looked up once a day, not per list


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
