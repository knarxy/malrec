"""The prediction paths read the item store's columns instead of building a
row per title (ItemStore.content, features.vectorise_store): the same
numbers as the row path, to the bit - -0.0, NaN and every setting included."""
from __future__ import annotations

import math

import numpy as np
import pytest

from malrec.features import Vocabulary, _or_zero, vectorise, vectorise_store
from malrec.recsys import hybrid
from malrec.recsys.items import ItemStore
from malrec.recsys.scorer import DEMOGRAPHICS, is_long_series


def bits(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.uint64)


def same(a, b) -> bool:
    """Equal to the bit (np.array_equal calls -0.0 and 0.0 equal)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and np.array_equal(bits(a), bits(b))


def _store() -> ItemStore:
    rng = np.random.default_rng(7)
    genres = ["Action", "Drama", "Shounen", "Seinen", "Comedy", "Romance"]
    rows = {}
    for m in range(1, 61):
        tags = [f"t{k}" for k in rng.choice(12, rng.integers(0, 5), replace=False)]
        ranks = [int(x) for x in rng.integers(40, 100, len(tags))]
        if m % 7 == 0 and tags:                   # a name twice: the last rank counts
            tags, ranks = tags + [tags[0]], ranks + [41]
        rows[m] = {
            "mal_id": m, "title": f"T{m}",
            "mal_genres": list(rng.choice(genres, rng.integers(0, 4), replace=False)),
            "mal_studios": [f"s{m % 4}"] if m % 5 else [],
            "source": ["manga", "original", None][m % 3], "media_type": ["tv", "movie"][m % 2],
            "rating": "pg_13", "num_episodes": [0, 12, 24, 50, 100, None][m % 6],
            "season_year": None if m % 11 == 0 else 1990 + m % 30,
            "status": "currently_airing" if m % 4 == 0 else "finished_airing",
            "mal_mean": None if m % 13 == 0 else float(rng.uniform(5, 9)),
            "mal_popularity": None if m % 17 == 0 else int(rng.integers(1, 20000)),
            "mal_num_scoring_users": int(rng.integers(0, 10 ** 6)),
            "al_average_score": None if m % 9 == 0 else int(rng.integers(40, 90)),
            "al_favourites": int(rng.integers(0, 5000)),
            "tag_names": tags, "tag_ranks": ranks,
            "staff_ids": [m % 5, 10 + m % 3], "staff_roles": ["Director", "Script"],
            "staff_names": [f"d{m % 5}", f"w{m % 3}"],
            "drop_c": 0.0 if m % 3 == 0 else float(rng.normal()),
            "polar_c": float(rng.normal()), "format_class": "main",
        }
    vec_ids = [m for m in rows if m % 4]
    vecs = rng.normal(size=(len(vec_ids), 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    store = ItemStore(rows=rows, vec_ids=np.array(vec_ids), vecs=vecs,
                      vec_index={m: i for i, m in enumerate(vec_ids)})
    store._index_staff()
    return store


@pytest.mark.parametrize("content_staff", [False, True])
@pytest.mark.parametrize("use_aff", [False, True])
def test_vectorise_store_is_the_row_path(monkeypatch, content_staff, use_aff):
    from malrec.config import settings
    from malrec.features import build_vocabulary
    cfg = settings()
    monkeypatch.setattr(cfg, "content_staff", content_staff)
    monkeypatch.setattr(cfg, "use_affinity_features", use_aff)
    store = _store()
    taste = np.random.default_rng(3).normal(size=8)
    train = store.user_rows(list(range(1, 31)), taste)
    vocab = build_vocabulary(train)
    vocab = Vocabulary(vocab.cats, vocab.tags,
                       ("drop_c", "polar_c", "staff_aff", "age_y", "aff_mal", "tag_cosine"))
    items = [5, 999, *range(1, 61), 3, 1234]           # unknown ids and a repeat
    staff = np.random.default_rng(5).normal(size=len(items))
    staff[7] = -0.0
    rows = store.user_rows(items, taste, staff_aff=staff)
    ids = [m for m in items if m in store.rows]
    cos = np.array([r["tag_cosine"] for r in rows])
    st = np.array([float(staff[k]) for k, m in enumerate(items) if m in store.rows])
    assert same(vectorise_store(store, ids, vocab, cos, st), vectorise(rows, vocab))


def test_or_zero_is_python_or():
    v = np.array([-0.0, 0.0, 1.5, math.nan, -2.0])
    assert same(_or_zero(v), [x or 0.0 for x in v.tolist()])


def test_stack_matrix_is_the_row_path():
    store = _store()
    items = [999, *range(1, 61), 7]
    rng = np.random.default_rng(1)
    sig = {k: rng.normal(size=len(items)) for k in ("bias", "knn", "mf", "support", "known",
                                                   "staff", "tag_cos")}

    def val(m, key, default):
        return (store.rows.get(m) or {}).get(key) or default
    old = np.column_stack(
        [sig["bias"], sig["knn"], sig["mf"], sig["support"], sig["known"],
         np.array([val(m, "mal_mean", 7.5) - 7.5 for m in items]),
         np.array([(val(m, "al_average_score", 75) - 75) / 10 for m in items]),
         np.array([math.log10(max(val(m, "mal_popularity", 5000), 1)) - 3 for m in items]),
         sig["knn"] * sig["support"],
         np.array([val(m, "drop_c", 0.0) for m in items], dtype=float),
         np.array([val(m, "polar_c", 0.0) for m in items], dtype=float), sig["staff"]])
    new = hybrid.stack_matrix(sig, items, store, ("drop", "polar", "staff"))
    assert same(new, old)


def test_risk_columns_are_the_row_path():
    store = _store()
    ids = [999, *range(1, 61)]
    for year in (2024, 2026):
        flags = store.long_series(year)[store.positions(ids)]
        assert flags.tolist() == [is_long_series(store.rows.get(m) or {}, year) for m in ids]
    familiar = {"Action", "Comedy"}
    genres, n = store.content().genres, len(store.rows)
    new = [float(k < n and not genres[k] <= frozenset(familiar))
           for k in store.positions(ids).tolist()]
    old = [float(any(g not in DEMOGRAPHICS and g not in familiar
                     for g in ((store.rows.get(m) or {}).get("mal_genres") or []))) for m in ids]
    assert new == old


def test_changed_rows_are_read_again():
    store = _store()
    before = store.content().num.copy()
    store.rows[1]["mal_mean"] = 9.5
    store.changed()
    assert store.content().num[0, 0] == 2.0 and before[0, 0] != 2.0


def test_memo_never_hands_out_a_writable_array():
    class M:
        pass
    m = M()
    a = hybrid._memo(m, ("t",), [1, 2], lambda: np.arange(3.0))
    assert hybrid._memo(m, ("t",), [1, 2], lambda: np.zeros(3)) is a
    with pytest.raises(ValueError):
        a[0] = 1.0


# ---------------------------------------------- the real model, if there is one --

@pytest.fixture(scope="module")
def live():
    from malrec.db import scalar
    try:
        scalar("SELECT 1")
        from malrec.recsys.service import active_global, item_store
        gm = active_global()
    except Exception as e:                      # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    if gm is None:
        pytest.skip("no active population model")
    return gm, item_store()


def _slow_predict(um, items):
    out = np.full(len(items), np.nan)
    src = um.inner if um.inner is not None else um
    rows = src.rows(items)
    pos = {m: k for k, m in enumerate(items)}
    for r, v in zip(rows, um._predict_known(rows)):
        out[pos[r["mal_id"]]] = v
    return out


def test_user_models_predict_as_the_row_path(live):
    from malrec.recsys.hybrid import Example, fit_user
    from malrec.recsys.ltr import stacker_lists
    from malrec.recsys.service import blend_mode, blend_opts
    gm, store = live
    lists = stacker_lists(40)
    pool = [m for m, r in store.rows.items() if r.get("format_class") == "main"][:1500]
    pool += [999_999_999]
    checked = 0
    for u in sorted(lists)[:6]:
        sc = [Example(e["mal_id"], float(e["score"]), 1.0, e["at"])
              for e in lists[u] if e["score"] > 0][:150]
        if len(sc) < 20:
            continue
        um = fit_user(gm.pop, gm.stacker, store, sc, [], mode=blend_mode(len(sc)),
                      blend_of="personal", **blend_opts())
        assert same(um.predict(pool), _slow_predict(um, pool))
        if um.inner is not None and um.inner.vocab is not None:
            st, pe = um.predict_parts(pool)
            rows = um.inner.rows(pool)
            ok = [k for k, m in enumerate(pool) if m in store.rows]
            assert same(st[ok], um.stack([r["mal_id"] for r in rows]))
            assert same(pe[ok], um.inner._predict_known(rows))
        checked += 1
    assert checked


@pytest.fixture(scope="module")
def db():
    from malrec.db import scalar
    try:
        scalar("SELECT 1")
    except Exception as e:                      # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    return True


def test_copy_columns_reads_what_the_row_stream_does(db):
    from malrec.db import copy_columns, stream
    sql = ("SELECT g::int, (g % 11 - 3)::smallint,"
           " CASE WHEN g % 7 = 0 THEN 'NaN'::float8 ELSE (g / 3.0 - 400)::float8 END"
           " FROM generate_series(1, 5000) g ORDER BY g")
    cols = copy_columns(sql, [("a", ">i4"), ("b", ">i2"), ("c", ">f8")])
    rows = list(stream(sql))
    assert cols["a"].dtype == np.int32 and cols["a"].tolist() == [r[0] for r in rows]
    assert cols["b"].dtype == np.int16 and cols["b"].tolist() == [r[1] for r in rows]
    c, ref = cols["c"], np.array([r[2] for r in rows])
    assert np.array_equal(np.isnan(c), np.isnan(ref))
    assert same(c[~np.isnan(c)], ref[~np.isnan(ref)])
    with pytest.raises(ValueError):
        copy_columns("SELECT NULL::int", [("a", ">i4")])
    assert copy_columns("SELECT 1 WHERE false", [("a", ">i4")])["a"].tolist() == []


def test_lookup_arrays_are_the_dict_lookups():
    from malrec.recsys.cf import positions
    store = _store()

    class Model:
        def __init__(self):
            self.index = {m: k for k, m in enumerate(sorted(store.rows, reverse=True))}
    model = Model()
    ids = [5, -3, 0, 999_999_999, 60, 61, *range(1, 61), 5]
    assert positions(model, "index", ids).tolist() == [model.index.get(m, -1) for m in ids]
    assert positions(model, "index", []).tolist() == []
    pos, n = store.content().pos, len(store.rows)
    assert store.positions(ids).tolist() == [pos.get(m, n) for m in ids]


def test_age_bucket_is_searchsorted():
    from malrec.rank import AGE_EDGES, age_bucket
    for age in (-3.0, 0.0, 1.9, 2.0, 2.1, 4.99, 5, 10, 19.5, 20, 35.0, math.nan, math.inf):
        assert age_bucket(age) == int(np.searchsorted(AGE_EDGES, max(age, 0.0), side="right"))


def test_label_clip_is_np_clip():
    from malrec.recsys.ltr import IPS_MAX_LABEL, _clip_label
    for x in (-5, 0, 1, 2, IPS_MAX_LABEL - 1, IPS_MAX_LABEL, IPS_MAX_LABEL + 7):
        assert _clip_label(x) == int(np.clip(x, 1, IPS_MAX_LABEL))
