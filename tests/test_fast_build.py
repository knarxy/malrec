"""The list rebuild's shortcuts (2026-11-16) give what the long way gave:
kNN reasons from the neighbours looked up among the rated, a build's
attribute groups computed once, its candidates read once, and the ridge
penalty from downdated Gram matrices; eligible_candidates walks the
prequel chains of all its titles in one query (036)."""
from __future__ import annotations

import numpy as np
import pytest


def _knn_reference(fold, mal_id, top=3):
    """knn_contributors as it was: every rated title against the row."""
    m = fold.model
    i = m.index.get(mal_id)
    if i is None or not len(fold.J):
        return []
    row = m.fitted_sim()[i]
    sims = dict(zip(row.indices.tolist(), row.data.tolist()))
    terms = [(int(m.items[j]), sims[j] * w * d)
             for j, w, d in zip(fold.J.tolist(), fold.w.tolist(), fold.d.tolist()) if j in sims]
    terms = [t for t in terms if t[1] > 0]
    terms.sort(key=lambda t: -t[1])
    return terms[:top]


def test_knn_reasons_are_the_full_scan():
    from malrec.recsys import cf
    rng = np.random.default_rng(3)
    u = rng.integers(0, 400, 30_000)
    i = rng.integers(0, 600, 30_000)
    keep = np.unique(np.column_stack([u, i]), axis=0, return_index=True)[1]
    u, i = u[keep], i[keep]
    s = rng.integers(1, 11, len(u)).astype(np.float64)
    m = cf.PopulationModel(cf.CFParams(mf_iters=2)).fit(u, i, s)
    rated = rng.choice(m.items, 120, replace=False)
    # whole scores: equal contributions, so ties are broken as before too
    fold = m.fold_in({int(x): float(rng.integers(1, 11)) for x in rated},
                     {int(x): float(rng.choice([0.5, 1.0])) for x in rated})
    for mid in m.items.tolist():
        for top in (3, 50):
            assert cf.knn_contributors(fold, mid, top) == _knn_reference(fold, mid, top)


def test_a_builds_tabs_share_the_attribute_groups(monkeypatch):
    """_user_groups(fresh=True) reads the list again and reuses the groups
    while it is the one they came from."""
    import malrec.db
    from malrec import taste
    from malrec.recsys import series
    entries = [{"mal_id": 1, "status": "completed", "score": 8, "episodes_watched": 12,
                "at": None}]
    made = []
    monkeypatch.setattr(malrec.db, "query", lambda sql, args=None: [dict(e) for e in entries])
    monkeypatch.setattr(taste, "catalogue", lambda ids: ({}, {}))
    monkeypatch.setattr(series, "series_of", dict)
    monkeypatch.setattr(taste, "genre_names", list)
    monkeypatch.setattr(taste, "attribute_groups",
                        lambda *a: made.append(1) or {"n": len(made)})
    monkeypatch.setattr(taste, "_groups_cache", {})
    first = taste._user_groups(7, fresh=True)
    assert taste._user_groups(7, fresh=True) is first and len(made) == 1
    entries[0]["score"] = 9                         # the list changed: computed again
    assert taste._user_groups(7, fresh=True) == {"n": 2}
    assert taste._user_groups(7) == {"n": 2} and len(made) == 2
    monkeypatch.setattr(taste, "GROUPS_TTL", -1)    # expired: computed again
    taste._user_groups(7)
    assert len(made) == 3


def test_the_penalty_search_on_columns_far_from_zero():
    """choose_alpha subtracts each fold's held-out rows from the list's Gram
    matrix; columns around 2,015 or 7.5 (years, scores) must not cost it the
    precision to pick what a fit per alpha picks."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    from malrec.model import RIDGE_ALPHAS, choose_alpha

    def slow(X, y, w):
        errs = []
        for a in RIDGE_ALPHAS:
            e = []
            for tr, te in KFold(10, shuffle=True, random_state=0).split(X):
                r = Ridge(alpha=a).fit(X[tr], y[tr], sample_weight=w[tr]).predict(X[te]) - y[te]
                e.append(float(np.average(r ** 2, weights=w[te])))
            errs.append(np.mean(e))
        return RIDGE_ALPHAS[int(np.argmin(errs))]

    rng = np.random.default_rng(5)
    for n, p in ((400, 60), (900, 150), (300, 280)):
        X = rng.normal(size=(n, p))
        X[:, 0] = rng.integers(1990, 2026, n)
        X[:, 1] = rng.normal(7.5, 0.6, n)
        X[:, 2:p // 2] = rng.random((n, p // 2 - 2)) < 0.1
        y = X @ (rng.normal(size=p) * 0.05) + rng.normal(scale=0.8, size=n)
        w = rng.uniform(0.05, 1.0, n)
        assert choose_alpha(X, y, w) == slow(X, y, w)


@pytest.fixture(scope="module")
def user_id():
    from malrec.config import settings
    from malrec.db import one, scalar
    try:
        scalar("SELECT 1")
    except Exception as e:                      # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    row = one("SELECT id FROM app_user WHERE mal_username = %s", (settings().malrec_user,))
    if not row:
        pytest.skip("no synced user")
    return row["id"]


def test_a_builds_candidates_are_each_tabs_own_query(user_id):
    """surfaces.Eligible: from one read of eligible_candidates the rows -
    keys, values and order - rank.retrieve and This Season's query give."""
    from malrec.db import query
    from malrec.rank import retrieve
    from malrec.surfaces import AIRING_WINDOW, SPECS, THIS_SEASON_SQL, Eligible, _current_season
    pool = Eligible(user_id)

    def same(a, b):
        assert [list(r.items()) for r in a] == [list(r.items()) for r in b]
    for s in ("safe_bets", "discover", "hidden_gems"):
        spec = SPECS[s]
        same(pool.retrieve(spec.min_scorers, spec.formats),
             retrieve(user_id, min_scorers=spec.min_scorers, media_types=spec.formats))
    spec = SPECS["this_season"]
    year, season = _current_season()
    same(pool.this_season(spec.min_scorers, spec.formats),
         query(THIS_SEASON_SQL, (user_id, spec.min_scorers, spec.formats, year, season,
                                 AIRING_WINDOW)))


# eligible_candidates as 019 defined it: prereqs_satisfied() per title
ELIGIBLE_019 = """
    WITH user_franchises AS (
        SELECT DISTINCT f.franchise_id
          FROM list_entry le JOIN franchise f ON f.mal_id = le.mal_id
         WHERE le.user_id = %(u)s
    )
    SELECT a.mal_id, coalesce(f.franchise_id, a.mal_id) AS franchise_id, a.title, a.mal_mean,
           a.mal_popularity, uf.franchise_id IS NOT NULL AS known_franchise,
           format_class(a.media_type) AS format_class
      FROM anime a
      LEFT JOIN franchise f ON f.mal_id = a.mal_id
      LEFT JOIN user_franchises uf ON uf.franchise_id = f.franchise_id
     WHERE NOT EXISTS (SELECT 1 FROM list_entry le
                        WHERE le.user_id = %(u)s AND le.mal_id = a.mal_id)
       AND NOT EXISTS (SELECT 1 FROM feedback fb
                        WHERE fb.user_id = %(u)s AND fb.mal_id = a.mal_id
                          AND fb.action IN ('not_interested', 'hidden', 'seen_it'))
       AND (%(nsfw)s OR a.nsfw IS NULL OR a.nsfw = 'white')
       AND format_class(a.media_type) <> 'noise'
       AND coalesce(a.mal_num_scoring_users, 0) >= %(n)s
       AND (coalesce(a.status, '') <> 'not_yet_aired' OR a.start_date <= current_date)
       AND prereqs_satisfied(%(u)s, a.mal_id)
"""


def test_the_set_based_prerequisites_are_prereqs_satisfied(user_id):
    """eligible_candidates (036) walks every title's prequel chain in one
    query; the rows are those of the per-title prereqs_satisfied() it
    replaced, every column, at the bars the tabs use and with no bar."""
    from malrec.db import query
    for n, nsfw in ((0, False), (100, False), (2000, False), (300, True)):
        new = query("SELECT * FROM eligible_candidates(%s, %s, %s) ORDER BY mal_id",
                    (user_id, n, nsfw))
        old = query(ELIGIBLE_019 + " ORDER BY a.mal_id", {"u": user_id, "n": n, "nsfw": nsfw})
        assert [tuple(r.values()) for r in new] == [tuple(r.values()) for r in old]
