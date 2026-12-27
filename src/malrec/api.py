"""HTTP surface of the web app.

Every endpoint says who may call it (see malrec.access):
  public     /health (just "ok") and the sign-in flow in malrec.auth
  approved   a signed-in, admin-approved account - its own data only;
             the admin may name any profile with ?user=
  admin      malrec.admin (the admin panel's API)
Catalogue syncs, retraining and evaluation are CLI-only (`malrec ...`): they
cost MAL requests or minutes of CPU and have no business being one HTTP call
away.
"""
from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import admin, auth, onboarding, tasks, together, usage
from . import feedback as fb
from .access import Approved, rate_limit, target_user
from .auth import require_csrf
from .config import settings
from .db import one, query, require_one, scalar
from .model import cached_model, feature_importance, load_latest, warm
from .rank import familiar_genres, relevance_bonus
from .recsys.scorer import HybridScorer
from .surfaces import (
    RERANKED,
    SPECS,
    Filters,
    _Share,
    add_title_en,
    build_surface,
    explain_anchor,
    mark_begun,
    mark_shared,
    previous_part,
    read_ranked,
    shown_surfaces,
)

log = logging.getLogger(__name__)

_docs = settings().enable_docs
app = FastAPI(
    title="malrec",
    version="0.2.0",
    description="Personalised anime recommendations from a MyAnimeList profile.",
    docs_url="/docs" if _docs else None,
    redoc_url=None,
    openapi_url="/openapi.json" if _docs else None,
)

if _docs:
    # only the Vite dev server is a separate origin; in deployment the app
    # and the API share one origin through nginx
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                       allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.middleware("http")
async def move_session_cookie(request, call_next):
    """A session opened before the __Host- cookie name gets the new cookie
    on its next response, and the plain one is cleared (auth.current_session
    marks it)."""
    response = await call_next(request)
    token = getattr(request.state, "move_session_cookie", None)
    if token:
        auth.set_session_cookie(response, token)
        auth.clear_cookie(response, auth.COOKIE)
    return response


app.include_router(auth.router)
app.include_router(admin.router)
app.include_router(together.router)
app.include_router(usage.router)

CSRF = [Depends(require_csrf)]


# --------------------------------------------------------------- onboarding --

@app.get("/onboard/{username}")
def onboard_status(username: str, v: Approved) -> dict:
    """Progress of the first-run setup (own profile, or any for the admin)."""
    if not onboarding.valid_username(username):
        raise HTTPException(422, "invalid username")
    uid = target_user(v, username)
    name = require_one("SELECT mal_username FROM app_user WHERE id=%s", (uid,))["mal_username"]
    job = onboarding.current(name)
    has_recs = bool(scalar("SELECT count(*) FROM recommendation WHERE user_id=%s", (uid,)))
    if (not job or job["state"] != "running") and tasks.pending(uid, "onboard"):
        # queued for the worker: report it as starting, not as a past result
        return {"state": "running", "step": "queued", "step_index": 0, "step_total": 6,
                "error": None, "ready": has_recs, "username": name}
    if not job:
        return {"state": "absent", "ready": has_recs, "username": name}
    return {"state": job["state"], "step": job["step"], "step_index": job["step_index"],
            "step_total": job["step_total"], "error": onboarding.public_error(job["error"]),
            "ready": has_recs,
            "username": name}


# ------------------------------------------------------------------- health --

@app.get("/health")
def health() -> dict:
    """Liveness only; details are in the admin panel."""
    scalar("SELECT 1")
    return {"status": "ok"}


# ----------------------------------------------------------- recommendations --

@app.get("/surfaces")
def surfaces(v: Approved) -> list[dict]:
    return [{"name": s, "description": SPECS[s].description} for s in shown_surfaces()]


def _csv(v: str | None) -> list[str]:
    return [x.strip()[:40] for x in (v or "").split(",") if x.strip()][:40]


@app.get("/recommendations/{surface}", dependencies=[rate_limit("recs", 240, 60)])
def recommendations(
    surface: str,
    v: Approved,
    user: str | None = None,
    limit: int = Query(30, ge=1, le=200),
    offset: int = Query(0, ge=0, le=1000),
    types: str | None = Query(None, max_length=200),
    eps_min: int | None = Query(None, ge=0, le=10000),
    eps_max: int | None = Query(None, ge=0, le=10000),
    year_min: int | None = Query(None, ge=1900, le=2100),
    year_max: int | None = Query(None, ge=1900, le=2100),
    exclude_genres: str | None = Query(None, max_length=1000),
) -> dict:
    if surface not in shown_surfaces():
        raise HTTPException(404, f"unknown surface {surface!r}")
    uid = target_user(v, user)
    warm(uid)       # a list opened: a drawer is likely next, and needs the model
    filters = Filters(_csv(types), eps_min, eps_max, year_min, year_max, _csv(exclude_genres))
    items = read_ranked(uid, surface, limit, offset, filters)
    if not items and not scalar(
            "SELECT count(*) FROM rec_candidate WHERE user_id=%s AND surface=%s", (uid, surface)):
        build_surface(uid, surface, limit=max(limit + offset, 50))
        items = read_ranked(uid, surface, limit, offset, filters)
    mark_shared(uid, surface, items)
    mark_begun(uid, items)
    add_title_en(x for it in items for x in it.get("reasons") or [])
    return {"surface": surface, "description": SPECS[surface].description,
            "count": len(items), "items": items}


@app.get("/explain/{mal_id}", dependencies=[rate_limit("explain", 120, 60)])
def explain(mal_id: int, v: Approved, user: str | None = None, surface: str = "discover",
            on_list: bool = Query(True, alias="list")) -> dict:
    """The full "Why this?" breakdown for one title."""
    uid = target_user(v, user)
    model, _ = cached_model(uid)
    if not isinstance(model, HybridScorer):
        raise HTTPException(409, "No breakdown available for this profile.")
    out = model.breakdown(mal_id, on_list=on_list)
    if out is None:
        raise HTTPException(404, "No prediction for that title.")
    from . import taste
    add_title_en(out["because_you_liked"])
    out["evidence"] = taste.evidence_for(uid, mal_id)
    # the strongest thing a list can say about a sequel, and no attribute of it
    previous = out["previous"] = previous_part(uid, mal_id)
    if previous is not None:
        previous["lift"] = round(previous["your_score"] - out["your_mean"], 2)
    # the placement only for a title on this tab's list: opened from search or
    # the tag panel it used to show another tab's terms (audit 2026-10-23, FE-2)
    cols = ("predicted, relevance_z, novelty, novelty_scale, personal_share, bonus,"
            " pop_bonus, risk, learned, liked, reasons")
    cand = one(f"SELECT {cols} FROM rec_candidate"
               " WHERE user_id=%s AND mal_id=%s AND surface=%s",
               (uid, mal_id, surface)) if on_list else None
    if cand is None and on_list and surface == "this_season":
        # a later season This Season scored as where its series starts
        # (surfaces.season_sequels): the card's terms, stored under its id
        cand = one(f"SELECT {cols} FROM rec_candidate"
                   " WHERE user_id=%s AND surface=%s AND reasons @> %s::jsonb",
                   (uid, surface, json.dumps([{"kind": "starts_with", "mal_id": mal_id}])))
    if cand is not None and surface == "next_up":
        out["anchor"] = explain_anchor(out["shown"], previous, cand["reasons"], mal_id)
    # the terms of the order, on the tabs that are sorted by them: Up Next has
    # a learned order of its own, the others go by date or by the prediction
    if cand is not None and surface in RERANKED:
        rel = float(relevance_bonus(_Share(cand["personal_share"]),
                                    np.array([cand["relevance_z"]]))[0])
        nov = (SPECS[surface].novelty * float(cand["novelty_scale"])
               * float(cand["novelty"]))
        bonus, pop_b = float(cand["bonus"] or 0.0), float(cand["pop_bonus"] or 0.0)
        risk = float(cand["risk"] or 0.0)
        learned, liked = float(cand["learned"] or 0.0), float(cand["liked"] or 0.0)
        from .surfaces import PASSED_TABS, passed_over
        passed = passed_over(uid).get(mal_id, 0.0) if surface in PASSED_TABS else 0.0
        # The list is sorted by this order score, not by the predicted score
        # alone; every term that went into it is reported, so the placement of
        # two neighbours can always be read off the panel.
        ranking: dict[str, Any] = {"relevance_z": round(float(cand["relevance_z"]), 2),
                          "relevance_bonus": round(rel, 3),
                          "novelty": round(float(cand["novelty"]), 2),
                          "novelty_bonus": round(nov, 3),
                          # what is left of the bonus: Safe Bets' long-memory mix
                          "memory_bonus": round(bonus - pop_b + risk - learned - liked, 3),
                          # what users with lists like this went on to start
                          # (recsys/ltr.py), and Safe Bets' turn toward the
                          # prediction (rank.liked_shift)
                          "learned_bonus": round(learned, 3),
                          "liked_bonus": round(liked, 3),
                          "risk_penalty": round(-risk, 3),
                          "popularity_bonus": round(pop_b, 3),
                          "passed_over": round(passed, 3),
                          "predicted": round(float(cand["predicted"]), 2),
                          "order_score": round(float(cand["predicted"]) + rel + bonus + nov
                                               + passed, 2)}
        out["ranking"] = ranking
        if risk > 0.005 and isinstance(model, HybridScorer):
            # the stored penalty, split by reason in the proportions the
            # current model gives (scaled, so the parts add up to it)
            parts = {k: float(v[0]) for k, v in
                     model.risk_parts([mal_id], familiar_genres(uid)).items()}
            total = sum(parts.values())
            if total > 1e-9:
                ranking["risk_parts"] = {k: round(-risk * v / total, 3)
                                                for k, v in parts.items() if v > 1e-9}
    return out


@app.get("/genres")
def genres(v: Approved) -> list[str]:
    """For the filter bar."""
    return [r["g"] for r in query(
        "SELECT g FROM (SELECT unnest(mal_genres) g FROM anime"
        " WHERE mal_num_scoring_users >= 300) x GROUP BY g HAVING count(*) >= 20 ORDER BY g")]


@app.post("/recommendations/rebuild", dependencies=CSRF + [rate_limit("rebuild", 6, 600)])
def rebuild(v: Approved) -> dict:
    """Rebuild the caller's own lists."""
    tasks.enqueue("rebuild", v.user_id)
    return {"status": "rebuilding"}


@app.get("/profile")
def profile(v: Approved, user: str | None = None) -> dict:
    """Headline numbers plus the taste summary the app shows on the overview."""
    uid = target_user(v, user)
    name = require_one("SELECT mal_username FROM app_user WHERE id=%s", (uid,))["mal_username"]
    stats = one(
        """
        SELECT count(*) AS entries,
               count(*) FILTER (WHERE score > 0) AS scored,
               count(*) FILTER (WHERE status = 'completed') AS completed,
               round(avg(score) FILTER (WHERE score > 0)::numeric, 2) AS mean_score
          FROM list_entry WHERE user_id = %s
        """,
        (uid,),
    )
    from .recsys.series import genre_lifts
    rated = query("SELECT le.mal_id, le.score, a.mal_genres FROM list_entry le"
                  " JOIN anime a ON a.mal_id = le.mal_id WHERE le.user_id = %s AND le.score > 0",
                  (uid,))
    return {"user": name, **(stats or {}), "top_genres": genre_lifts(rated)[:8]}


@app.get("/anime/{mal_id}")
def anime_detail(mal_id: int, v: Approved, user: str | None = None) -> dict:
    """Catalogue facts plus the viewer's list status, score and predicted
    score (for opening any title, e.g. from search, like a card opens)."""
    row = one(
        """
        SELECT a.mal_id, a.title, a.title_en, a.media_type, a.num_episodes, a.status,
               a.season_year, a.season, a.start_date, a.mal_mean, a.mal_popularity,
               a.mal_num_list_users, a.mal_num_scoring_users, a.picture_medium, a.picture_large, a.synopsis,
               a.mal_genres, a.mal_studios, a.source, a.rating,
               coalesce(f.franchise_id, a.mal_id) AS franchise_id,
               (SELECT array_agg(tag ORDER BY rank DESC)
                  FROM anime_tag t WHERE t.mal_id = a.mal_id AND t.rank >= 50) AS tags
          FROM anime a LEFT JOIN franchise f ON f.mal_id = a.mal_id
         WHERE a.mal_id = %s
        """,
        (mal_id,),
    )
    if not row:
        raise HTTPException(404, "unknown anime")
    uid = target_user(v, user)
    le = one("SELECT status, score FROM list_entry WHERE user_id=%s AND mal_id=%s",
             (uid, mal_id))
    row["list_status"] = le["status"] if le else None
    row["list_score"] = le["score"] if le else None
    row["predicted_score"] = None
    try:
        model, _ = cached_model(uid)
    except ValueError:
        model = None
    if isinstance(model, HybridScorer):
        raw = model.predict_ids([mal_id])
        if not np.isnan(raw[0]):
            row["predicted_score"] = round(float(model.calibrate(raw)[0]), 2)
            from .uncertainty import band, user_quantiles
            row["likely"] = band(row["predicted_score"], user_quantiles(uid))
    return row


@app.get("/search", dependencies=[rate_limit("search", 120, 60)])
def search(v: Approved, q: str = Query(min_length=2, max_length=100),
           limit: int = Query(20, ge=1, le=50)) -> list[dict]:
    """Trigram + full-text, so partial and misspelt titles still land."""
    return query(
        """
        SELECT mal_id, title, title_en, media_type, season_year, mal_mean, picture_medium,
               similarity(title, %(q)s) AS sim
          FROM anime
         WHERE title %% %(q)s OR title_en %% %(q)s
            OR search_tsv @@ plainto_tsquery('simple', %(q)s)
         ORDER BY sim DESC NULLS LAST, mal_num_scoring_users DESC NULLS LAST
         LIMIT %(limit)s
        """,
        {"q": q, "limit": limit},
    )


@app.get("/similar/{mal_id}", dependencies=[rate_limit("similar", 120, 60)])
def similar(mal_id: int, v: Approved, limit: int = Query(20, ge=1, le=50)) -> list[dict]:
    """Nearest neighbours in AniList tag space - the 'more like this' control.
    From the tag vectors the API holds anyway (the item store): the cosine of
    pgvector's <=>, without the database comparing the title with every
    vector (0.27 s on average, up to 1.8 s, 2026-12-05)."""
    return similar_titles(mal_id, limit)


def similar_titles(mal_id: int, limit: int) -> list[dict]:
    from .recsys.service import item_store
    store = item_store()
    k = store.vec_index.get(mal_id)
    if k is None:
        return []
    V = store.vecs
    norms = np.linalg.norm(V, axis=1)
    sim = (V @ V[k]).astype(np.float64) / np.maximum(norms * norms[k], 1e-12)
    sim[k] = -np.inf
    n = min(limit, len(sim) - 1)
    if n <= 0:
        return []
    head = np.argpartition(-sim, n - 1)[:n]
    top = head[np.argsort(-sim[head], kind="stable")]
    ids = [int(store.vec_ids[i]) for i in top]
    rows = {r["mal_id"]: r for r in query(
        "SELECT mal_id, title, title_en, mal_mean, picture_medium FROM anime"
        " WHERE mal_id = ANY(%s)", (ids,))}
    return [{**rows[m], "similarity": float(sim[i])} for m, i in zip(ids, top) if m in rows]


# a title belongs to a tag's (or a shelf's) set through one of the tags, or
# by its id (a shelf's hand-picked titles); a shelf also leaves some out
_IN_SET = """(EXISTS (SELECT 1 FROM anime_tag t
                  WHERE t.mal_id = a.mal_id AND t.tag = ANY(%(tags)s::text[]) AND t.rank >= %(r)s)
          OR a.mal_id = ANY(%(ids)s::int[]))
       AND NOT a.mal_id = ANY(%(skip)s::int[])
       AND coalesce(a.mal_mean, 0) >= %(min_mean)s"""
TAG_UNLISTED_SQL = f"""
    SELECT a.mal_id, a.title, a.title_en, a.media_type, a.season_year, a.mal_mean,
           a.picture_medium
      FROM eligible_candidates(%(u)s, %(n)s, false) c
      JOIN anime a ON a.mal_id = c.mal_id
     WHERE c.format_class = 'main' AND {_IN_SET}
"""
TAG_LISTED_SQL = f"""
    SELECT a.mal_id, a.title, a.title_en, a.media_type, a.season_year, a.mal_mean,
           a.picture_medium, le.status AS list_status, le.score AS list_score
      FROM list_entry le
      JOIN anime a ON a.mal_id = le.mal_id
     WHERE le.user_id = %(u)s AND {_IN_SET}
     ORDER BY le.score DESC NULLS LAST, a.mal_num_list_users DESC NULLS LAST
"""


@app.get("/tag/{tag}", dependencies=[rate_limit("tag", 60, 60)])
def tag_titles(tag: str, v: Approved, user: str | None = None,
               limit: int = Query(40, ge=1, le=100)) -> dict:
    """A tag's titles: the ones not on the list best predicted first, and the
    list's own - "where can I find all the yandere shows?"."""
    out = _set_titles(target_user(v, user), [tag], [], limit)
    if out is None:
        raise HTTPException(404, "unknown tag")
    return {"tag": tag, **out}


@app.get("/shelf/{name}", dependencies=[rate_limit("tag", 60, 60)])
def shelf_titles(name: str, v: Approved, user: str | None = None,
                 limit: int = Query(40, ge=1, le=100)) -> dict:
    """A seasonal shelf (malrec.seasonal): its tags' titles and its hand-picked
    ones, in the same shape as a tag's."""
    from .seasonal import SHELVES
    if name not in SHELVES:
        raise HTTPException(404, "unknown shelf")
    sh = SHELVES[name]
    out = _set_titles(target_user(v, user), list(sh.tags), list(sh.picks), limit,
                      skip=list(sh.skip), min_mean=sh.min_mean)
    return {"tag": name, **(out or {"unlisted": 0, "titles": [], "yours": [], "yours_total": 0})}


def _set_titles(uid: int, tags: list[str], ids: list[int], limit: int,
                skip: list[int] | None = None, min_mean: float = 0.0) -> dict | None:
    """The titles of a set (tags and ids, less `skip` and anything MAL rates
    below `min_mean`): the ones not on the list best predicted first, and the
    list's own. None when the set is empty."""
    from .taste import TAG_RANK_MIN
    from .uncertainty import band, user_quantiles
    args = {"u": uid, "tags": tags, "ids": ids, "skip": skip or [], "min_mean": min_mean,
            "r": TAG_RANK_MIN, "n": SPECS["hidden_gems"].min_scorers}
    rows, yours = query(TAG_UNLISTED_SQL, args), query(TAG_LISTED_SQL, args)
    if not rows and not yours:
        return None
    try:
        model, _ = cached_model(uid)
    except ValueError:
        model = None
    if isinstance(model, HybridScorer) and rows:
        pred = model.calibrate(model.predict_ids([r["mal_id"] for r in rows]))
        q = user_quantiles(uid)
        for r, p in zip(rows, pred, strict=True):
            r["predicted_score"] = None if np.isnan(p) else round(float(p), 2)
            r["likely"] = band(r["predicted_score"], q)
        rows.sort(key=lambda r: -(r["predicted_score"] or 0.0))
    else:
        rows.sort(key=lambda r: -(r["mal_mean"] or 0.0))
    return {"unlisted": len(rows), "titles": rows[:limit], "yours": yours[:limit],
            "yours_total": len(yours)}


@app.get("/profile/taste")
def profile_taste(v: Approved, user: str | None = None) -> dict:
    """The profile page: headline sentences over what the list supports
    (malrec.taste)."""
    from . import taste
    return taste.for_user(target_user(v, user))


# ---------------------------------------------------------------- feedback --

class FeedbackIn(BaseModel):
    mal_id: int
    action: str = Field(description=f"one of {fb.ACTIONS}")
    surface: str | None = Field(None, max_length=40)


@app.post("/feedback", dependencies=CSRF + [rate_limit("feedback", 120, 600)])
def post_feedback(body: FeedbackIn, v: Approved) -> dict:
    """The caller's own feedback ("Not for me")."""
    if body.action not in ("not_interested", "hidden", "seen_it", "liked", "clicked"):
        raise HTTPException(422, "unsupported action")
    try:
        out = fb.record(v.user_id, body.mal_id, body.action, body.surface)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if body.action == "not_interested":
        # the model learns from it (service.dismissal_examples); quick clicks
        # share one rebuild, and the lists change in the background
        tasks.enqueue("rebuild", v.user_id)
    return out


@app.delete("/feedback/{mal_id}", dependencies=CSRF + [rate_limit("feedback", 120, 600)])
def delete_feedback(mal_id: int, v: Approved) -> dict:
    removed = fb.undo(v.user_id, mal_id)
    if removed:
        tasks.enqueue("rebuild", v.user_id)
    return {"removed": removed}


@app.get("/feedback")
def get_feedback(v: Approved, limit: int = Query(100, ge=1, le=500)) -> dict:
    return {"summary": fb.summary(v.user_id), "history": fb.history(v.user_id, limit)}


# ------------------------------------------------------------------- model --

@app.get("/model")
def model_info(v: Approved, user: str | None = None) -> dict:
    uid = target_user(v, user)
    model, run_id = load_latest(uid)
    if model is None:
        raise HTTPException(404, "no model trained yet")
    return {"run_id": run_id, "algo": model.algo, "params": model.params,
            "metrics": model.metrics, "baseline": model.baseline,
            "top_features": feature_importance(model, 25)}


_learning_cache: dict = {"at": 0.0, "value": None}
LEARNING_TTL = 600.0


@app.get("/model/learning")
def model_learning(v: Approved) -> dict:
    """What in-app actions say the ranking weights should be (aggregate over
    all users, no personal data). Suggestions only - see malrec.learn. Kept for
    ten minutes: it scans every impression and fits ~100 regressions."""
    import time

    from .learn import learn_weights
    if _learning_cache["value"] is None or time.time() - _learning_cache["at"] > LEARNING_TTL:
        _learning_cache.update(at=time.time(), value=learn_weights(boot=100))
    return _learning_cache["value"]
