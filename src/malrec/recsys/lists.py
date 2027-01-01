"""A discovery tab for a list that is no stored user's: surfaces.build_surface
without the database, through the same scoring, learned order and rerank.
The benchmark (experiments/bench.py) and the monthly refit's exam on lists
(recsys/refit.py) build tabs with it.
"""
from __future__ import annotations

import datetime as dt

from .. import rank
from ..config import settings
from ..surfaces import AGED, SPECS
from . import ltr
from .items import ItemStore


def build_tab(scorer, rows: list[dict], store: ItemStore, surface: str, limit: int, *,
              listed: dict[int, float], familiar: set[str], history: list[dict],
              ranker: ltr.OrderRanker | None = None, cutoff: dt.datetime | None = None,
              activity=None, long_model=None
              ) -> tuple[list[rank.Candidate], list[rank.Candidate]]:
    """The scored pool (best first) and the reranked list of `limit` from
    `rows` (ltr._row), the titles the tab may show. `scorer`: the user's model;
    `listed`: their titles with recency weights and `familiar` their genres;
    `history`: the entries the model saw, at `cutoff` (None: no release-age
    balance); `ranker`: the tab's learned order, None for the hand-built one;
    `activity`: for a ranker with TIME_FEATURES; `long_model`: Safe Bets'
    every-rating-equal model (config.safe_bets_memory_mix)."""
    spec = SPECS[surface]
    profile = ltr.genre_mix(listed, store)
    learned = None
    if ranker is not None:
        n = len(scorer._scores)
        learned = ltr.RankContext(
            ranker, familiar, profile, n, ltr.mix_weight(surface, n),
            ltr.user_taste(history, store),
            ltr.age_taste(history, store, cutoff.year) if cutoff is not None else None,
            activity, cutoff.timestamp() if cutoff is not None else None)
    pool = rank.score_candidates(
        None, scorer, rows, enrich=False, long_model=long_model,
        mix=settings().safe_bets_memory_mix if long_model is not None else 0.0,
        learned=learned, familiar=familiar, **ltr.surface_key(surface), **rank.liked_key(surface))
    ages = (rank.age_mix(history, lambda m: (store.rows.get(m) or {}).get("season_year"),
                         cutoff.year) if cutoff is not None and surface in AGED else None)
    return pool, rank.rerank(pool, spec.novelty, spec.diversity_weight, limit, considered=[],
                             profile=profile, ages=ages)
