"""Static per-anime data held in memory.

The SQL feature path (features.load_rows) is tied to users stored in
list_entry, so it cannot score the thousands of sampled MAL users needed to
evaluate the model properly, and it re-derives item facts on every call.
This loads every item's static facts once and builds row dicts with exactly
the keys load_rows returns, so features.vectorise() - the one feature
definition - is shared and cannot drift.

The only user-dependent column in those rows is tag_cosine; `taste_vector`
reproduces the SQL user_taste_vector() for it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from ..db import query
from ..features import MIN_TAG_RANK

log = logging.getLogger(__name__)

STATIC_SQL = """
    SELECT a.mal_id, a.title, a.mal_genres, a.mal_studios, a.source, a.media_type,
           a.rating, a.num_episodes, a.season_year, a.mal_mean, a.mal_popularity,
           a.mal_num_scoring_users, a.al_average_score, a.al_favourites, a.nsfw,
           a.status, format_class(a.media_type) AS format_class,
           coalesce(f.franchise_id, a.mal_id) AS franchise_id,
           coalesce(tg.tags, '{}'::text[]) AS tag_names,
           coalesce(tg.ranks, '{}'::int[]) AS tag_ranks
      FROM anime a
      LEFT JOIN franchise f ON f.mal_id = a.mal_id
      LEFT JOIN (SELECT mal_id, array_agg(tag ORDER BY tag) AS tags,
                        array_agg(rank ORDER BY tag) AS ranks
                   FROM anime_tag WHERE rank >= %(minrank)s GROUP BY mal_id) tg
             ON tg.mal_id = a.mal_id
"""
TAG_VEC_SQL = "SELECT mal_id, tag_vec FROM anime WHERE tag_vec IS NOT NULL"


def tag_vectors(ids: list[int] | None = None) -> dict[int, np.ndarray]:
    """Each title's tag vector, read binary through pgvector's loader - on
    this cursor only, so every other query still reads vectors as text. As
    text they took a quarter of the catalogue's load to parse (0.42 of
    1.62 s, 2026-11-14). A query of their own: in binary the catalogue's
    real columns would arrive as their exact float32 values, not as the
    shortest decimal they print as."""
    from typing import Any, cast

    from pgvector.psycopg.vector import register_vector_info
    from psycopg.types import TypeInfo

    from ..db import conn
    sql = TAG_VEC_SQL + (" AND mal_id = ANY(%(ids)s)" if ids is not None else "")
    with conn() as c, c.cursor(binary=True) as cur:
        # typed for a connection, it only registers on `.adapters`, which the
        # cursor has: the pooled connection is left as it was
        register_vector_info(cast(Any, cur), TypeInfo.fetch(c, "vector"))
        cur.execute(sql, {"ids": ids})
        return {r["mal_id"]: r["tag_vec"].to_numpy() for r in cur.fetchall()}

# Keys of a load_rows() row that depend on the user and are filled per user.
_USER_KEYS = ("tag_cosine", "aff_mal", "aff_anilist", "franchise_best", "franchise_known")


@dataclass
class Content:
    """Per-title columns of the feature paths, computed once per store with
    the very expressions features.vectorise, hybrid.stack_matrix and the
    scorer's risk terms apply to a row - so a matrix assembled from them is
    the one those build row by row, to the bit. Position len(rows) stands
    for a title the store does not know (the paths' defaults)."""
    pos: dict[int, int]                      # mal_id -> row position
    num: np.ndarray                          # (n, 5) vectorise's consensus block
    stack: np.ndarray                        # (n + 1, 3) stack_matrix's mal, al, pop
    genres: list[frozenset]                  # non-demographic genres, for the unfamiliar risk
    _tokens: Tokens | None = None
    _tags: Tokens | None = None
    _long: dict = field(default_factory=dict)     # year -> (n + 1,) long-series flags
    _lut: np.ndarray | None = None                # mal_id -> position, len(rows) unknown
    _columns: dict = field(default_factory=dict)  # column() by key


@dataclass
class Tokens:
    """Per title, its tokens as ids into `names` (CSR: title i's are
    ids[ptr[i]:ptr[i + 1]]) and, for tags, the value each takes."""
    names: dict[str, int]
    ptr: np.ndarray
    ids: np.ndarray
    vals: np.ndarray | None = None

    def gather(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """(row in `pos`, token id, value) of every token of those titles."""
        start, n = self.ptr[pos], self.ptr[pos + 1] - self.ptr[pos]
        row = np.repeat(np.arange(len(pos)), n)
        at = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n) + np.repeat(start, n)
        return row, self.ids[at], (self.vals[at] if self.vals is not None else None)


@dataclass
class ItemStore:
    rows: dict[int, dict]                    # mal_id -> static row
    vec_ids: np.ndarray                      # items that have a tag vector
    vecs: np.ndarray                         # (n, 256) L2-normalised tag vectors
    vec_index: dict[int, int] = field(default_factory=dict)
    _content: Content | None = field(default=None, repr=False, compare=False)

    def changed(self) -> None:
        """Call after editing `rows` (the benchmark sets popularity as of its
        cutoff): the columns the feature paths keep are derived from them."""
        self._content = None

    def content(self) -> Content:
        """The feature paths' per-title columns (Content), built on first use."""
        if self._content is None:
            from ..features import vectorise_numeric
            from .hybrid import stack_static
            from .scorer import DEMOGRAPHICS
            ids = list(self.rows)
            rows = [self.rows[m] for m in ids]
            self._content = Content(
                pos={m: k for k, m in enumerate(ids)},
                num=np.array([vectorise_numeric(r) for r in rows], dtype=np.float64
                             ).reshape(len(rows), 5),
                stack=np.array([stack_static(r) for r in rows] + [stack_static({})],
                               dtype=np.float64),
                genres=[frozenset(g for g in (r.get("mal_genres") or []) if g not in DEMOGRAPHICS)
                        for r in rows])
        return self._content

    def tokens(self) -> Tokens:
        """Every title's categorical tokens (features.cat_tokens) as ids."""
        c = self.content()
        if c._tokens is None:
            from ..features import cat_tokens
            names: dict[str, int] = {}
            per = [[names.setdefault(t, len(names)) for t in cat_tokens(r)]
                   for r in self.rows.values()]
            c._tokens = Tokens(names, np.cumsum([0] + [len(p) for p in per]),
                               np.array([t for p in per for t in p], dtype=np.intp))
        return c._tokens

    def tags(self) -> Tokens:
        """Every title's tags as ids, valued rank / 100 (the last of a name
        that occurs twice, as vectorise's assignment leaves it)."""
        c = self.content()
        if c._tags is None:
            names: dict[str, int] = {}
            per = []
            for r in self.rows.values():
                last = {}
                for name, rank in zip(r.get("tag_names") or [], r.get("tag_ranks") or []):
                    last.pop(name, None)
                    last[name] = rank / 100.0
                per.append([(names.setdefault(t, len(names)), v) for t, v in last.items()])
            c._tags = Tokens(names, np.cumsum([0] + [len(p) for p in per]),
                             np.array([t for p in per for t, _ in p], dtype=np.intp),
                             np.array([v for p in per for _, v in p], dtype=np.float64))
        return c._tags

    def column(self, key: str, fn) -> np.ndarray:
        """fn(row) per title as float64, fn({}) past the end (a title the
        store does not know), kept under `key`."""
        c = self.content()
        if key not in c._columns:
            c._columns[key] = np.array([fn(r) for r in self.rows.values()] + [fn({})],
                                       dtype=np.float64)
        return c._columns[key]

    def long_series(self, year: int) -> np.ndarray:
        """scorer.is_long_series per title in `year`, False past the end."""
        c = self.content()
        if year not in c._long:
            from .scorer import is_long_series
            c._long[year] = np.array([is_long_series(r, year) for r in self.rows.values()]
                                     + [is_long_series({}, year)], dtype=bool)
        return c._long[year]

    def positions(self, ids: list[int]) -> np.ndarray:
        """Each id's row position; len(rows) for an id the store does not know."""
        c, n = self.content(), len(self.rows)
        if c._lut is None:
            keys = np.fromiter(c.pos.keys(), dtype=np.int64, count=len(c.pos))
            c._lut = np.full(int(keys.max()) + 1 if n else 0, n, dtype=np.intp)
            c._lut[keys] = np.arange(n)
        a = np.asarray(ids, dtype=np.int64).reshape(-1)
        out = np.full(len(a), n, dtype=np.intp)
        ok = (a >= 0) & (a < len(c._lut))
        out[ok] = c._lut[a[ok]]
        return out

    @classmethod
    def load(cls, ids: list[int] | None = None) -> ItemStore:
        sql = STATIC_SQL + (" WHERE a.mal_id = ANY(%(ids)s)" if ids is not None else "")
        rows = {}
        vec_ids, vecs = [], []
        tag_vec = tag_vectors(ids)
        for r in query(sql, {"minrank": MIN_TAG_RANK, "ids": ids}):
            tv = tag_vec.get(r["mal_id"])
            if tv is not None:              # in the catalogue's order, as before
                vec_ids.append(r["mal_id"])
                vecs.append(tv)
            rows[r["mal_id"]] = r
        v = np.vstack(vecs) if vecs else np.zeros((0, 256), dtype=np.float32)
        store = cls(rows=rows, vec_ids=np.array(vec_ids), vecs=v,
                    vec_index={m: i for i, m in enumerate(vec_ids)})
        log.info("item store: %d anime, %d with tag vectors", len(rows), len(vec_ids))
        return store

    def taste_vector(self, ratings: dict[int, float], weights: dict[int, float]) -> np.ndarray | None:
        """numpy twin of SQL user_taste_vector(): recency-weighted,
        mean-centred sum of the rated items' tag vectors, L2-normalised."""
        ids = [m for m in ratings if m in self.vec_index]
        if not ids:
            return None
        w_all = np.array([weights[m] for m in ratings])
        s_all = np.array([ratings[m] for m in ratings])
        mu = float((w_all * s_all).sum() / max(w_all.sum(), 1e-9))
        coef = np.array([(ratings[m] - mu) * weights[m] for m in ids], dtype=np.float64)
        if np.abs(coef).sum() == 0:
            return None
        v = coef @ self.vecs[[self.vec_index[m] for m in ids]].astype(np.float64)
        n = np.linalg.norm(v)
        return (v / n) if n > 0 else None

    def user_rows(self, ids: list[int], taste: np.ndarray | None) -> list[dict]:
        """load_rows()-compatible rows for these items, for one user."""
        out = []
        for m in ids:
            base = self.rows.get(m)
            if base is None:
                continue
            row = dict(base)
            for key in _USER_KEYS:
                row[key] = 0.0
            row["franchise_known"] = False
            if taste is not None and m in self.vec_index:
                row["tag_cosine"] = float(self.vecs[self.vec_index[m]] @ taste)
            out.append(row)
        return out
