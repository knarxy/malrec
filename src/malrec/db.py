from __future__ import annotations

import atexit
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, LiteralString, cast

import numpy as np
import psycopg
import psycopg.types.json
from psycopg.rows import DictRow, TupleRow, dict_row, tuple_row
from psycopg_pool import ConnectionPool

from .config import settings

log = logging.getLogger(__name__)

def _find_migrations() -> Path:
    """Locate db/migrations for both an editable checkout and an installed
    package. In a container the code lives in site-packages while the SQL is
    copied next to the working directory, so the source-relative path alone is
    not enough."""
    env = os.environ.get("MALREC_MIGRATIONS")
    candidates = [
        Path(env) if env else None,
        Path(__file__).resolve().parents[2] / "db" / "migrations",   # src layout
        Path.cwd() / "db" / "migrations",                            # container
        Path("/app/db/migrations"),
    ]
    for c in candidates:
        if c and c.is_dir() and any(c.glob("*.sql")):
            return c
    # fall back to the source-relative guess so the error names a real path
    return Path(__file__).resolve().parents[2] / "db" / "migrations"


MIGRATIONS = _find_migrations()

_pool: ConnectionPool | None = None


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(settings().conninfo, min_size=1, max_size=8, open=True,
                               kwargs={"row_factory": dict_row})
        # psycopg's pool spawns worker threads; closing them at interpreter
        # shutdown avoids PythonFinalizationError on 3.13+.
        atexit.register(close_pool)
    return _pool


@contextmanager
def conn() -> Iterator[psycopg.Connection[DictRow]]:
    with pool().connection() as c:
        yield cast(psycopg.Connection[DictRow], c)     # the pool sets row_factory=dict_row


def trusted_sql(sql: str) -> LiteralString:
    # SQL here is written in the code, never built from input (values always
    # go in as parameters); psycopg's types only accept literal strings
    return cast(LiteralString, sql)


def query(sql: str, params: Any = None) -> list[dict]:
    with conn() as c, c.cursor() as cur:
        cur.execute(trusted_sql(sql), params)
        return cur.fetchall() if cur.description else []


def one(sql: str, params: Any = None) -> dict | None:
    rows = query(sql, params)
    return rows[0] if rows else None


def stream(sql: str, params: Any = None, batch: int = 50_000) -> Iterator[TupleRow]:
    """Rows as plain tuples from a server-side cursor, `batch` at a time - for
    the millions of sampled list entries, which as dicts in one list would
    need gigabytes (recsys.service.load_cf_columns)."""
    with (conn() as c, c.transaction(),
          c.cursor(name="malrec_stream", row_factory=tuple_row) as cur):
        cur.itersize = batch
        cur.execute(trusted_sql(sql), params)
        yield from cur


_COPY_SIGNATURE = b"PGCOPY\n\xff\r\n\x00"


def copy_columns(sql: str, fields: list[tuple[str, str]]) -> dict[str, np.ndarray]:
    """The rows of a query as numpy columns, through COPY's binary format
    read as one record array - for millions of rows, which as Python
    objects take most of the time to make. Every column fixed-width and
    never NULL; `fields` gives each its name and big-endian type in order
    (">i4" integer, ">i2" smallint, ">f8" double precision)."""
    rec_t = np.dtype([("n", ">i2")] + [x for name, t in fields
                                         for x in ((f"_len_{name}", ">i4"), (name, t))])
    buf = bytearray()
    with conn() as c, c.cursor() as cur, cur.copy(
            trusted_sql(f"COPY ({sql}) TO STDOUT (FORMAT binary)")) as copy:
        for chunk in copy:
            buf += chunk
    if bytes(buf[:11]) != _COPY_SIGNATURE:
        raise ValueError("copy_columns: not a binary COPY stream")
    start = 19 + int.from_bytes(buf[15:19], "big")          # the header and its extension
    body = memoryview(buf)[start:len(buf) - 2]               # a field count of -1 ends it
    if len(body) % rec_t.itemsize:
        raise ValueError("copy_columns: rows of another width than `fields` (a NULL?)")
    rec = np.frombuffer(body, dtype=rec_t)
    if not ((rec["n"] == len(fields)).all()
            and all((rec[f"_len_{name}"] == np.dtype(t).itemsize).all() for name, t in fields)):
        raise ValueError("copy_columns: rows of another layout than `fields` (a NULL?)")
    return {name: rec[name].astype(np.dtype(t).newbyteorder("=")) for name, t in fields}


def require_one(sql: str, params: Any = None) -> dict:
    """The one row a query must return (an INSERT ... RETURNING, or a row the
    caller knows exists). Raises LookupError instead of a TypeError later."""
    row = one(sql, params)
    if row is None:
        raise LookupError(f"expected a row from: {' '.join(sql.split())[:80]}")
    return row


def returned(cur: psycopg.Cursor[DictRow]) -> DictRow:
    """The row an INSERT/UPDATE ... RETURNING just produced."""
    row = cur.fetchone()
    if row is None:
        raise LookupError("the statement returned no row")
    return row


def scalar(sql: str, params: Any = None) -> Any:
    row = one(sql, params)
    return next(iter(row.values())) if row else None


def execute(sql: str, params: Any = None) -> int:
    with conn() as c, c.cursor() as cur:
        cur.execute(trusted_sql(sql), params)
        return cur.rowcount


MIGRATION_LOCK = 4_271_101        # pg_advisory_xact_lock key: one migration at a time
MIGRATION_LOCK_TIMEOUT = "15s"    # longest a migration waits for a table lock


def migrate() -> list[str]:
    """Apply the .sql files in db/migrations in name order, each once.

    A file is recorded in schema_migrations with a hash of its text and runs
    again only when that text changes (statements stay idempotent - CREATE
    ... IF NOT EXISTS / CREATE OR REPLACE - so a re-run is safe). Replaying
    every file on every start, as before, brought superseded function
    versions back for a moment and took ACCESS EXCLUSIVE locks that queued
    every query behind any long reader (audit 2026-10-23, ING-9). Each file
    runs under an advisory lock, so two starts cannot interleave, and gives
    up after MIGRATION_LOCK_TIMEOUT waiting for a table lock instead of
    stalling the database: the start fails and the deploy rolls back."""
    import hashlib
    applied = []
    files = sorted(MIGRATIONS.glob("*.sql"))
    if not files:
        raise FileNotFoundError(f"no migrations found in {MIGRATIONS}")
    with conn() as c:
        with c.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(%s)", (MIGRATION_LOCK,))
            cur.execute("CREATE TABLE IF NOT EXISTS schema_migrations ("
                        " name text PRIMARY KEY, sha256 text NOT NULL,"
                        " applied_at timestamptz NOT NULL DEFAULT now())")
        c.commit()
        for f in files:
            text = f.read_text()
            digest = hashlib.sha256(text.encode()).hexdigest()
            with c.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(%s)", (MIGRATION_LOCK,))
                cur.execute("SELECT sha256 FROM schema_migrations WHERE name = %s", (f.name,))
                row = cur.fetchone()
                if row is not None and row["sha256"] == digest:
                    c.rollback()                    # nothing to do; releases the lock
                    continue
                cur.execute(trusted_sql(f"SET LOCAL lock_timeout = '{MIGRATION_LOCK_TIMEOUT}'"))
                cur.execute(trusted_sql(text))
                cur.execute("INSERT INTO schema_migrations (name, sha256) VALUES (%s, %s)"
                            " ON CONFLICT (name) DO UPDATE SET sha256 = EXCLUDED.sha256,"
                            " applied_at = now()", (f.name, digest))
            c.commit()
            applied.append(f.name)
            log.info("applied migration %s", f.name)
    return applied


def refresh_franchises() -> tuple[int, int]:
    """Recompute series and franchises from `relation` (recsys/series.py).
    Returns how many of each have more than one title."""
    from .recsys.series import refresh
    return refresh()


def log_ingest(job: str, status: str, detail: dict | None = None) -> None:
    execute(
        "INSERT INTO ingest_log (job, status, detail, finished_at) VALUES (%s, %s, %s, now())",
        (job, status, psycopg.types.json.Jsonb(detail or {})),
    )
