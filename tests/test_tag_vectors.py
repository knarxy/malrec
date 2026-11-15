"""items.tag_vectors: the catalogue's tag vectors read binary through
pgvector, equal to their text form, and only on that cursor."""
from __future__ import annotations

import numpy as np
import pytest

from malrec.db import query, scalar
from malrec.recsys import items


@pytest.fixture(scope="module")
def db():
    try:
        scalar("SELECT 1")
    except Exception as e:                      # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    return True


def test_tag_vectors_are_their_text_bit_for_bit(db):
    ids = [r["mal_id"] for r in query(
        "SELECT mal_id FROM anime WHERE tag_vec IS NOT NULL ORDER BY mal_id LIMIT 50")]
    if not ids:
        pytest.skip("no tag vectors in this database")
    got = items.tag_vectors(ids)
    text = {r["mal_id"]: np.array(r["v"].strip("[]").split(","), dtype=np.float32)
            for r in query("SELECT mal_id, tag_vec::text AS v FROM anime WHERE mal_id = ANY(%s)",
                           (ids,))}
    assert got.keys() == text.keys()
    assert all(got[m].dtype == np.float32 and np.array_equal(got[m], text[m]) for m in ids)
    # the pooled connections were left alone: vectors still come as text
    assert all(isinstance(query("SELECT tag_vec FROM anime WHERE mal_id = %s", (m,))[0]["tag_vec"],
                          str) for m in ids[:10])
