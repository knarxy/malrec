"""The catalogue's refresh: MAL's whole ranking every week (MalClient.catalogue,
jobs.sync_catalog), AniList's every month (jobs.refresh_anilist)."""
from __future__ import annotations

import pytest

from malrec.clients.mal import MalClient
from malrec.ingest import jobs, ondemand


def pages(monkeypatch, *answers):
    asked = []
    left = iter(answers)

    def get(self, path, params=None, tries=5):
        asked.append((path, params["ranking_type"], params["offset"]))
        return next(left)
    monkeypatch.setattr(MalClient, "get", get)
    monkeypatch.setattr(jobs, "MalClient", lambda: MalClient(client_id="test"))
    return asked


def page(*ids, more=True):
    return {"data": [{"node": {"id": i, "title": f"t{i}"}} for i in ids],
            "paging": {"next": "…"} if more else {}}


def test_the_walk_ends_on_the_page_without_a_next(monkeypatch):
    asked = pages(monkeypatch, page(1, 2), page(3, 4), page(5, more=False))
    with MalClient(client_id="test") as mal:
        got = [[n["id"] for n in nodes] for nodes in mal.catalogue(limit=2)]
    assert got == [[1, 2], [3, 4], [5]]
    assert asked == [("/anime/ranking", "bypopularity", k) for k in (0, 2, 4)]


def test_an_empty_page_is_an_error_not_the_end(monkeypatch):
    pages(monkeypatch, page(1, 2), {"data": [], "paging": {}})
    with MalClient(client_id="test") as mal, pytest.raises(RuntimeError, match="offset 2"):
        list(mal.catalogue(limit=2))


def test_every_page_is_stored_as_it_arrives(monkeypatch):
    """What came before MAL stopped answering is kept."""
    stored = []
    pages(monkeypatch, page(1, 2), page(3), {})
    monkeypatch.setattr(jobs.store, "upsert_anime", lambda rows: stored.extend(rows))
    monkeypatch.setattr(jobs, "log_ingest", lambda *a: None)
    with pytest.raises(RuntimeError):
        jobs.sync_catalog()
    assert [r["mal_id"] for r in stored] == [1, 2, 3] and all(r["mal_fetched_at"] for r in stored)


def test_the_monthly_round_reads_what_is_stale(monkeypatch):
    seen = {}

    def query(sql, args):
        seen.update(sql=sql, **args)
        return [{"mal_id": 7}]
    monkeypatch.setattr(jobs, "query", query)
    monkeypatch.setattr(jobs, "log_ingest", lambda *a: None)
    monkeypatch.setattr(ondemand, "ensure_anilist", lambda ids, force: len(ids))
    assert jobs.refresh_anilist("all") == {"scope": "all", "due": 1, "fetched": 1}
    # a run made up within the month leaves out what was read already, and the
    # next month's finds all of it due
    assert "al_fetched_at <" in seen["sql"] and 1 < seen["age"].days < 28
    assert "currently_airing" not in seen["sql"]
    jobs.refresh_anilist("recent")
    assert "currently_airing" in seen["sql"] and seen["age"].days < 7
    with pytest.raises(ValueError, match="recent"):
        jobs.refresh_anilist("monthly")
