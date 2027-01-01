"""clients/anilist.py: what a catalogue costs in requests, and how long the
client waits when the server's minute is used up. No network."""
from __future__ import annotations

import httpx
import pytest

from malrec.clients import anilist
from malrec.clients.anilist import PAGE_SIZE, AniListClient


class Server:
    """Knows the even ids; counts LIMIT requests a minute from the first on."""
    LIMIT = 30

    def __init__(self):
        self.now, self.slept, self.asked = 1000.0, [], []
        self.began, self.used, self.errors_on = None, 0, set()

    def sleep(self, s):
        self.slept.append(s)
        self.now += s

    def post(self, url, json):
        if self.began is None or self.now >= self.began + 60:
            self.began, self.used = self.now, 0
        self.used += 1
        assert self.used <= self.LIMIT, "the server would answer 429"
        v = json["variables"]
        self.asked.append(v)
        have = sorted(i for i in v["ids"] if i % 2 == 0)
        at = (v["page"] - 1) * v["perPage"]
        body = {"data": {"Page": {"pageInfo": {"hasNextPage": at + v["perPage"] < len(have)},
                                  "media": [{"id": i, "idMal": i}
                                            for i in have[at:at + v["perPage"]]]}}}
        if v["page"] in self.errors_on:
            body = {"data": {"Page": None}, "errors": [{"message": "Internal Server Error"}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url), headers={
            "X-RateLimit-Limit": str(self.LIMIT),
            "X-RateLimit-Remaining": str(self.LIMIT - self.used)})


@pytest.fixture()
def server(monkeypatch):
    s = Server()
    monkeypatch.setattr(anilist.time, "sleep", s.sleep)
    monkeypatch.setattr(anilist.time, "monotonic", lambda: s.now)
    return s


def client(server) -> AniListClient:
    c = AniListClient(rpm=30)
    c._http = server
    return c


def test_what_anilist_lacks_costs_no_requests_of_its_own(server):
    al = client(server)
    got = al.media_by_mal_ids(range(1, 2001))
    assert sorted(got) == list(range(2, 2001, 2)) and not al.unsure
    assert len(server.asked) == 1000 / PAGE_SIZE                # not 2000 / PAGE_SIZE
    server.asked.clear()
    assert len(al.media_by_mal_ids([2, 4, 5])) == 2 and len(server.asked) == 1


def test_a_used_up_minute_costs_seconds_not_another_minute(server):
    al = client(server)
    t0 = server.now
    for _ in range(120):
        al.media_by_mal_ids([2])
    assert server.now - t0 < 4.3 * 60                           # two seconds a request, and a little
    assert max(server.slept) < 5


def test_a_page_with_errors_leaves_its_titles_open(server):
    server.errors_on = {2}
    al = client(server)
    got = al.media_by_mal_ids(range(1, 301))
    assert len(got) == PAGE_SIZE
    assert al.unsure == set(range(1, 301)) - set(got)
