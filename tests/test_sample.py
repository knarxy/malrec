"""Keeping the population sample current (fullfetch.cf_sample), with MAL faked."""
from __future__ import annotations

import datetime as dt

import pytest
from psycopg.types.json import Jsonb

from malrec.db import execute, query, scalar
from malrec.ingest import fullfetch

PREFIX = "zz_sample_test_"
OLD, NEW = "2026-12-01T10:00:00+00:00", "2099-01-01T10:00:00+00:00"


class Mal:
    """Two boards of three topics: an author, a last poster and four repliers
    each, everyone with a list. `posted` is when a topic was answered last."""

    def __init__(self):
        self.asked: list[str] = []              # whose lists were read
        self.calls: list[tuple[str, dict]] = []
        self.lists: dict[str, tuple[int, list[dict]]] = {}
        self.posted: dict[int, str] = {}
        self.down: str | None = None            # the paths MAL does not answer

    def get(self, mal, path, params, tries=6):
        self.calls.append((path, dict(params)))
        if self.down is not None and path.startswith(self.down):
            return 0, {}
        if path == "/forum/boards":
            return 200, {"categories": [{"boards": [{"id": 1}, {"id": 2}]}]}
        if path == "/forum/topics":
            b = params["board_id"]
            topics = [{"id": b * 10 + k, "number_of_posts": 4,
                       "last_post_created_at": self.posted.get(b * 10 + k, OLD),
                       "created_by": {"name": f"{PREFIX}author{b}{k}"},
                       "last_post_created_by": {"name": f"{PREFIX}last{b}{k}"}} for k in range(3)]
            topics.sort(key=lambda t: t["last_post_created_at"], reverse=True)
            return 200, {"data": topics if params["offset"] == 0 else []}
        if path.startswith("/forum/topic/"):
            t = int(path.rsplit("/", 1)[1])
            return 200, {"data": {"posts": [
                {"created_at": self.posted.get(t, OLD) if k == 3 else OLD,
                 "created_by": {"name": f"{PREFIX}reply{t}{k}"}} for k in range(4)]}}
        name = path.split("/")[2]
        self.asked.append(name)
        status, data = self.lists.get(name, (200, [_entry(2, 8), _entry(3, 0)]))
        return status, {"data": data}


def _entry(mal_id: int, score: int) -> dict:
    return {"node": {"id": mal_id}, "list_status": {"score": score, "status": "completed",
                                                    "finish_date": "2026-11",
                                                    "updated_at": "2026-11-20T10:00:00+00:00"}}


PEOPLE = ([f"{PREFIX}{k}{b}{t}" for k in ("author", "last") for b in (1, 2) for t in range(3)]
          + [f"{PREFIX}reply{b * 10 + t}{k}" for b in (1, 2) for t in range(3) for k in range(4)])


@pytest.fixture()
def mal(monkeypatch):
    try:
        scalar("SELECT 1")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    fake = Mal()
    monkeypatch.setattr(fullfetch, "_raw_get", fake.get)
    monkeypatch.setattr(fullfetch, "_app_user_hashes",
                        lambda: {fullfetch.name_hash(f"{PREFIX}author10")})
    saved = query("SELECT cursor, done FROM fetch_state WHERE stage='cf_sample'")
    execute("DELETE FROM fetch_state WHERE stage='cf_sample'")
    yield fake
    execute("DELETE FROM cf_user WHERE name_hash = ANY(%s)",
            ([fullfetch.name_hash(n) for n in PEOPLE],))
    execute("DELETE FROM fetch_state WHERE stage='cf_sample'")
    if saved:
        execute("INSERT INTO fetch_state (stage, cursor, done) VALUES ('cf_sample', %s, %s)",
                (Jsonb(saved[0]["cursor"]), saved[0]["done"]))


def _sampled(name: str, days_old: int, state: str = "done", mal_id: int = 1) -> int:
    uid = scalar("INSERT INTO cf_user (name_hash, state, n_entries, n_scored, fetched_at,"
                 " discovered_at) VALUES (%s, %s, 1, 1, now() - make_interval(days => %s),"
                 " now() - make_interval(days => %s)) RETURNING id",
                 (fullfetch.name_hash(name), state, days_old, days_old))
    execute("INSERT INTO cf_rating (user_id, mal_id, score, status) VALUES (%s, %s, 5, 'completed')",
            (uid, mal_id))
    return uid


def _ratings(uid: int) -> dict[int, int]:
    return {r["mal_id"]: r["score"]
            for r in query("SELECT mal_id, score FROM cf_rating WHERE user_id=%s", (uid,))}


def _state_of(name: str) -> dict | None:
    r = query("SELECT name, state, n_entries, n_scored, fetched_at > now() - interval '1 hour' AS now"
              " FROM cf_user WHERE name_hash=%s", (fullfetch.name_hash(name),))
    return r[0] if r else None


STORED = {"name": None, "state": "done", "n_entries": 2, "n_scored": 1, "now": True}


def test_known_lists_are_read_again_when_old(mal):
    old = _sampled(f"{PREFIX}reply100", 90)
    young = _sampled(f"{PREFIX}reply101", 10)
    gone = _sampled(f"{PREFIX}reply102", 90)
    empty = _sampled(f"{PREFIX}reply103", 90)
    app = _sampled(f"{PREFIX}author10", 90, state="excluded")
    broken = _sampled(f"{PREFIX}reply110", 90)
    mal.lists = {f"{PREFIX}reply102": (403, []), f"{PREFIX}reply103": (200, []),
                 f"{PREFIX}reply110": (0, [])}
    out = fullfetch.cf_sample(None, new=0)
    assert (out["renewed"], out["unavailable"], out["missed"], out["new"]) == (1, 2, 1, 0)
    assert _ratings(old) == {2: 8, 3: 0} and _state_of(f"{PREFIX}reply100") == STORED
    assert all(_ratings(u) == {1: 5} for u in (young, gone, empty, app, broken))
    # nobody joined, and neither the young list nor the app user's was asked for
    assert _state_of(f"{PREFIX}reply111") is None
    assert set(mal.asked) == {f"{PREFIX}reply{k}" for k in ("100", "102", "103", "110")}


def test_new_people_join_up_to_the_number_and_no_name_stays(mal):
    mal.lists = {n: (403, []) for n in PEOPLE if "last" in n}
    out = fullfetch.cf_sample(None, new=5)
    assert out["new"] == 5 and _state_of(f"{PREFIX}author10") is None        # an app user
    rows = [s for n in PEOPLE if (s := _state_of(n))]
    assert sum(r == STORED for r in rows) == 5
    assert all(r["state"] == "private" for r in rows if r != STORED)
    assert all(r["name"] is None for r in rows)
    # everybody else later; whoever's list MAL did not answer for keeps their place
    mal.lists[f"{PREFIX}reply200"] = (0, [])
    execute("DELETE FROM fetch_state WHERE stage='cf_sample'")
    out = fullfetch.cf_sample(None, new=1000)
    assert out["missed"] == 1 and _state_of(f"{PREFIX}reply200")["state"] == "pending"
    del mal.lists[f"{PREFIX}reply200"]
    mal.asked.clear()
    assert fullfetch.cf_sample(None, new=1000)["new"] == 1 and mal.asked == [f"{PREFIX}reply200"]
    assert _state_of(f"{PREFIX}reply200") == STORED


def test_a_turn_ends_with_its_requests_and_the_next_goes_on(mal):
    ids = [_sampled(f"{PREFIX}reply{t}0", 90) for t in (10, 11, 12, 20, 21, 22)]
    total, turns = 0, 0
    while total < 6 and turns < 20:
        total, turns = total + fullfetch.cf_sample(None, requests=4, new=0)["renewed"], turns + 1
    assert total == 6 and turns > 1 and sorted(mal.asked) == sorted(
        f"{PREFIX}reply{t}0" for t in (10, 11, 12, 20, 21, 22))
    assert all(_ratings(u) == {2: 8, 3: 0} for u in ids)


def test_the_next_turn_reads_what_was_posted_since(mal):
    fullfetch.cf_sample(None, new=0)                    # the whole forum, once
    ids = {k: _sampled(f"{PREFIX}reply21{k}", 90) for k in (0, 3)}
    mal.calls.clear()
    mal.posted[21] = NEW
    out = fullfetch.cf_sample(None, new=0)
    # the one topic answered since, and in it whoever wrote since
    assert [p for p, _ in mal.calls if p.startswith("/forum/topic/")] == ["/forum/topic/21"]
    assert out["renewed"] == 1 and _ratings(ids[3]) == {2: 8, 3: 0} and _ratings(ids[0]) == {1: 5}


def test_a_long_topic_is_read_from_its_end(monkeypatch):
    asked = []

    def raw_get(mal, path, params, tries=6):
        a, n = params["offset"], params["limit"]
        asked.append((a, n))
        return 200, {"data": {"posts": [{"created_at": f"2026-{1 + k // 100:02d}-01T00:00:00+00:00",
                                         "created_by": {"name": f"p{k}"}} for k in range(a, a + n)]}}
    monkeypatch.setattr(fullfetch, "_raw_get", raw_get)
    forum = fullfetch._Forum(None, 100)
    names = forum.posters({"id": 1, "number_of_posts": 850}, "2026-08-01T00:00:00+00:00")
    assert names == {f"p{k}" for k in range(700, 850)} and asked == [(750, 100), (650, 100)]
    asked.clear()
    assert len(forum.posters({"id": 1, "number_of_posts": 850}, "")) == 500 and len(asked) == 5
    asked.clear()
    assert len(forum.posters({"id": 1, "number_of_posts": 30}, "")) == 30 and asked == [(0, 30)]


def test_nothing_is_lost_when_mal_does_not_answer(mal):
    fullfetch.cf_sample(None, new=0)
    before = query("SELECT cursor FROM fetch_state WHERE stage='cf_sample'")[0]["cursor"]
    mal.down = "/forum/boards"
    assert fullfetch.cf_sample(None, new=0) == {"stopped": "MAL did not answer"}
    mal.down = "/forum/topics"
    assert "stopped" in fullfetch.cf_sample(None, new=0)
    after = query("SELECT cursor FROM fetch_state WHERE stage='cf_sample'")[0]["cursor"]
    assert after["began"] == before["began"]            # the night is read again


def test_the_longest_unread_leave_for_the_new(mal):
    old = [_sampled(f"{PREFIX}reply22{k}", 5000 - k) for k in range(3)]
    mal.lists = {f"{PREFIX}reply22{k}": (403, []) for k in range(3)}
    out = fullfetch.cf_sample(None, new=2)
    assert out["new"] == out["retired"] == 2
    assert [_ratings(u) for u in old] == [{}, {}, {1: 5}]


def test_a_list_is_not_stored_for_someone_who_left_the_sample(mal):
    from malrec.db import conn
    from malrec.ingest.store import leave_sample
    uid = _sampled(f"{PREFIX}reply100", 90)
    with conn() as c, c.cursor() as cur:        # an account is created while MAL answers
        leave_sample(cur, f"{PREFIX}reply100")
        c.commit()
    assert not fullfetch._store_list({"id": uid}, [_entry(2, 8)])
    assert _ratings(uid) == {} and scalar("SELECT state FROM cf_user WHERE id=%s", (uid,)) == "excluded"


def test_the_exam_is_the_last_months_new_people(mal):
    from malrec.recsys.service import exam_users
    since = dt.datetime.now(dt.UTC) - dt.timedelta(days=80)
    renewed = _sampled(f"{PREFIX}reply100", 90)
    weeks = [_sampled(f"{PREFIX}reply20{k}", d) for k, d in enumerate((0, 10, 25))]
    before = _sampled(f"{PREFIX}reply210", 60)
    execute("UPDATE cf_user SET n_scored = 50, fetched_at = now() WHERE id = ANY(%s)",
            ([renewed, before, *weeks],))
    ids = exam_users(since)
    # not a list read again, nor the month before's, which trains the candidate
    assert ids >= set(weeks) and not ids & {renewed, before}


def test_no_username_reaches_the_log(caplog, monkeypatch):
    class Http:
        def get(self, path, params):
            return type("R", (), {"status_code": 307})()
    client = type("M", (), {"_throttle": lambda self: None, "_http": Http()})()
    monkeypatch.setattr(fullfetch.time, "sleep", lambda s: None)
    assert fullfetch._raw_get(client, "/users/somebody/animelist", {}) == (0, {})
    assert "somebody" not in caplog.text and "/users/*/animelist" in caplog.text
