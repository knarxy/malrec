"""One-time full fetch of everything MAL and AniList can contribute.

Authorised as a single catalogue-wide pass. Two rules make that compatible
with fair use:

  * every response is written to Postgres the moment it arrives, and every
    item is stamped, so no request is ever repeated - not after a crash, not
    on a re-run, not ever;
  * requests stay under the rates measured to be safe (MAL ~1.5/s, AniList
    ~28/min), with backoff on any sign of load shedding.

Stages, in dependency order:

    MAL      mal_catalogue   every anime, via /anime/ranking?bypopularity   ~65 req
             cf_discover     usernames from forum topic listings             ~100 req
             cf_lists        those users' public lists                       ~5-6k req
             mal_details     rec graph + relations + stats, real audience    ~several k
    AniList  anilist_catalogue  tags, staff, stats, relations, 50 per req    ~600 req

The two hosts are rate-limited independently, so `--part mal` and
`--part anilist` run as separate processes in parallel.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import logging
import math
import re
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
from psycopg.types.json import Jsonb

from ..clients.mal import MalClient, _date, normalise_node
from ..db import conn, execute, one, query, refresh_franchises, scalar
from . import store

log = logging.getLogger(__name__)

CF_DISCOVER_TARGET = 6000        # usernames; ~88% turn out to have public lists
MAL_DETAILS_MIN_MEMBERS = 5000   # below this nothing is ever recommended anyway
FLUSH_EVERY = 50


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def name_hash(name: str) -> str:
    return hashlib.sha256(name.strip().lower().encode()).hexdigest()


# ------------------------------------------------------------ stage state --

def _state(stage: str) -> dict:
    row = one("SELECT cursor, done FROM fetch_state WHERE stage=%s", (stage,))
    return {"cursor": row["cursor"], "done": row["done"]} if row else {"cursor": {}, "done": False}


def _save(stage: str, cursor: dict, done: bool = False) -> None:
    execute(
        "INSERT INTO fetch_state (stage, cursor, done, updated_at) VALUES (%s,%s,%s,now())"
        " ON CONFLICT (stage) DO UPDATE SET cursor=EXCLUDED.cursor, done=EXCLUDED.done,"
        " updated_at=now()",
        (stage, Jsonb(cursor), done),
    )


# ------------------------------------------------------------- raw access --

def _shown(path: str) -> str:
    """The path as a log may keep it: without the username, which the sample
    does not keep either."""
    return re.sub(r"^/users/[^/]+", "/users/*", path)


def _raw_get(mal: MalClient, path: str, params: dict, tries: int = 6) -> tuple[int, dict]:
    """Like MalClient.get, but reports the final status instead of hiding it.

    The list fetch has to tell "this list is private" (403, permanent, stamp
    it) apart from "MAL is shedding load" (307/5xx, retry later), and the
    normal client deliberately collapses both into an empty dict.
    """
    for attempt in range(tries):
        mal._throttle()
        try:
            r = mal._http.get(path, params=params)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            log.warning("MAL %s on %s (try %d)", type(e).__name__, _shown(path), attempt + 1)
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 200:
            try:
                return 200, r.json()
            except ValueError:
                # a proxy's error page with a 200: as transient as a 5xx (ING-8)
                log.warning("MAL sent a 200 that is not JSON on %s (try %d)", _shown(path),
                            attempt + 1)
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
        if r.status_code in (403, 404):
            return r.status_code, {}
        # 307 to error.json, 429 and 5xx are all transient load shedding;
        # logged, so a long run can be watched for it
        log.warning("MAL shedding load: HTTP %s on %s (try %d)", r.status_code, _shown(path),
                    attempt + 1)
        time.sleep(min(60, 3 * 2 ** attempt))
    return 0, {}


# ---------------------------------------------------------- MAL catalogue --

def mal_catalogue(mal: MalClient) -> dict:
    """Walk /anime/ranking?ranking_type=bypopularity to the end.

    Popularity order reaches every anime anyone has listed, 500 at a time
    with full metadata, so the whole catalogue is ~65 requests.
    """
    st = _state("mal_catalogue")
    if st["done"]:
        return {"skipped": "already complete"}
    offset = int(st["cursor"].get("offset", 0))
    total = int(st["cursor"].get("total", 0))
    while True:
        status, d = _raw_get(mal, "/anime/ranking", {
            "ranking_type": "bypopularity", "limit": 500, "offset": offset,
            "nsfw": "true", "fields": "id,title,main_picture,alternative_titles,start_date,"
            "end_date,synopsis,mean,rank,popularity,num_list_users,num_scoring_users,nsfw,"
            "genres,media_type,status,num_episodes,start_season,source,"
            "average_episode_duration,rating,studios"})
        if status != 200:
            log.warning("catalogue page at offset %d failed (%s); will resume here", offset, status)
            _save("mal_catalogue", {"offset": offset, "total": total})
            return {"total": total, "stopped_at": offset}
        rows = d.get("data", [])
        store.upsert_anime([normalise_node(e["node"]) | {"mal_fetched_at": _now()} for e in rows])
        total += len(rows)
        offset += 500
        _save("mal_catalogue", {"offset": offset, "total": total})
        if offset % 5000 == 0:
            log.info("catalogue: %d anime stored", total)
        if len(rows) < 500 or "next" not in d.get("paging", {}):
            _save("mal_catalogue", {"offset": offset, "total": total}, done=True)
            log.info("catalogue complete: %d anime", total)
            return {"total": total}


# ----------------------------------------------------------- CF discovery --

def _app_user_hashes() -> set[str]:
    return {name_hash(r["mal_username"]) for r in query("SELECT mal_username FROM app_user")}


def _boards(mal: MalClient) -> list[dict]:
    """Every board and subboard of the forum, unread."""
    _, b = _raw_get(mal, "/forum/boards", {})
    boards = []
    for cat in b.get("categories", []):
        for board in cat.get("boards", []):
            boards.append({"board_id": board["id"], "offset": 0, "done": False})
            for sub in board.get("subboards", []) or []:
                boards.append({"board_id": board["id"], "subboard_id": sub["id"],
                               "offset": 0, "done": False})
    return boards


def cf_discover(mal: MalClient, target: int = CF_DISCOVER_TARGET) -> dict:
    """Collect usernames from forum topic listings.

    Each listing names the author and the latest poster of up to 100 topics,
    ~60 new users per request. App users are recorded as 'excluded' so their
    own lists can never leak into the data used to evaluate them.
    """
    st = _state("cf_discover")
    if st["done"]:
        return {"skipped": "already complete"}
    have = scalar("SELECT count(*) FROM cf_user") or 0
    if have >= target:
        _save("cf_discover", st["cursor"], done=True)
        return {"users": have}

    boards = st["cursor"].get("boards") or _boards(mal)
    excluded = _app_user_hashes()

    while have < target and any(not b["done"] for b in boards):
        for b in boards:
            if b["done"] or have >= target:
                continue
            params = {"board_id": b["board_id"], "limit": 100, "offset": b["offset"]}
            if b.get("subboard_id"):
                params["subboard_id"] = b["subboard_id"]
            status, d = _raw_get(mal, "/forum/topics", params)
            topics = d.get("data", []) if status == 200 else []
            names = set()
            for t in topics:
                for k in ("created_by", "last_post_created_by"):
                    n = (t.get(k) or {}).get("name")
                    if n:
                        names.add(n)
            if names:
                rows = [(name_hash(n), None if name_hash(n) in excluded else n,
                         "excluded" if name_hash(n) in excluded else "pending") for n in names]
                with conn() as c, c.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO cf_user (name_hash, name, state) VALUES (%s,%s,%s)"
                        " ON CONFLICT (name_hash) DO NOTHING", rows)
                    c.commit()
            b["offset"] += 100
            # deep pages of quiet boards stop yielding anyone new
            if len(topics) < 100 or b["offset"] >= 3000:
                b["done"] = True
            have = scalar("SELECT count(*) FROM cf_user") or 0
            _save("cf_discover", {"boards": boards})
        log.info("discovery: %d users known", have)

    _save("cf_discover", {"boards": boards}, done=True)
    return {"users": have}


# ---------------------------------------------------------------- CF lists --

# Requests start at exactly the configured rate (the client's limiter hands out
# slots under a lock); a few workers only let slow responses overlap instead of
# each one delaying the next start.
WORKERS = 3


def _fetch_list(mal: MalClient, name: str) -> tuple[int, list[dict]]:
    entries: list[dict] = []
    offset, status = 0, 200
    while True:
        status, d = _raw_get(mal, f"/users/{name}/animelist", {
            "fields": "list_status", "limit": 1000, "offset": offset, "nsfw": "true"})
        if status != 200:
            break
        entries.extend(d.get("data", []))
        if "next" not in d.get("paging", {}):
            break
        offset += 1000
    return status, entries


def _write_list(cur, user_id: int, entries: list[dict]) -> None:
    """The list's rows and its stamp; the username is dropped with it."""
    rows = []
    for e in entries:
        ls = e.get("list_status") or {}
        # MAL returns partial dates ("2015", "2015-04"); widen them
        rows.append((user_id, e["node"]["id"], ls.get("score") or 0,
                     ls.get("status") or "unknown", _date(ls.get("finish_date")),
                     ls.get("updated_at")))
    cur.executemany(
        "INSERT INTO cf_rating (user_id, mal_id, score, status, finished_at,"
        " updated_at) VALUES (%s,%s,%s,%s,%s,%s)"
        " ON CONFLICT (user_id, mal_id) DO NOTHING", rows)
    cur.execute(
        "UPDATE cf_user SET state='done', name=NULL, fetched_at=now(),"
        " n_entries=%s, n_scored=%s WHERE id=%s",
        (len(rows), sum(1 for r in rows if r[2] > 0), user_id))


def _store_list(u: dict, entries: list[dict]) -> bool:
    """A list just read, in one transaction: a new person's first, or a known
    one's exchanged for it. Not for someone who left the sample while it was
    being read (an account created meanwhile: store.leave_sample)."""
    try:
        with conn() as c, c.cursor() as cur:
            cur.execute("SELECT 1 FROM cf_user WHERE id=%s AND state IN ('pending', 'done')"
                        " FOR UPDATE", (u["id"],))
            if cur.fetchone() is None:
                return False
            cur.execute("DELETE FROM cf_rating WHERE user_id=%s", (u["id"],))
            _write_list(cur, u["id"], entries)
            c.commit()
    except Exception as e:  # noqa: BLE001
        # One malformed list must not end a multi-hour run. A known person's old
        # list stands; a new one keeps the name, to be retried once it is fixed.
        log.error("could not store list for cf_user %s: %s", u["id"], e)
        execute("UPDATE cf_user SET state='error' WHERE id=%s AND state='pending'", (u["id"],))
        return False
    return True


def cf_lists(mal: MalClient, workers: int = WORKERS) -> dict:
    """Fetch every pending user's public list. More `workers` only let more
    slow responses overlap; the client's limiter still decides how fast
    requests start."""
    excluded = _app_user_hashes()
    pending = query("SELECT id, name, name_hash FROM cf_user WHERE state='pending' ORDER BY id")
    for u in pending:
        if u["name_hash"] in excluded:
            execute("UPDATE cf_user SET state='excluded', name=NULL WHERE id=%s", (u["id"],))
    pending = [u for u in pending if u["name_hash"] not in excluded]
    log.info("lists: %d pending", len(pending))

    done = private = 0
    # An error or an interrupt drops the lists not yet started: leaving the
    # pool by `with` waited for the whole queue - hours of requests whose
    # results were then thrown away (audit 2026-10-23, ING-8)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(_fetch_list, mal, u["name"]): u for u in pending}
        for i, fut in enumerate(as_completed(futures)):
            u = futures[fut]
            status, entries = fut.result()
            if status in (403, 404):
                execute("UPDATE cf_user SET state='private', name=NULL, fetched_at=now()"
                        " WHERE id=%s", (u["id"],))
                private += 1
            elif status == 200 and _store_list(u, entries):
                done += 1
            # anything else is transient: the user stays pending for a later run
            if (i + 1) % 250 == 0:
                log.info("lists: %d/%d processed (%d stored, %d private)",
                         i + 1, len(pending), done, private)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return {"stored": done, "private": private}


# ------------------------------------------------------------- MAL details --

def mal_details(mal: MalClient, min_members: int = MAL_DETAILS_MIN_MEMBERS,
                targets: list[int] | None = None) -> dict:
    """Recommendation graph, relations and status statistics for every anime
    with a real audience that has not been fetched yet."""
    from .jobs import _collect

    if targets is None:
        targets = [r["mal_id"] for r in query(
            "SELECT mal_id FROM anime WHERE graph_fetched_at IS NULL"
            " AND coalesce(mal_num_list_users, 0) >= %s ORDER BY mal_popularity NULLS LAST",
            (min_members,))]
    log.info("details: %d anime pending (~%.0f min)", len(targets), len(targets) / 1.5 / 60)

    rec_edges: list = []
    rels: list = []
    nodes: list = []
    stats: list = []
    done_ids: list[int] = []
    fetched = 0

    def flush() -> None:
        nonlocal rec_edges, rels, nodes, stats, done_ids
        if not done_ids:
            return
        store.upsert_anime([x for x in nodes if x.get("title")])
        store.upsert_rec_edges(rec_edges)
        store.upsert_relations(rels)
        store.store_mal_stats(stats)
        store.mark_graph_fetched(done_ids)
        rec_edges, rels, nodes, stats, done_ids = [], [], [], [], []

    def fetch(aid: int) -> tuple[int, int, dict]:
        status, d = _raw_get(mal, f"/anime/{aid}", {
            "fields": "id,title,recommendations,related_anime,statistics,num_list_users"})
        return aid, status, d

    pool = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        for i, fut in enumerate(as_completed([pool.submit(fetch, a) for a in targets])):
            aid, status, d = fut.result()
            if status == 200 and d:
                fetched += 1
                _collect(aid, d, rec_edges, rels, nodes)
                st = ((d.get("statistics") or {}).get("status")) or {}
                dist = {k: int(v) for k, v in st.items() if str(v).isdigit()}
                started = sum(dist.get(k, 0) for k in ("watching", "completed", "on_hold", "dropped"))
                drop = dist.get("dropped", 0) / started if started >= 50 else None
                stats.append((aid, dist or None, drop, d))
                done_ids.append(aid)
            elif status == 404:
                done_ids.append(aid)          # gone for good
            if len(done_ids) >= FLUSH_EVERY:
                flush()
            if (i + 1) % 500 == 0:
                log.info("details: %d/%d", i + 1, len(targets))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        flush()
    if fetched:
        refresh_franchises()
    return {"fetched": fetched}


# ---------------------------------------------------------------- AniList --

def anilist_catalogue() -> dict:
    """AniList for every anime in the catalogue that lacks it."""
    from .ondemand import ensure_anilist
    ids = [r["mal_id"] for r in query(
        "SELECT mal_id FROM anime WHERE al_fetched_at IS NULL"
        " ORDER BY mal_popularity NULLS LAST")]
    log.info("anilist: %d anime pending (~%.0f min)", len(ids), math.ceil(len(ids) / 50) / 28)
    return {"fetched": ensure_anilist(ids)}


# --------------------------------------------------------------- backfill --
#
# Both stages above select what was never fetched. Anime enriched on demand
# before the full fetch existed were therefore skipped, although their stored
# payloads predate the fields it added (status/score distributions, staff) -
# and those are mostly the popular titles. This re-requests exactly those, once.

def backfill(mal: MalClient, min_members: int = MAL_DETAILS_MIN_MEMBERS) -> dict:
    from .ondemand import ensure_anilist
    out: dict = {}
    al_ids = [r["mal_id"] for r in query("""
        SELECT a.mal_id FROM anime a
         WHERE a.al_fetched_at IS NOT NULL AND a.al_score_dist IS NULL
           AND (a.al_average_score IS NOT NULL OR a.al_favourites IS NOT NULL
                OR EXISTS (SELECT 1 FROM anime_tag t WHERE t.mal_id = a.mal_id))
         ORDER BY a.mal_popularity NULLS LAST""")]
    log.info("backfill: %d anime lack AniList statistics", len(al_ids))
    out["anilist"] = ensure_anilist(al_ids, force=True)
    mal_ids = [r["mal_id"] for r in query(
        "SELECT mal_id FROM anime WHERE graph_fetched_at IS NOT NULL AND mal_status_dist IS NULL"
        " AND coalesce(mal_num_list_users, 0) >= %s ORDER BY mal_popularity NULLS LAST",
        (min_members,))]
    log.info("backfill: %d anime lack MAL statistics", len(mal_ids))
    out["mal"] = mal_details(mal, targets=mal_ids)
    return out


# ------------------------------------------------- keeping the sample current --
#
# Once the first lists are in, a little of the forum is read every night
# (scripts/nightly_sample.sh). Usernames are dropped when a list is stored, but
# not their hashes: whoever posts again is recognised, and their list, if it was
# read long ago, is exchanged for today's. Whoever is new joins the sample;
# their lists are also the exam of the next population model (service.exam_users).
#
# Before 2026-12-22 a monthly job looked for new people only, in the first page
# of replies of 40 topics: it found 80 and 55 in its last two runs, and 20,364 of
# 20,499 lists were from October or older.

SAMPLE_PAGES = 5                 # pages of 100 replies read per topic, the newest ones
SAMPLE_TOPICS = 20               # topics per board and turn, so every board's newest come first
SAMPLE_RENEW_DAYS = 60           # lists read since then are left alone
SAMPLE_RETIRE_DAYS = 365
SAMPLE_MAX_FAILS = 10            # lists in a row MAL did not answer for: stop


def _due(names: set[str], older_days: int, skip: set[int]) -> list[dict]:
    """The sampled lists behind these names that were read more than
    `older_days` ago. App users are 'excluded' there, never 'done'."""
    by_hash = {name_hash(n): n for n in names}
    rows = query("SELECT id, name_hash FROM cf_user WHERE state='done' AND name_hash = ANY(%s)"
                 " AND fetched_at < now() - make_interval(days => %s) ORDER BY id",
                 (list(by_hash), older_days))
    return [{"id": r["id"], "name": by_hash[r["name_hash"]]} for r in rows if r["id"] not in skip]


def _join(names: set[str], excluded: set[str], most: int) -> list[dict]:
    """Up to `most` of these names that the sample has never met, now pending."""
    known = {r["name_hash"] for r in query(
        "SELECT name_hash FROM cf_user WHERE name_hash = ANY(%s)", ([name_hash(n) for n in names],))}
    new = sorted(n for n in names if name_hash(n) not in known | excluded)[:max(0, most)]
    return [r for n in new for r in query(
        "INSERT INTO cf_user (name_hash, name, state, source)"
        " VALUES (%s, %s, 'pending', 'mal_sample') ON CONFLICT (name_hash) DO NOTHING"
        " RETURNING id, name", (name_hash(n), n))]


class _Forum:
    """MAL's forum as this turn reads it: every request counted, `left` to go."""

    def __init__(self, mal: MalClient, requests: int):
        self.mal, self.left, self.used, self.down = mal, requests, 0, False

    def get(self, path: str, params: dict) -> tuple[int, dict]:
        self.left, self.used = self.left - 1, self.used + 1
        return _raw_get(self.mal, path, params)

    def posters(self, topic: dict, since: str) -> set[str]:
        """Who replied in a topic, from its newest page back to `since`."""
        names: set[str] = set()
        end = topic.get("number_of_posts") or 1
        for _ in range(SAMPLE_PAGES):
            start = max(0, end - 100)
            status, p = self.get(f"/forum/topic/{topic['id']}",
                                 {"limit": end - start, "offset": start})
            posts = ((p.get("data") or {}).get("posts") or []) if status == 200 else []
            names |= {n for x in posts if (x.get("created_at") or since) >= since
                      and (n := (x.get("created_by") or {}).get("name"))}
            if start == 0 or not posts or (posts[0].get("created_at") or since) < since:
                break
            end = start
        return names

    def walk(self, boards: list[dict], since: str = "") -> Iterator[set[str]]:
        """The names met in every board's topics, the last answered first and
        SAMPLE_TOPICS of a board at a time, back to `since`. `boards` keeps the
        place, so a later turn goes on where this one's requests ran out."""
        while any(not b["done"] for b in boards):
            for b in boards:
                if b["done"]:
                    continue
                params = {"board_id": b["board_id"], "limit": 100, "offset": b["offset"]}
                if b.get("subboard_id"):
                    params["subboard_id"] = b["subboard_id"]
                status, d = self.get("/forum/topics", params)
                if status not in (200, 403, 404):
                    log.warning("sample: topic listing returned %s, stopping this turn", status)
                    self.down = True
                    return
                topics = d.get("data", []) if status == 200 else []
                more = len(topics) == 100
                if since:                       # sorted by the last reply
                    recent = [t for t in topics if (t.get("last_post_created_at") or "") >= since]
                    more, topics = more and len(recent) == len(topics), recent
                at = b.get("topic", 0)
                if at == 0:
                    yield {n for t in topics for k in ("created_by", "last_post_created_by")
                           if (n := (t.get(k) or {}).get("name"))}
                for t in topics[at:at + SAMPLE_TOPICS]:
                    names = self.posters(t, since)
                    b["topic"] = at = at + 1
                    yield names
                    if self.left <= 0:
                        break
                if at >= len(topics):           # this page of the listing is through
                    b["offset"], b["topic"], b["done"] = b["offset"] + 100, 0, not more
                if self.left <= 0:
                    return


def cf_sample(mal: MalClient, requests: int = 1000, new: int = 25,
              older_days: int = SAMPLE_RENEW_DAYS, retire_days: int = SAMPLE_RETIRE_DAYS) -> dict:
    """One turn of keeping the sample current, of about `requests` MAL
    requests: first what was posted since the last turn began (what they do
    not reach is left out), then further back from where the last turn stopped
    (fetch_state 'cf_sample').

    Up to `new` people the sample has never met join it, and as many of the
    lists nobody has read for `retire_days` leave it. A known person's list
    older than `older_days` is read again; one that is private or empty by now
    stays as it is stored and is not asked for again."""
    cursor = _state("cf_sample")["cursor"] or {}
    began, since = _now().isoformat(timespec="seconds"), cursor.get("began")
    forum = _Forum(mal, requests)
    fresh = _boards(mal)
    if not fresh:
        return {"stopped": "MAL did not answer"}
    back = cursor.get("back") or [dict(b) for b in fresh]
    skip, excluded = set(cursor.get("skip") or []), _app_user_hashes()
    out = {"new": 0, "renewed": 0, "unavailable": 0, "missed": 0}
    in_a_row = 0

    def read(people: list[dict], joining: bool, pool: ThreadPoolExecutor) -> None:
        nonlocal in_a_row
        for u, (status, entries) in zip(people, pool.map(lambda u: _fetch_list(mal, u["name"]),
                                                         people)):
            n = 1 + len(entries) // 1000
            forum.left, forum.used = forum.left - n, forum.used + n
            if status in (403, 404) or (status == 200 and not entries):
                out["unavailable"] += 1
                if joining:
                    execute("UPDATE cf_user SET state='private', name=NULL, fetched_at=now()"
                            " WHERE id=%s AND state='pending'", (u["id"],))
                else:
                    skip.add(u["id"])
            elif status == 200 and _store_list(u, entries):
                out["new" if joining else "renewed"] += 1
            else:
                out["missed"] += 1              # a new one stays pending for the next turn
            in_a_row = in_a_row + 1 if status == 0 else 0

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        read(query("SELECT id, name FROM cf_user WHERE state='pending' ORDER BY id LIMIT %s", (new,)),
             True, pool)
        for boards, until in ((fresh, since), (back, "")) if since else ((back, ""),):
            for names in forum.walk(boards, until):
                read(_due(names, older_days, skip), False, pool)
                read(_join(names, excluded, new - out["new"]), True, pool)
                if in_a_row >= SAMPLE_MAX_FAILS:
                    forum.down = True
                if forum.left <= 0 or forum.down:
                    break
            if forum.left <= 0 or forum.down:
                break
    _save("cf_sample", {"began": since if forum.down else began, "back": back,
                        "skip": sorted(skip)},
          done=all(b["done"] for b in back))
    retired = query("""
        UPDATE cf_user SET state = 'retired' WHERE id IN (
            SELECT id FROM cf_user WHERE state = 'done'
               AND fetched_at < now() - make_interval(days => %s)
             ORDER BY fetched_at LIMIT %s)
        RETURNING id""", (retire_days, out["new"]))
    if retired:
        execute("DELETE FROM cf_rating WHERE user_id = ANY(%s)", ([r["id"] for r in retired],))
    result: dict = {**out, "retired": len(retired), "requests": forum.used}
    if forum.down:
        result["stopped"] = "MAL did not answer"
    log.info("cf sample: %s", result)
    return result


# ----------------------------------------------------------------- runner --

def run(part: str) -> dict:
    out: dict = {}
    if part in ("mal", "all"):
        with MalClient() as mal:
            out["mal_catalogue"] = mal_catalogue(mal)
            out["cf_discover"] = cf_discover(mal)
            out["cf_lists"] = cf_lists(mal)
            out["mal_details"] = mal_details(mal)
    if part in ("anilist", "all"):
        out["anilist_catalogue"] = anilist_catalogue()
    if part == "backfill":
        with MalClient() as mal:
            out["backfill"] = backfill(mal)
    log.info("full fetch (%s) finished: %s", part, out)
    return out

