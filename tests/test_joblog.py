"""The admin panel's reading of the scheduled jobs' logs (malrec.joblog)."""
from __future__ import annotations

import datetime as dt
import json
import time

import pytest

from malrec.joblog import JOBS, log_lines, status

START = dt.datetime.fromisoformat("2026-12-26T02:45:01+01:00")
NOON = START + dt.timedelta(hours=9)


def write(tmp_path, job, *parts, start="nightly run", end="done (exit 0)", minutes=29):
    """A log with an older, broken run before the one under test."""
    lines = ["=== 2026-12-25T02:45:01+01:00 nightly run ===", "Traceback (most recent call last):",
             "=== 2026-12-25T02:46:01+01:00 done (exit 1) ==="]
    lines += [f"=== {START.isoformat()} {start} ==="] + [
        p if isinstance(p, str) else json.dumps(p, indent=2) for p in parts]
    if end:
        lines.append(f"=== {(START + dt.timedelta(minutes=minutes)).isoformat()} {end} ===")
    (tmp_path / JOBS[job].log).write_text("\n".join(lines) + "\n")
    return status(JOBS[job], tmp_path, now=NOON)


def test_a_clean_run_says_what_it_did(tmp_path):
    r = {"new": 25, "renewed": 318, "unavailable": 8, "missed": 0, "retired": 0, "requests": 1000}
    s = write(tmp_path, "sample", "01:46:46  MAL ReadTimeout on /forum/topics (try 1)", r)
    assert s["state"] == "ok" and s["problems"] == [] and s["seconds"] == 29 * 60
    assert dt.datetime.fromisoformat(s["at"]) == START
    assert s["did"] == {"new": 25, "renewed": 318, "unavailable": 8, "missed": 0, "retired": 0}


def test_an_exit_code_is_a_failure_whatever_the_text_says(tmp_path):
    s = write(tmp_path, "sample", " Container malrec-db  Running", "Killed", end="done (exit 137)")
    assert s["state"] == "failed"
    assert s["problems"] == [{"code": "exit", "n": 137, "detail": "Killed"}]
    # a later step went through: still the line that says why
    s = write(tmp_path, "list_sync", "Killed", '{"cf_title_spread": 11.1}', end="done (exit 137)")
    assert s["state"] == "failed" and s["problems"][0]["detail"] == "Killed"


def test_one_account_far_up_in_a_long_log_is_not_lost(tmp_path):
    """The panel used to read the last 40 lines."""
    users = [{"user": "user_a", "error": "MalApiError: 403"}] + [
        {"user": f"user_{i}", "changed": i < 3} for i in range(40)]
    s = write(tmp_path, "list_sync", users)
    assert s["state"] == "partial" and s["did"] == {"accounts": 41, "rebuilt": 3}
    assert s["problems"] == [{"code": "account", "who": "user_a", "detail": "MalApiError: 403"}]

    s = write(tmp_path, "monthly", {"candidate": 20, "activated": 20, "passed": True},
              "rebuilt user_a", "rebuild of user_b FAILED (continuing)", "rebuilt user_c",
              "learn-weights failed (non-fatal)", {"curve": list(range(500))})
    assert s["state"] == "partial"
    assert s["did"] == {"candidate": 20, "activated": 20, "rebuilt": 2}
    assert s["problems"] == [{"code": "rebuild", "who": "user_b"},
                             {"code": "step", "detail": "learn-weights"}]


def test_the_season_read_before_the_lists(tmp_path):
    users = [{"user": "user_a", "changed": False}]
    s = write(tmp_path, "list_sync", {"season": 431}, users, '{"cf_title_spread": 11.1}')
    assert s["state"] == "ok" and s["did"] == {"accounts": 1, "rebuilt": 0, "season": 431}
    s = write(tmp_path, "list_sync", "season read failed (non-fatal)", users)
    assert s["state"] == "partial" and s["did"] == {"accounts": 1, "rebuilt": 0}
    assert s["problems"] == [{"code": "step", "detail": "season read"}]


def test_a_refused_model_is_no_failure(tmp_path):
    s = write(tmp_path, "monthly", 'anilist refreshed: {"scope":"all","due":30146,"fetched":20308}',
              {"candidate": 19, "prospective": {"status": "failed"}, "passed": False,
               "reason": "exam_worse", "kept": 18},
              end="done")                   # as the script ended its runs until 2026-12-26
    assert s["state"] == "ok"
    assert s["did"] == {"candidate": 19, "kept": 18, "anilist": 20308}


def test_backup_and_weekly(tmp_path):
    line = "2026-12-26T04:16:10+01:00 321M /opt/b/malrec-2026-12-26.dump; 7 kept, 3,2G total"
    assert write(tmp_path, "backup", line)["did"] == {"mb": 321.0, "kept": 7, "total_mb": 3276.8}
    s = write(tmp_path, "backup", "2026-12-26T04:15:01+01:00 only 3 GB free; backup skipped",
              end="done (exit 1)")
    assert s["state"] == "failed" and "only 3 GB free" in s["problems"][0]["detail"]
    s = write(tmp_path, "upcoming", {"catalog": 7165, "related": 12, "anilist": 676,
                                     "failed": {"user_a": "KeyError: 1"}})
    assert s["state"] == "partial" and s["did"] == {"catalog": 7165, "related": 12, "anilist": 676}
    assert s["problems"] == [{"code": "account", "who": "user_a", "detail": "KeyError: 1"}]


def test_mal_not_answering_is_told(tmp_path):
    s = write(tmp_path, "sample", {"stopped": "MAL did not answer"})
    assert s["state"] == "partial" and s["problems"] == [{"code": "stopped"}]


def test_running_broken_off_overdue_never(tmp_path):
    job = JOBS["sample"]
    assert status(job, tmp_path) == {"state": "never"}
    write(tmp_path, "sample", "01:46:46  reading", end=None)
    assert status(job, tmp_path, now=START + dt.timedelta(minutes=20))["state"] == "running"
    s = status(job, tmp_path, now=NOON)      # no end marker after hours: it died
    assert s["state"] == "failed" and s["problems"][0]["code"] == "cut_off"
    write(tmp_path, "sample", {"requests": 5, "new": 1})
    assert status(job, tmp_path, now=START + dt.timedelta(hours=27))["state"] == "overdue"


def test_a_log_from_before_the_markers(tmp_path):
    (tmp_path / "users.log").write_text(
        "02:16:12  synced user_a: 3 entries\n" * 300
        + json.dumps([{"user": "user_a", "changed": True}], indent=2) + "\n")
    s = status(JOBS["list_sync"], tmp_path)
    assert s["state"] == "ok" and s["seconds"] is None
    assert s["did"] == {"accounts": 1, "rebuilt": 1}
    assert len(log_lines(JOBS["list_sync"], tmp_path)) == 200


@pytest.fixture()
def utc(monkeypatch):
    """The container's zone."""
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_the_log_has_one_clock(tmp_path, utc):
    """The markers are in the host's zone, the jobs' lines in the container's."""
    start = "2026-12-26T00:30:00+01:00"      # the day before in UTC
    (tmp_path / "sample.log").write_text(f"=== {start} nightly sample ===\n"
                                         " Container malrec-db  Running\n"
                                         "23:59:59  MAL ReadTimeout (try 1)\n"
                                         "00:00:02  cf sample\n"
                                         "=== 2026-12-26T01:10:00+01:00 done (exit 0) ===\n")
    lines = log_lines(JOBS["sample"], tmp_path)
    at = [ln["at"] and dt.datetime.fromisoformat(ln["at"]).astimezone(dt.UTC).isoformat()
          for ln in lines]
    assert at == ["2026-12-25T23:30:00+00:00", None, "2026-12-25T23:59:59+00:00",
                  "2026-12-26T00:00:02+00:00", "2026-12-26T00:10:00+00:00"]
    assert [ln["text"] for ln in lines] == ["nightly sample", " Container malrec-db  Running",
                                            "MAL ReadTimeout (try 1)", "cf sample", "done (exit 0)"]
    assert [ln["flag"] for ln in lines] == [False, False, True, False, False]
