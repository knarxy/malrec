"""The scheduled jobs' logs, read for the admin panel: how the last run went,
what it did in numbers, and the whole log of that run.

Every script in scripts/ writes a marker when it starts and one when it ends:

    === 2026-12-26T02:45:01+01:00 nightly sample ===
    === 2026-12-26T03:13:50+01:00 done (exit 0) ===

A run's state comes from these and from the results the job itself prints,
never from words in its text: a healthy monthly run says "failed" when the
gate refuses a model, and a run the kernel killed says nothing at all.

Codes and numbers only: the app words them (app/src/i18n.tsx, "adm.job.*",
"adm.jobstate.*", "adm.problem.*").
"""
from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

MARK = re.compile(r"^=== (\d{4}-\d\d-\d\dT\S+) (.*?) ===$")
DONE = re.compile(r"^done(?: \(exit (\d+)\))?$")
CLOCK = re.compile(r"^(\d\d:\d\d:\d\d)  (.*)$")        # cli._setup's log format
STEP_FAILED = re.compile(r"^(.+?) failed \(non-fatal\)", re.IGNORECASE)
BACKUP = re.compile(r"^\S+ ([\d.,]+)([KMGT]) \S+; (\d+) kept, ([\d.,]+)([KMGT]) total$")
# lines worth a look; only for the eye, the state does not depend on it
FLAG = re.compile(r"Traceback|\bfailed\b|\w+(?:Error|Exception|Timeout)\b|\bKilled\b"
                  r"|\(try \d+\)|\bskipped\b|\"(?:error|stopped)\"|\(exit [1-9]", re.IGNORECASE)
# a log from before its script wrote markers: this much of its end is shown
UNMARKED_LINES = 200
_MB = {"K": 1 / 1024, "M": 1.0, "G": 1024.0, "T": 1024.0 ** 2}


@dataclass
class Run:
    lines: list[str]
    start: dt.datetime | None = None
    end: dt.datetime | None = None
    exit: int = 0


def last_run(path: Path) -> Run:
    """The log from its last start marker on."""
    lines = [ln for ln in path.read_text(errors="replace").splitlines() if ln.strip()]
    for i in range(len(lines) - 1, -1, -1):
        m = MARK.match(lines[i])
        if m and not DONE.match(m[2]):
            run = Run(lines[i:], start=dt.datetime.fromisoformat(m[1]))
            break
    else:
        return Run(lines[-UNMARKED_LINES:],
                   end=dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC))
    for ln in run.lines:
        if (m := MARK.match(ln)) and (d := DONE.match(m[2])):
            run.end, run.exit = dt.datetime.fromisoformat(m[1]), int(d[1] or 0)
    return run


# ------------------------------------------------------ what each job did --

def _printed(lines: list[str]) -> list:
    """The JSON results in the log, as json.dumps(indent=2) prints them: from
    a bracket alone on its line to the one that closes it."""
    out, start = [], None
    for i, ln in enumerate(lines):
        if ln in ("{", "["):
            start = i
        elif start is not None and ln in ("}", "]"):
            try:
                out.append(json.loads("\n".join(lines[start:i + 1])))
            except ValueError:
                pass
            start = None
    return out


def _result(lines: list[str], *keys: str) -> dict:
    """The last printed object with one of `keys`."""
    return next((r for r in reversed(_printed(lines))
                 if isinstance(r, dict) and any(k in r for k in keys)), {})


def _ints(d: dict, *keys: str) -> dict:
    return {k: d[k] for k in keys if isinstance(d.get(k), int)}


Read = tuple[dict, list[dict]]              # what it did, what went wrong in it


def _sample(lines: list[str]) -> Read:
    r = _result(lines, "requests", "stopped")
    return (_ints(r, "new", "renewed", "unavailable", "missed", "retired"),
            [{"code": "stopped"}] if r.get("stopped") else [])


def _list_sync(lines: list[str]) -> Read:
    rows = next((r for r in reversed(_printed(lines)) if isinstance(r, list)
                 and all(isinstance(u, dict) and "user" in u for u in r)), None)
    if rows is None:
        return {}, []
    bad = [u for u in rows if u.get("error")]
    return ({"accounts": len(rows),
             "rebuilt": sum(bool(u.get("changed")) for u in rows if not u.get("error")),
             **_ints(_result(lines, "season"), "season")},
            [{"code": "account", "who": u["user"], "detail": u["error"]} for u in bad])


def _upcoming(lines: list[str]) -> Read:
    r = _result(lines, "catalog")
    return (_ints(r, "catalog", "related", "anilist"),
            [{"code": "account", "who": u, "detail": e} for u, e in (r.get("failed") or {}).items()])


def _backup(lines: list[str]) -> Read:
    m = next((m for ln in reversed(lines) if (m := BACKUP.match(ln))), None)
    if m is None:
        return {}, []

    def mb(value: str, unit: str) -> float:
        return round(float(value.replace(",", ".")) * _MB[unit], 1)
    return {"mb": mb(m[1], m[2]), "kept": int(m[3]), "total_mb": mb(m[4], m[5])}, []


def _monthly(lines: list[str]) -> Read:
    fit = _result(lines, "candidate")
    did = _ints(fit, "candidate", "activated", "kept")
    if "activated" in did:
        did["rebuilt"] = sum(ln.startswith("rebuilt ") for ln in lines)
    al = next((ln for ln in lines if ln.startswith("anilist refreshed: ")), None)
    if al:
        try:
            did["anilist"] = int(json.loads(al.split(": ", 1)[1])["fetched"])
        except (ValueError, KeyError, TypeError):
            pass
    return did, [{"code": "rebuild", "who": m[1]} for ln in lines
                 if (m := re.match(r"rebuild of (\S+) FAILED", ln))]


@dataclass(frozen=True)
class Job:
    log: str
    every_h: float                           # overdue when the last run is older
    longest_h: float                         # still running at most this long
    read: Callable[[list[str]], Read]


# the longest run counts the wait for the refresh lock (scripts/*.sh)
JOBS = {
    "sample": Job("sample.log", 26, 3, _sample),
    "list_sync": Job("users.log", 26, 10, _list_sync),
    "backup": Job("backup.log", 26, 2, _backup),
    "upcoming": Job("upcoming.log", 24 * 8, 6, _upcoming),
    "monthly": Job("refresh.log", 24 * 32, 10, _monthly),
}


def _last_words(lines: list[str]) -> str:
    """What a run that broke off said last: its last line worth a look (a
    later step may still have printed its own result), else its last line."""
    said = [ln.strip()[:300] for ln in lines if not MARK.match(ln) and len(ln.strip()) > 2
            and not ln.startswith(" Container ")]
    return next((ln for ln in reversed(said) if FLAG.search(ln)), said[-1] if said else "")


def status(job: Job, logs: Path, now: dt.datetime | None = None) -> dict:
    """The last run: state, when, how long, what it did, what went wrong.

    failed   it ended with an error, or broke off without an end marker
    partial  it ran through, but a part of it failed (an account, a step)
    overdue  the last run is older than the schedule allows"""
    path = logs / job.log
    if not path.exists():
        return {"state": "never"}
    now = now or dt.datetime.now(dt.UTC)
    run = last_run(path)
    at = run.start or run.end
    assert at is not None                    # last_run sets one of them
    out: dict = {"at": at.isoformat(), "seconds": None, "did": {}, "problems": []}
    if run.end is None and now - at < dt.timedelta(hours=job.longest_h):
        return {**out, "state": "running"}
    if run.start and run.end:
        out["seconds"] = round((run.end - run.start).total_seconds())
    did, problems = job.read(run.lines)
    problems += [{"code": "step", "detail": m[1]} for ln in run.lines
                 if (m := STEP_FAILED.match(ln))]
    broke = run.end is None or run.exit != 0
    if broke:
        problems.insert(0, {"code": "cut_off" if run.end is None else "exit", "n": run.exit,
                            "detail": _last_words(run.lines)})
    overdue = now - at > dt.timedelta(hours=job.every_h)
    return {**out, "did": did, "problems": problems,
            "state": "failed" if broke else "overdue" if overdue
            else "partial" if problems else "ok"}


def log_lines(job: Job, logs: Path) -> list[dict]:
    """The last run's whole log, a time to each line that has one. The markers
    carry their offset, the jobs' own lines only a clock in the container's
    zone (UTC): both become moments, which the browser shows in its own zone."""
    path = logs / job.log
    if not path.exists():
        return []
    run = last_run(path)
    out, at = [], run.start
    for ln in run.lines:
        text, when = ln, None
        if m := MARK.match(ln):
            at = when = dt.datetime.fromisoformat(m[1])
            text = m[2]
        elif at is not None and (m := CLOCK.match(ln)):
            # the day is the one that brings it closest to the line before
            near = at.astimezone().replace(tzinfo=None)
            t = dt.datetime.combine(near.date(), dt.time.fromisoformat(m[1]))
            t += dt.timedelta(days=round((near - t) / dt.timedelta(days=1)))
            at = when = t.astimezone()
            text = m[2]
        out.append({"at": when.isoformat() if when else None, "text": text,
                    "flag": bool(FLAG.search(ln))})
    return out
