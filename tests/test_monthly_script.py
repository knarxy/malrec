"""scripts/monthly_refresh.sh: once a month, made up after a break, and never
half done - run against a stub of docker that writes down what it is asked."""
from __future__ import annotations

import datetime as dt
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/monthly_refresh.sh"
MONTH = dt.datetime.now().astimezone().strftime("%Y-%m")
DOCKER = r"""#!/bin/sh
echo "$*" >> "$STUB/calls"
case "$*" in
  *"population refit"*) cat "$STUB/refit" ;;
  *"anilist-refresh"*) printf '{\n  "scope": "all",\n  "due": 3,\n  "fetched": 2\n}\n' ;;
  *"SELECT mal_username"*) printf 'user_a\nuser_b\n' ;;
  *"SELECT count"*) echo 2 ;;
  *"notify"*) cat >> "$STUB/mails" ;;
esac
case "$*" in *"$(cat "$STUB/breaks" 2>/dev/null || echo nothing)"*) exit 1 ;; esac
exit 0
"""

pytestmark = pytest.mark.skipif(shutil.which("flock") is None, reason="needs flock")


class Server:
    def __init__(self, path: Path):
        self.path, self.stub = path, path / "stub"
        self.stub.mkdir()
        docker = self.stub / "docker"
        docker.write_text(DOCKER)
        docker.chmod(0o755)
        self.refit(activated=22)
        self.breaks("nothing")

    def refit(self, **verdict):
        import json
        (self.stub / "refit").write_text(json.dumps({"candidate": 22, **verdict}, indent=2) + "\n")

    def breaks(self, at: str):
        (self.stub / "breaks").write_text(at)

    def run(self, **env) -> tuple[int, str]:
        """(exit code, what docker was asked in this run)."""
        (self.stub / "calls").write_text("")
        r = subprocess.run(["sh", str(SCRIPT)], env=os.environ | {
            "PATH": f"{self.stub}:{os.environ['PATH']}", "STUB": str(self.stub),
            "MALREC_DIR": str(self.path), **env}, capture_output=True, text=True, timeout=30,
            check=False)
        return r.returncode, (self.stub / "calls").read_text()

    def log(self, name="refresh.log") -> str:
        return (self.path / "logs" / name).read_text()

    def state(self) -> str:
        f = self.path / "logs/monthly.state"
        return f.read_text().strip() if f.exists() else ""


@pytest.fixture()
def server(tmp_path):
    return Server(tmp_path)


def test_the_first_night_does_the_month_and_the_others_end_at_once(server):
    code, asked = server.run()
    assert code == 0 and server.state() == f"{MONTH} done"
    assert "rebuilt user_a" in server.log() and "rebuilt user_b" in server.log()
    assert asked.index("anilist-refresh --scope all") < asked.index("population refit")
    assert 'anilist refreshed: {"scope":"all","due":3,"fetched":2}' in server.log()
    assert asked.index("population refit") < asked.index("train --user") < asked.index("notify monthly")
    log = server.log()
    assert server.run() == (0, "") and server.log() == log
    (server.path / "logs/monthly.state").write_text("2026-12 done\n")       # a new month
    assert "population refit" in server.run()[1]


def test_a_refused_model_is_a_finished_month(server):
    server.refit(kept=21, passed=False)
    code, asked = server.run()
    assert code == 0 and "train --user" not in asked and "notify monthly" in asked
    assert server.state() == f"{MONTH} done"


def test_a_failed_refit_mails_and_is_made_up_the_next_night(server):
    server.breaks("population refit")
    code, asked = server.run()
    assert code == 1 and "job-failed --job monthly" in asked and "train --user" not in asked
    assert server.state() == "" and "done (exit 1)" in server.log()
    server.breaks("nothing")
    code, asked = server.run()
    assert code == 0 and "population refit" in asked and "monthly_again" not in asked
    assert server.state() == f"{MONTH} done"


def test_a_restart_in_the_middle_is_told_and_what_stands_is_not_done_again(server):
    server.run()
    log = server.path / "logs/refresh.log"
    # the server went down after the new model went live, before the accounts
    log.write_text("".join(ln for ln in log.read_text().splitlines(keepends=True)
                           if "done (exit" not in ln))
    (server.path / "logs/monthly.state").write_text(f"{MONTH} refit\n")
    code, asked = server.run()
    assert code == 0 and "job-failed --job monthly_again" in asked
    assert "population refit" not in asked and "train --user user_b" in asked
    assert "anilist-refresh" not in asked
    assert server.state() == f"{MONTH} done"


def test_anilist_being_down_does_not_cost_the_month(server):
    server.breaks("anilist-refresh")
    code, asked = server.run()
    assert code == 0 and "population refit" in asked and server.state() == f"{MONTH} done"
    assert "anilist refresh FAILED (non-fatal)" in server.log()


def test_a_dry_run_leaves_the_month_and_the_accounts_alone(server):
    code, asked = server.run(DRY_RUN="1")
    assert code == 0 and "population refit --dry-run" in asked and "train --user" not in asked
    assert "anilist-refresh" not in asked
    assert server.state() == "" and not (server.path / "logs/refresh.log").exists()
    assert "accounts would be" in server.log("refresh-dryrun.log")
