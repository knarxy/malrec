"""scripts/nightly.sh: the night's jobs in their order, one that fails not in
the way of the next - run with stubs for the jobs and for `date`."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
JOBS = ("nightly_sample.sh", "weekly_upcoming.sh", "nightly_sync.sh")


@pytest.mark.parametrize("weekday, ran", [(1, JOBS), (2, (JOBS[0], JOBS[2])), (7, (JOBS[0], JOBS[2]))])
@pytest.mark.parametrize("code", [0, 1])
def test_the_night_in_its_order(tmp_path, weekday, ran, code):
    shutil.copy(SCRIPTS / "nightly.sh", tmp_path)
    for name in JOBS:
        (tmp_path / name).write_text(f'#!/bin/sh\necho {name} >> "{tmp_path}/ran"\nexit {code}\n')
    (tmp_path / "date").write_text(f"#!/bin/sh\necho {weekday}\n")
    for f in tmp_path.iterdir():
        f.chmod(0o755)
    subprocess.run([str(tmp_path / "nightly.sh")], cwd="/", timeout=30, check=False,
                   env=os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}"})
    assert (tmp_path / "ran").read_text().split() == list(ran)


def test_the_schedule_names_scripts_that_can_run():
    lines = [ln.split() for ln in (SCRIPTS / "malrec.cron").read_text().splitlines()
             if ln and ln[0].isdigit()]
    assert len(lines) == 3
    for ln in lines:
        script = SCRIPTS / Path(ln[6]).name
        assert os.access(script, os.X_OK), script
        assert int(ln[1]) != 2, "02:00 to 03:00 is skipped or repeated by daylight saving"
    for name in JOBS:
        assert os.access(SCRIPTS / name, os.X_OK)
