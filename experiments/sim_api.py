"""The API for the end-to-end simulation (scripts/sim.sh, `make sim-up`):
the real app on a copy of the database, every request signed in as one
account (SIM_USER, by default the server's MALREC_USER) - so the frontend and
a headless browser see what that account sees, and whatever they write lands
in the copy.

It refuses any database but the copy (malrec_sim), and sim.sh publishes it
on the host's loopback only, reached through an ssh tunnel (`make
sim-tunnel`). Not a server to keep running: `make sim-down` when done.
"""
from __future__ import annotations

import datetime as dt
import os
import sys

import uvicorn

from malrec import auth
from malrec.api import app
from malrec.db import one

DB = "malrec_sim"


def main() -> int:
    if not os.environ.get("DATABASE_URL", "").rstrip("/").endswith(f"/{DB}"):
        print(f"sim_api: only on the copy ({DB}), never the live database", file=sys.stderr)
        return 2
    user = os.environ.get("SIM_USER", "").strip()
    u = one("SELECT * FROM app_user WHERE lower(mal_username) = lower(%s)", (user,)) if user else None
    if u is None:
        print("sim_api: SIM_USER is no account in the copy", file=sys.stderr)
        return 2
    session = {"app_user_id": u["id"], "mal_username": u["mal_username"],
               "mal_user_id": u.get("mal_user_id") or 0, "access_token": None,
               "refresh_token": None, "token_hash": "simulation",
               "created_at": dt.datetime.now(dt.UTC)}
    # every caller of auth.current_session (access.viewer, /auth/me, the
    # session dependencies) looks it up at call time
    auth.current_session = lambda request: dict(session)
    uvicorn.run(app, host="0.0.0.0", port=18000, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
