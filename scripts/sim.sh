#!/bin/bash
# The end-to-end simulation's server side (make sim-up / sim-down / sim-status):
# the API (experiments/sim_api.py) on a copy of the database, every request
# signed in as one account (SIM_USER, else the .env's MALREC_USER), published
# on the host's loopback only. The frontend from Vite reaches it through an
# ssh tunnel (make sim-tunnel, make sim-ui), a headless browser through the
# frontend (make sim-shots).
#
#   sim.sh up [--fresh]   the copy from the newest backup (again with --fresh),
#                         then the API; the code as last synced
#   sim.sh down           the API stopped and the copy dropped (it holds
#                         account data: drop it when done)
#   sim.sh status
#
# Never the live database: the copy is malrec_sim, and sim_api.py refuses any
# other. `docker compose run` recreates the db service if its config changed
# since it was started, while api and worker keep their connections to the old
# one - as `make dev-test` does.
set -eu
cd "$(dirname "$0")/.."
DB=malrec_sim
NAME=malrec-sim
PORT=${SIM_PORT:-18000}

has_copy() {
    docker exec malrec-db psql -U malrec -Atc "SELECT 1 FROM pg_database WHERE datname='$DB'" \
        | grep -q 1
}

case "${1:-status}" in
up)
    docker rm -f "$NAME" > /dev/null 2>&1 || true
    if [ "${2:-}" = "--fresh" ] || ! has_copy; then
        latest=$(ls -1t backups/malrec-*.dump | head -1)
        echo "== $DB from $latest"
        docker exec malrec-db dropdb -U malrec --if-exists "$DB"
        docker exec malrec-db createdb -U malrec "$DB"
        docker exec -i malrec-db pg_restore -U malrec -d "$DB" --no-owner < "$latest" \
            > /dev/null 2>&1 || true
        # restored without planner statistics: migrations and the first lists crawl
        docker exec malrec-db vacuumdb -U malrec -d "$DB" --analyze-only -q
    fi
    docker compose --profile lab run -d --rm --name "$NAME" -p "127.0.0.1:$PORT:18000" \
        ${SIM_USER:+-e SIM_USER="$SIM_USER"} lab sh -c \
        'export DATABASE_URL="${DATABASE_URL%/*}/'"$DB"'" SIM_USER="${SIM_USER:-$MALREC_USER}"
         malrec init > /dev/null && exec python -u -m experiments.sim_api' > /dev/null
    for _ in $(seq 1 60); do
        curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && break
        sleep 5
    done
    if curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; then
        echo "== $NAME up on 127.0.0.1:$PORT (the copy: $DB)"
    else
        docker logs --tail 20 "$NAME" 2>&1 || true
        exit 1
    fi
    ;;
down)
    docker rm -f "$NAME" > /dev/null 2>&1 || true
    docker exec malrec-db dropdb -U malrec --if-exists "$DB"
    echo "== $NAME stopped, $DB dropped"
    ;;
status)
    docker ps -a --filter "name=$NAME" --format '{{.Names}}  {{.Status}}  {{.Ports}}'
    has_copy && echo "$DB present" || echo "$DB absent"
    ;;
*)
    echo "usage: sim.sh up [--fresh] | down | status" >&2
    exit 2
    ;;
esac
