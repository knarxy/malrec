#!/bin/sh
# Nightly list sync (the last part of nightly.sh): what has begun or ended this
# season (three requests), then every app user's MAL list; rebuilds those that
# changed, and for the others the tabs that follow the season. Mails the admin
# only when something failed (malrec.notify). The === lines tell the admin
# panel where a run begins and how it ended (malrec.joblog).
set -u
cd /opt/malrec
mkdir -p logs
exec >>logs/users.log 2>&1
echo "=== $(date -Is) nightly list sync ==="
# without it the lists are built from what was read the night before
flock -w 14400 logs/refresh.lock \
    docker compose --profile lab run --rm -T lab malrec sync season \
    || echo "season read failed (non-fatal)"
out=$(flock -w 14400 logs/refresh.lock \
      docker compose --profile lab run --rm -T lab malrec sync users)
rc=$?
echo "$out"
if [ "$rc" -eq 0 ]; then
    printf '%s' "$out" | docker exec -i malrec-api malrec notify nightly \
        || echo "failure mail failed (non-fatal)"
else
    tail -40 logs/users.log | docker exec -i malrec-api malrec notify job-failed --job list_sync \
        >/dev/null 2>&1 || true
fi
# the sample's aggregates (malrec.aggregates) after the night's relations;
# stale ones still serve, so a failure only mails
if ! flock -w 14400 logs/refresh.lock \
        docker compose --profile lab run --rm -T lab malrec aggregates; then
    echo "sample aggregates failed (non-fatal)"
    tail -20 logs/users.log | docker exec -i malrec-api malrec notify job-failed --job aggregates \
        >/dev/null 2>&1 || true
fi
echo "=== $(date -Is) done (exit $rc) ==="
exit "$rc"
