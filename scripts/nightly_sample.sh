#!/bin/sh
# Nightly turn at the population sample (scheduled by /etc/cron.d/malrec):
# reads what was posted on MAL's forum since the night before, takes in up to
# 25 new people and reads lists again that are older than 60 days
# (malrec sync sample: ~1,000 requests, 20 minutes). Before the list sync,
# whose last step refreshes the sample's aggregates; the recommendations
# follow with the monthly fit. Mails the admin only when it failed.
#
# To grow the sample by hand, e.g. by 2,000 people in about an hour:
#   flock logs/refresh.lock docker compose --profile lab run --rm -T lab \
#       malrec sync sample --requests 4000 --new 2000 --rps 0.8
set -u
cd /opt/malrec
mkdir -p logs
exec >>logs/sample.log 2>&1
echo "=== $(date -Is) nightly sample ==="
# 0.8 a second: at 1.0 MAL turned requests away (2026-12-22, 20 in five minutes)
flock -w 1800 logs/refresh.lock \
    docker compose --profile lab run --rm -T lab malrec sync sample --rps 0.8
rc=$?
if [ "$rc" -ne 0 ]; then
    tail -40 logs/sample.log | docker exec -i malrec-api malrec notify job-failed --job sample \
        >/dev/null 2>&1 || true
fi
echo "=== $(date -Is) done (exit $rc) ==="
exit "$rc"
