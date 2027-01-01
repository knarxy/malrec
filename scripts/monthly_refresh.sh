#!/bin/sh
# Monthly refit of the population model and its learned list orders
# (scheduled by /etc/cron.d/malrec every night; the first night of a month on
# which it gets through does the work, every other one ends at once).
#
#   1. AniList's data of the whole catalogue (~430 requests, ~15 minutes),
#      before the fit, which learns from it
#   2. a new model and its orders are made and examined next to the live ones,
#      and put live in one step if they pass (malrec population refit)
#   3. then every app user is retrained and rebuilt
#   4. what in-app feedback says about the ranking weights, and the
#      evaluation report (malrec report)
#   5. the result goes to the admin by mail
#
# A run that breaks off leaves what is live as it was, tells the admin, and is
# made up the next night: AniList only for what was not reached, and from step
# 3 on if the new model is live already.
# To run it again in the same month: rm logs/monthly.state
#
# DRY_RUN=1 checks step 2 without changing anything: the candidate is removed
# after the decision. It logs to refresh-dryrun.log, so the admin panel still
# shows the last real run.
#
# Only touches the malrec compose project. Output: /opt/malrec/logs/refresh.log
set -eu
cd "${MALREC_DIR:-/opt/malrec}"           # another one: tests/test_monthly_script.py
mkdir -p logs
DRY_RUN=${DRY_RUN:-}
LOGF=logs/refresh.log
[ -n "$DRY_RUN" ] && LOGF=logs/refresh-dryrun.log
STATE=logs/monthly.state        # "2027-02 refit": decided; "2027-02 done": all of it ran
FIT=logs/monthly.json           # the refit's result
month=$(date +%Y-%m)
finished() { [ -z "$DRY_RUN" ] && [ "$(cat "$STATE" 2>/dev/null)" = "$month done" ]; }
finished && exit 0

exec >>"$LOGF" 2>&1
# the nightly jobs share this lock; wait for them rather than skip the night
exec 9>logs/refresh.lock
locked=1
flock -w 7200 9 || locked=
finished && exit 0              # by hand, while this one waited
# a restart or a kill leaves a start without an end
broke=$(grep '^=== ' "$LOGF" | tail -1 | grep 'monthly refresh.* ===$' || true)

# the === lines tell the admin panel where a run begins and how it ended
# (malrec.joblog); one that stops on an error tells the admin by mail
# (malrec.notify)
echo "=== $(date -Is) monthly refresh${DRY_RUN:+ (dry run)} ==="
on_exit() {
    rc=$?
    echo "=== $(date -Is) done (exit $rc) ==="
    if [ "$rc" -ne 0 ]; then
        tail -40 "$LOGF" | docker exec -i malrec-api malrec notify job-failed --job monthly \
            >/dev/null 2>&1 || true
    fi
}
trap on_exit EXIT
[ -n "$locked" ] || { echo "$(date -Is) lock held for 2 hours; the next night tries again"; exit 1; }
if [ -n "$broke" ]; then
    echo "the run before this one broke off ($broke)"
    grep -v '^===' "$LOGF" | tail -20 | docker exec -i malrec-api malrec notify job-failed \
        --job monthly_again >/dev/null 2>&1 || true
fi

lab() { docker compose --profile lab run --rm -T lab "$@"; }

[ -n "$DRY_RUN" ] && FIT=logs/monthly-dryrun.json
if [ -z "$DRY_RUN" ] && [ "$(cat "$STATE" 2>/dev/null)" = "$month refit" ]; then
    echo "this month's refit stands; what follows it is made up"
else
    # AniList being down only costs this month's refresh
    if [ -n "$DRY_RUN" ]; then
        echo "dry run: AniList not read"
    elif al=$(lab malrec sync anilist-refresh --scope all); then
        echo "anilist refreshed: $(printf '%s' "$al" | tr -d ' \n')"
    else
        echo "anilist refresh FAILED (non-fatal)"
    fi
    lab malrec population refit ${DRY_RUN:+--dry-run} > "$FIT.part"
    mv "$FIT.part" "$FIT"
    [ -n "$DRY_RUN" ] || echo "$month refit" > "$STATE"
fi
cat "$FIT"

if [ -n "$DRY_RUN" ]; then
    echo "dry run: users not rebuilt ($(docker exec malrec-db psql -U malrec -d malrec -Atc \
         "SELECT count(*) FROM app_user WHERE status = 'approved'") accounts would be)"
elif grep -q '"activated"' "$FIT"; then
    # the API picks up the newly active model on its next request; approved
    # accounts only, as the nightly sync. REBUILD_JOBS accounts at a time
    # (3: about 3 GB of the API container's 4), each in a process of its own -
    # independent, so the same models as one after the other
    docker exec malrec-db psql -U malrec -d malrec -Atc \
        "SELECT mal_username FROM app_user WHERE status = 'approved' ORDER BY id" \
        | BLAS1="-e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1" \
          xargs -r -n 1 -P "${REBUILD_JOBS:-3}" sh -c '
            # per user, so one broken account (e.g. no scores yet) cannot stop the rest
            # one BLAS thread each: REBUILD_JOBS of them share the 2 CPUs of the API
            if docker exec $BLAS1 malrec-api malrec train --user "$0" >/dev/null \
               && docker exec $BLAS1 malrec-api malrec build-all --user "$0" --limit 60 >/dev/null; then
                echo "rebuilt $0"
            else
                echo "rebuild of $0 FAILED (continuing)"
            fi'
else
    echo "the candidate was refused; users unchanged"
fi
# what in-app feedback says about the ranking weights (suggestions only)
lab malrec learn-weights || echo "learn-weights failed (non-fatal)"
# evaluation report: gate vs baselines, range coverage, prospective test
lab malrec report || echo "report failed (non-fatal)"
# the result, by mail to the admin
docker exec -i malrec-api malrec notify monthly --log "/app/$LOGF" ${DRY_RUN:+--dry-run} < "$FIT" \
    || echo "result mail failed (non-fatal)"
[ -n "$DRY_RUN" ] || echo "$month done" > "$STATE"
