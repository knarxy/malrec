#!/bin/sh
# Monthly population refresh (scheduled by /etc/cron.d/malrec).
#
#   1. rotate the CF sample: ~800 new public lists from recent discussion
#      replies, as many lists older than a year retired (~850 MAL requests at
#      the configured 1 req/s)
#   1b. refresh AniList for the whole catalogue (malrec sync anilist-refresh,
#      ~600 requests at 30/min, ~20 minutes)
#   2. refit the population model, activated only if the reference profile's (MALREC_USER) temporal
#      holdout does not get worse (malrec population fit --gate-user)
#   3. the learned list orders for the active model, if it has none
#      (malrec ranker train --if-missing, the tabs in one pass, ~1 h after a new model)
#   4. if it was activated, retrain and rebuild every app user
#   5. log what in-app feedback says about the ranking weights, the
#      evaluation report (malrec report) and the baseline comparison
#
# DRY_RUN=1 checks every step without changing what users see: no sample rotation,
# the gate decides but activates nothing (the candidate is kept inactive), users are not rebuilt, the
# baseline comparison runs on 10 users. Output goes to refresh-dryrun.log so
# the admin panel's job status still shows the last real run.
#
# Only touches the malrec compose project. Output: /opt/malrec/logs/refresh.log
set -eu
cd /opt/malrec
mkdir -p logs
DRY_RUN=${DRY_RUN:-}
LOGF=logs/refresh.log
[ -n "$DRY_RUN" ] && LOGF=logs/refresh-dryrun.log
exec >>"$LOGF" 2>&1
# a run that stops on an error tells the admin by mail (malrec.notify)
on_exit() {
    rc=$?
    if [ "$rc" -ne 0 ]; then
        tail -40 "$LOGF" | docker exec -i malrec-api malrec notify job-failed --job monthly \
            >/dev/null 2>&1 || true
    fi
}
trap on_exit EXIT
# the nightly jobs share this lock; wait for them rather than skip the month
exec 9>logs/refresh.lock
flock -w 7200 9 || { echo "$(date -Is) lock held for 2 hours; skipped"; exit 1; }

echo "=== $(date -Is) monthly refresh${DRY_RUN:+ (dry run)} ==="
lab() { docker compose --profile lab run --rm -T lab "$@"; }

if [ -n "$DRY_RUN" ]; then
    lab malrec sync cf-refresh --help >/dev/null && echo "cf-refresh: command ok (not run)"
    lab malrec sync anilist-refresh --help >/dev/null && echo "anilist-refresh: command ok (not run)"
    fit=$(lab sh -c 'malrec population fit --dry-run --gate-user "${MALREC_USER:?set MALREC_USER in .env}"')
else
    lab malrec sync cf-refresh
    lab malrec aggregates          # the sample changed: the quiz and sequel deltas follow
    # before the fit, so the new model is trained on current AniList data;
    # AniList being down only costs this month's refresh
    if al=$(lab malrec sync anilist-refresh --scope all); then
        echo "anilist refreshed: $(printf '%s' "$al" | tr -d ' \n')"
    else
        echo "anilist refresh FAILED (non-fatal)"
    fi
    fit=$(lab sh -c 'malrec population fit --refit-all --gate-user "${MALREC_USER:?set MALREC_USER in .env}"')
fi
echo "$fit"
# the learned orders belong to one population model: a new active model
# needs its own before users are rebuilt (Safe Bets' always, cheap to keep
# ready; Discover's and Hidden Gems' when switched on)
if [ -z "$DRY_RUN" ]; then
    lab malrec ranker train --if-missing || echo "ranker training failed (non-fatal)"
fi
if [ -n "$DRY_RUN" ]; then
    echo "dry run: users not rebuilt ($(docker exec malrec-db psql -U malrec -d malrec -Atc \
         "SELECT count(*) FROM app_user WHERE status = 'approved'") accounts would be)"
elif echo "$fit" | grep -q '"activated"'; then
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
    echo "new model not activated; users unchanged"
fi
# what in-app feedback says about the ranking weights (suggestions only)
lab malrec learn-weights || echo "learn-weights failed (non-fatal)"
# evaluation report: gate vs baselines, range coverage, prospective test
lab malrec report || echo "report failed (non-fatal)"
# population-level comparison with baselines on the deployed configuration
lab python -u experiments/exp_audit.py --max-eval "$([ -n "$DRY_RUN" ] && echo 10 || echo 100)" \
    2>&1 | grep -v "^[0-9][0-9]:" || echo "exp_audit failed (non-fatal)"
# the result, by mail to the admin
printf '%s' "$fit" | docker exec -i malrec-api malrec notify monthly \
    --log "/app/$LOGF" ${DRY_RUN:+--dry-run} || echo "result mail failed (non-fatal)"
echo "=== $(date -Is) done ==="
