#!/bin/sh
# A dump restored with planner statistics in place before the materialized
# views are filled (deploy.sh, test_on_copy.sh, sim.sh, and by hand after a
# loss - see backup.sh):
#
#   restore.sh DUMP DB [pg_restore options...]
#
# A plain pg_restore refreshes the views at its end, before anything has
# analyzed the tables it just loaded: sequel_delta (migration 035) planned on
# no statistics ran for more than 20 minutes on 2026-11-16 instead of ~16 s.
# So: everything but the views' data, ANALYZE, then the views' data.
#
# pg_restore reports harmless errors (object owners, the extension's comment)
# with a non-zero exit; this script exits with the first such status after
# doing all three steps, so callers judge the restore by its result as before.
set -u
DUMP=$1
DB=$2
shift 2
TMP=/tmp/malrec-restore-$$
trap 'docker exec malrec-db rm -f "$TMP.rest" "$TMP.views"' EXIT

list=$(docker exec -i malrec-db pg_restore --list < "$DUMP") || exit 1
printf '%s\n' "$list" | grep -v ' MATERIALIZED VIEW DATA ' \
    | docker exec -i malrec-db sh -c "cat > $TMP.rest"
printf '%s\n' "$list" | grep ' MATERIALIZED VIEW DATA ' \
    | docker exec -i malrec-db sh -c "cat > $TMP.views"

rc=0
docker exec -i malrec-db pg_restore -U malrec -d "$DB" -L "$TMP.rest" "$@" < "$DUMP" || rc=$?
docker exec malrec-db vacuumdb -U malrec -d "$DB" --analyze-only -q || exit 1
docker exec -i malrec-db pg_restore -U malrec -d "$DB" -L "$TMP.views" "$@" < "$DUMP" \
    || { s=$?; [ "$rc" -ne 0 ] || rc=$s; }
exit "$rc"
