#!/bin/sh
# The night's MyAnimeList jobs (scheduled by /etc/cron.d/malrec), each as soon
# as the one before it is through:
#
#   nightly_sample.sh    the population sample, about half an hour
#   weekly_upcoming.sh   on Mondays: MAL's data on every anime, 2 minutes
#   nightly_sync.sh      this season's titles, every account's list and what
#                        follows from both, 3 minutes
#
# In this order because each one uses what the one before it read. Each keeps
# its own log and mails the admin itself; one that fails does not hold up the
# next.
set -u
cd "$(dirname "$0")"
./nightly_sample.sh
[ "$(date +%u)" -ne 1 ] || ./weekly_upcoming.sh
./nightly_sync.sh
