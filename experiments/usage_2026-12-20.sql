-- Usage of the app, read-only (psql on the live database; see the .txt of the same name).
-- Three periods: P1 2026-10-09..11-08 (the November file),
-- P2 11-09..12-04, P3 12-05..today. Accounts anonymous.
BEGIN READ ONLY;
\pset footer off

\echo
\echo == 1. event kinds per period
SELECT CASE WHEN day < '2026-11-09' THEN 'P1 10-09..11-08' WHEN day < '2026-12-05' THEN 'P2 11-09..12-04' ELSE 'P3 12-05..12-20' END AS period,
       kind, sum(n) AS events, count(DISTINCT user_id) AS accounts, count(DISTINCT (user_id, day)) AS account_days
  FROM app_event GROUP BY 1, 2 ORDER BY 1, 2;

\echo
\echo == 2. cards seen per tab (accounts, account-days, titles, median and p90 rank seen)
SELECT CASE WHEN day < '2026-11-09' THEN 'P1' WHEN day < '2026-12-05' THEN 'P2' ELSE 'P3' END AS p,
       surface, count(DISTINCT user_id) AS accounts, count(DISTINCT (user_id, day)) AS account_days,
       count(DISTINCT (user_id, mal_id)) AS titles_seen,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY rank) AS median_rank,
       round(percentile_cont(0.9) WITHIN GROUP (ORDER BY rank)::numeric, 1) AS p90_rank
  FROM app_event WHERE kind = 'card_seen' GROUP BY 1, 2 ORDER BY 1, 4 DESC;

\echo
\echo == 3. tab use per tab (account-days with any event on that surface)
SELECT surface,
       count(DISTINCT (user_id, day)) FILTER (WHERE day < '2026-11-09') AS p1_account_days,
       count(DISTINCT (user_id, day)) FILTER (WHERE day >= '2026-11-09' AND day < '2026-12-05') AS p2_account_days,
       count(DISTINCT (user_id, day)) FILTER (WHERE day >= '2026-12-05') AS p3_account_days,
       count(DISTINCT user_id) FILTER (WHERE day >= '2026-11-09') AS accounts_since_11_09
  FROM app_event WHERE surface <> '' GROUP BY 1 ORDER BY 2 DESC;

\echo
\echo == 4. details opened per tab
SELECT surface,
       count(*) FILTER (WHERE day < '2026-11-09') AS p1_titles,
       count(*) FILTER (WHERE day >= '2026-11-09' AND day < '2026-12-05') AS p2_titles,
       count(*) FILTER (WHERE day >= '2026-12-05') AS p3_titles
  FROM app_event WHERE kind = 'details_open' GROUP BY 1 ORDER BY 2 DESC;

\echo
\echo == 5. feedback actions per period
SELECT CASE WHEN created_at < '2026-11-09' THEN 'P1' WHEN created_at < '2026-12-05' THEN 'P2' ELSE 'P3' END AS p,
       action, count(*) AS n, count(DISTINCT user_id) AS accounts
  FROM feedback GROUP BY 1, 2 ORDER BY 1, 3 DESC;

\echo
\echo == 6. actions on titles seen, by the tab they were last seen in before the action (P1 vs since 11-09)
WITH acts AS (
  SELECT f.user_id, f.mal_id, f.action, f.created_at,
         (SELECT e.surface FROM app_event e
           WHERE e.user_id = f.user_id AND e.mal_id = f.mal_id AND e.kind = 'card_seen'
             AND e.first_at <= f.created_at ORDER BY e.last_at DESC LIMIT 1) AS seen_in
    FROM feedback f WHERE f.action NOT LIKE 'quiz%')
SELECT coalesce(seen_in, '(not seen on a card)') AS seen_in, action,
       count(*) FILTER (WHERE created_at < '2026-11-09') AS p1,
       count(*) FILTER (WHERE created_at >= '2026-11-09') AS since_11_09
  FROM acts GROUP BY 1, 2 ORDER BY 1, 3 DESC;

\echo
\echo == 7. titles seen on Safe Bets / Discover by first reaction after being seen, P1 vs since 11-09
WITH seen AS (
  SELECT user_id, surface, mal_id, min(first_at) AS at, min(rank) AS rank
    FROM app_event WHERE kind = 'card_seen' AND surface IN ('safe_bets', 'discover', 'hidden_gems')
   GROUP BY 1, 2, 3),
first_act AS (
  SELECT s.*, (SELECT f.action FROM feedback f
                WHERE f.user_id = s.user_id AND f.mal_id = s.mal_id AND f.created_at >= s.at
                  AND f.action NOT LIKE 'quiz%' ORDER BY f.created_at LIMIT 1) AS action
    FROM seen s)
SELECT CASE WHEN at < '2026-11-09' THEN 'P1' ELSE 'since 11-09' END AS p, surface,
       coalesce(action, '(none)') AS action, count(*) AS titles, count(DISTINCT user_id) AS accounts,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY a.mal_popularity) AS median_pop_rank,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(year FROM a.start_date)) AS median_year,
       round(avg(a.mal_mean)::numeric, 2) AS mean_mal_score
  FROM first_act JOIN anime a USING (mal_id)
 GROUP BY 1, 2, 3 ORDER BY 1, 2, 4 DESC;

\echo
\echo == 8. accounts by sign-up cohort (events logged since 2026-10-09; no per-account rows, list sizes and dates could identify a MAL profile)
WITH a AS (
  SELECT u.id,
         CASE WHEN u.requested_at < '2026-10-09' THEN '1 before logging' WHEN u.requested_at < '2026-11-01' THEN '2 forum wave' ELSE '3 December' END AS cohort,
         (SELECT max(day) FROM app_event e WHERE e.user_id = u.id) AS last_day,
         (SELECT count(DISTINCT day) FROM app_event e WHERE e.user_id = u.id) AS active_days,
         (SELECT count(*) FROM feedback f WHERE f.user_id = u.id AND f.action NOT LIKE 'quiz%') AS actions
    FROM app_user u WHERE u.status = 'approved')
SELECT cohort, count(*) AS accounts,
       count(*) FILTER (WHERE active_days = 0) AS no_visit_logged,
       count(*) FILTER (WHERE active_days BETWEEN 1 AND 2) AS one_or_two_days,
       count(*) FILTER (WHERE active_days >= 3) AS three_days_or_more,
       count(*) FILTER (WHERE last_day >= current_date - 14) AS active_last_14_days,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY active_days) AS median_active_days,
       sum(actions) AS actions
  FROM a GROUP BY 1 ORDER BY 1;

\echo
\echo == 9. first day in the app per account: what it did, and whether it came back
WITH firsts AS (
  SELECT user_id, min(day) AS d FROM app_event GROUP BY 1)
SELECT 'first day' AS what,
       count(*) AS accounts,
       count(*) FILTER (WHERE (SELECT count(DISTINCT mal_id) FROM app_event e WHERE e.user_id = f.user_id AND e.day = f.d AND kind = 'card_seen') > 0) AS saw_cards,
       round(avg((SELECT count(DISTINCT mal_id) FROM app_event e WHERE e.user_id = f.user_id AND e.day = f.d AND kind = 'card_seen')), 1) AS mean_cards,
       round(avg((SELECT count(DISTINCT surface) FROM app_event e WHERE e.user_id = f.user_id AND e.day = f.d AND surface <> '')), 1) AS mean_tabs,
       count(*) FILTER (WHERE (SELECT count(*) FROM app_event e WHERE e.user_id = f.user_id AND e.day = f.d AND kind = 'details_open') > 0) AS opened_details,
       count(*) FILTER (WHERE (SELECT count(*) FROM feedback x WHERE x.user_id = f.user_id AND x.created_at::date = f.d AND x.action NOT LIKE 'quiz%') > 0) AS acted,
       count(*) FILTER (WHERE EXISTS (SELECT 1 FROM app_event e WHERE e.user_id = f.user_id AND e.day > f.d)) AS came_back,
       count(*) FILTER (WHERE EXISTS (SELECT 1 FROM app_event e WHERE e.user_id = f.user_id AND e.day >= f.d + 7)) AS came_back_after_7d
  FROM firsts f;

\echo
\echo == 10. new titles in the top 10 between consecutive visit days of an account (latest build at or before each visit)
WITH visits AS (
  SELECT DISTINCT user_id, day FROM app_event WHERE kind IN ('app_open', 'tab_view', 'card_seen')),
vb AS (
  SELECT v.user_id, v.day, s.surface,
         (SELECT max(r.shown_at) FROM rec_log r
           WHERE r.user_id = v.user_id AND r.surface = s.surface AND r.shown_at < (v.day + 1)::timestamptz) AS build_at
    FROM visits v CROSS JOIN (VALUES ('safe_bets'), ('discover')) s(surface)),
seq AS (
  SELECT *, lag(build_at) OVER w AS prev_build, lag(day) OVER w AS prev_day
    FROM vb WINDOW w AS (PARTITION BY user_id, surface ORDER BY day)),
pairs AS (
  SELECT s.*,
         (SELECT count(*) FROM rec_log r WHERE r.user_id = s.user_id AND r.surface = s.surface
             AND r.shown_at = s.build_at AND r.rank <= 10
             AND r.mal_id NOT IN (SELECT q.mal_id FROM rec_log q WHERE q.user_id = s.user_id AND q.surface = s.surface
                                     AND q.shown_at = s.prev_build AND q.rank <= 10)) AS new_in_top10,
         (s.build_at IS DISTINCT FROM s.prev_build) AS rebuilt
    FROM seq s WHERE s.prev_day IS NOT NULL AND s.build_at IS NOT NULL AND s.prev_build IS NOT NULL)
SELECT CASE WHEN day < '2026-11-09' THEN 'P1' WHEN day < '2026-12-05' THEN 'P2' ELSE 'P3' END AS p, surface,
       count(*) AS visit_pairs, count(DISTINCT user_id) AS accounts,
       round(avg(day - prev_day), 1) AS mean_gap_days,
       round(avg(rebuilt::int), 2) AS share_rebuilt,
       round(avg(new_in_top10), 2) AS mean_new_in_top10,
       count(*) FILTER (WHERE new_in_top10 = 0) AS pairs_nothing_new
  FROM pairs GROUP BY 1, 2 ORDER BY 1, 2;

\echo
\echo == 11. weekly active accounts and how many of them were new that week
WITH w AS (SELECT DISTINCT user_id, date_trunc('week', day)::date AS wk FROM app_event),
f AS (SELECT user_id, min(wk) AS first_wk FROM w GROUP BY 1)
SELECT wk, count(*) AS active, count(*) FILTER (WHERE wk = first_wk) AS first_week,
       count(*) FILTER (WHERE wk > first_wk) AS returning
  FROM w JOIN f USING (user_id) GROUP BY 1 ORDER BY 1;

\echo
\echo == 12. top 10 per account: last build before 2026-12-05 vs first build from 2026-12-05 (built lists, every account)
WITH b AS (
  SELECT r.user_id, r.surface,
         max(r.shown_at) FILTER (WHERE r.shown_at < '2026-12-05') AS before_at,
         min(r.shown_at) FILTER (WHERE r.shown_at >= '2026-12-05') AS after_at
    FROM rec_log r WHERE r.surface IN ('safe_bets', 'discover') GROUP BY 1, 2),
t AS (
  SELECT b.user_id, b.surface, 'before' AS side, r.mal_id, r.predicted FROM b JOIN rec_log r
      ON r.user_id = b.user_id AND r.surface = b.surface AND r.shown_at = b.before_at AND r.rank <= 10
  UNION ALL
  SELECT b.user_id, b.surface, 'after', r.mal_id, r.predicted FROM b JOIN rec_log r
      ON r.user_id = b.user_id AND r.surface = b.surface AND r.shown_at = b.after_at AND r.rank <= 10),
per AS (
  SELECT user_id, surface, side,
         percentile_cont(0.5) WITHIN GROUP (ORDER BY a.mal_popularity) AS med_pop,
         avg((a.mal_popularity <= 300)::int) AS top300_share,
         percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(year FROM a.start_date)) AS med_year,
         avg((a.start_date >= date '2021-12-05')::int) AS last5y_share,
         avg(t.predicted) AS mean_pred
    FROM t JOIN anime a USING (mal_id) GROUP BY 1, 2, 3)
SELECT surface, side, count(*) AS accounts,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY med_pop) AS median_of_med_pop,
       round(avg(top300_share)::numeric, 2) AS top300_share,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY med_year) AS median_year,
       round(avg(last5y_share)::numeric, 2) AS last5y_share,
       round(avg(mean_pred)::numeric, 2) AS mean_pred
  FROM per WHERE user_id IN (SELECT user_id FROM per GROUP BY 1, surface HAVING count(*) = 2)
 GROUP BY 1, 2 ORDER BY 1, 2 DESC;

\echo
\echo == 13. the same builds: how many of the 10 stayed
WITH b AS (
  SELECT r.user_id, r.surface,
         max(r.shown_at) FILTER (WHERE r.shown_at < '2026-12-05') AS before_at,
         min(r.shown_at) FILTER (WHERE r.shown_at >= '2026-12-05') AS after_at
    FROM rec_log r WHERE r.surface IN ('safe_bets', 'discover') GROUP BY 1, 2)
SELECT b.surface, count(*) AS accounts,
       round(avg((SELECT count(*) FROM rec_log x WHERE x.user_id = b.user_id AND x.surface = b.surface AND x.shown_at = b.after_at AND x.rank <= 10
                    AND x.mal_id IN (SELECT y.mal_id FROM rec_log y WHERE y.user_id = b.user_id AND y.surface = b.surface AND y.shown_at = b.before_at AND y.rank <= 10))), 1) AS mean_kept_of_10
  FROM b WHERE before_at IS NOT NULL AND after_at IS NOT NULL GROUP BY 1;
ROLLBACK;
