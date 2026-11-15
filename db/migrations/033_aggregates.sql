-- Aggregates over the population sample, kept instead of recomputed: cf_rating
-- changes with the monthly refresh only, the relation graph nightly, yet each
-- process (API, worker, every lab job) ran them cold - the quiz's 18 s inside
-- a request once an hour, the sequel deltas' 38 s per process and day
-- (2026-11-14). `malrec aggregates` refreshes both (nightly_sync.sh,
-- monthly_refresh.sh); CONCURRENTLY, so readers never wait on it.

-- quiz.STATS_SQL: per title, how many sampled lists hold it (n) and how far
-- its scores spread around each rater's own mean (sd, over k scores). The
-- catalogue's filters (format, nsfw, airing) stay in the reading query.
CREATE MATERIALIZED VIEW IF NOT EXISTS cf_title_spread AS
    WITH um AS (SELECT user_id, avg(score) m FROM cf_rating WHERE score > 0 GROUP BY user_id),
    lists AS (SELECT mal_id, count(*) n FROM cf_rating GROUP BY mal_id),
    spread AS (SELECT r.mal_id, stddev_pop(r.score - um.m) sd, count(*) k
                 FROM cf_rating r JOIN um USING (user_id) WHERE r.score > 0 GROUP BY r.mal_id)
    SELECT l.mal_id, l.n, s.sd, s.k FROM lists l JOIN spread s USING (mal_id);
CREATE UNIQUE INDEX IF NOT EXISTS cf_title_spread_pkey ON cf_title_spread (mal_id);

-- surfaces.sequel_deltas: per main-format prequel -> sequel pair, the sum of
-- (sequel score - prequel score) over the sampled users who rated both.
CREATE MATERIALIZED VIEW IF NOT EXISTS sequel_delta AS
    WITH pr AS (
        SELECT r.src AS p, r.dst AS s FROM relation r
          JOIN anime a ON a.mal_id = r.src JOIN anime b ON b.mal_id = r.dst
         WHERE r.relation_type = 'sequel'
           AND format_class(a.media_type) = 'main' AND format_class(b.media_type) = 'main')
    SELECT pr.p, pr.s, sum(cs.score - cp.score)::float AS total, count(*) AS n
      FROM pr
      JOIN cf_rating cp ON cp.mal_id = pr.p AND cp.score > 0
      JOIN cf_rating cs ON cs.user_id = cp.user_id AND cs.mal_id = pr.s AND cs.score > 0
     GROUP BY pr.p, pr.s;
CREATE UNIQUE INDEX IF NOT EXISTS sequel_delta_pkey ON sequel_delta (p, s);
