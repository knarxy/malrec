-- sequel_delta (033) with both rating sides narrowed to the pairs' titles
-- before they are joined: the same rows (3025 of 3025 equal on the live
-- data, 2026-11-15), its refresh 25 -> 16 s with a warm cache. The old form
-- visited every prequel rating through cf_rating_item_idx (5.9 million heap
-- visits) and hashed all 9.25 million scores in 16 batches; more work_mem
-- (256 MB) took the spill away but not the time. Rebuilt inside the
-- migration's transaction: a reader waits for it (16 s), none sees it gone.
DROP MATERIALIZED VIEW IF EXISTS sequel_delta;
CREATE MATERIALIZED VIEW sequel_delta AS
    WITH pr AS (
        SELECT r.src AS p, r.dst AS s FROM relation r
          JOIN anime a ON a.mal_id = r.src JOIN anime b ON b.mal_id = r.dst
         WHERE r.relation_type = 'sequel'
           AND format_class(a.media_type) = 'main' AND format_class(b.media_type) = 'main'),
    cp AS (SELECT user_id, mal_id, score FROM cf_rating
            WHERE score > 0 AND mal_id IN (SELECT p FROM pr)),
    cs AS (SELECT user_id, mal_id, score FROM cf_rating
            WHERE score > 0 AND mal_id IN (SELECT s FROM pr))
    SELECT pr.p, pr.s, sum(cs.score - cp.score)::float AS total, count(*) AS n
      FROM pr
      JOIN cp ON cp.mal_id = pr.p
      JOIN cs ON cs.user_id = cp.user_id AND cs.mal_id = pr.s
     GROUP BY pr.p, pr.s;
CREATE UNIQUE INDEX sequel_delta_pkey ON sequel_delta (p, s);
