-- eligible_candidates (019) with the prerequisite test made for all its
-- titles at once: the prequel chains of every title that passes the other
-- filters walked in one recursive query, the blocked ones (a main-format
-- prerequisite not completed, as prereqs_satisfied() of 012 asks) left out by
-- an anti-join. It called prereqs_satisfied() - a recursive prerequisites()
-- of 027 - per title instead: 12,000 calls, 0.76 of the query's 0.77 s on a
-- 262-entry list at the This Season bar (100 scorers), run once per list
-- build. The chain is prerequisites()'s, per title: its prequels, theirs, 12
-- deep, never the title itself; the same rows for every app account at every
-- bar a tab asks for (2026-11-16). prerequisites() and prereqs_satisfied()
-- stay for Up Next and the tests.
CREATE OR REPLACE FUNCTION eligible_candidates(
    p_user            integer,
    p_min_scorers     integer DEFAULT 2000,
    p_allow_nsfw      boolean DEFAULT false
)
RETURNS TABLE (
    mal_id           integer,
    franchise_id     integer,
    title            text,
    mal_mean         real,
    mal_popularity   integer,
    known_franchise  boolean,
    format_class     text
) AS $$
    WITH RECURSIVE user_franchises AS (
        SELECT DISTINCT f.franchise_id
          FROM list_entry le JOIN franchise f ON f.mal_id = le.mal_id
         WHERE le.user_id = p_user
    ),
    base AS (
        SELECT a.mal_id, a.title, a.mal_mean, a.mal_popularity, a.media_type
          FROM anime a
         WHERE NOT EXISTS (SELECT 1 FROM list_entry le
                            WHERE le.user_id = p_user AND le.mal_id = a.mal_id)
           AND NOT EXISTS (SELECT 1 FROM feedback fb
                            WHERE fb.user_id = p_user AND fb.mal_id = a.mal_id
                              AND fb.action IN ('not_interested', 'hidden', 'seen_it'))
           AND (p_allow_nsfw OR a.nsfw IS NULL OR a.nsfw = 'white')
           AND format_class(a.media_type) <> 'noise'
           AND coalesce(a.mal_num_scoring_users, 0) >= p_min_scorers
           AND (coalesce(a.status, '') <> 'not_yet_aired' OR a.start_date <= current_date)
    ),
    chain AS (
        SELECT b.mal_id AS target, r.dst AS mal_id, 1 AS depth
          FROM base b JOIN relation r ON r.src = b.mal_id
         WHERE r.relation_type = 'prequel' AND r.dst <> b.mal_id
        UNION
        SELECT c.target, r.dst, c.depth + 1
          FROM chain c
          JOIN relation r ON r.src = c.mal_id AND r.relation_type = 'prequel'
         WHERE c.depth < 12 AND r.dst <> c.target
    ),
    blocked AS (
        SELECT DISTINCT c.target
          FROM chain c
          JOIN anime a ON a.mal_id = c.mal_id
          LEFT JOIN list_entry le ON le.user_id = p_user AND le.mal_id = c.mal_id
         WHERE le.status IS DISTINCT FROM 'completed'
           AND format_class(a.media_type) = 'main'
    )
    SELECT b.mal_id,
           coalesce(f.franchise_id, b.mal_id),
           b.title,
           b.mal_mean,
           b.mal_popularity,
           uf.franchise_id IS NOT NULL,
           format_class(b.media_type)
      FROM base b
      LEFT JOIN franchise f ON f.mal_id = b.mal_id
      LEFT JOIN user_franchises uf ON uf.franchise_id = f.franchise_id
     WHERE NOT EXISTS (SELECT 1 FROM blocked x WHERE x.target = b.mal_id);
$$ LANGUAGE sql STABLE;
