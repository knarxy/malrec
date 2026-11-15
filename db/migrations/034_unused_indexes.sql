-- Indexes no query ever used (0 scans since the database began, 2026-11-14),
-- each written on every change of anime or anime_staff: no query filters on
-- mal_genres or mal_studios, and staff_id is only ordered within a title,
-- which anime_staff_pkey (mal_id, staff_id, role) serves.
DROP INDEX IF EXISTS anime_genres_idx;
DROP INDEX IF EXISTS anime_studios_idx;
DROP INDEX IF EXISTS anime_staff_staff_idx;
