-- What each statement costs (calls, time, buffers, temp files), normalised
-- without its values. The view needs shared_preload_libraries (compose); the
-- extension itself installs without it, so the test database is fine.
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
