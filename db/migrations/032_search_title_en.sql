-- /search matches title, title_en and search_tsv with OR; without an index on
-- title_en no branch could use its index and every request read the whole
-- table (1.0 s, 2026-11-14). With it the three combine (BitmapOr): 11 ms on
-- a copy of the catalogue.
CREATE INDEX IF NOT EXISTS anime_title_en_trgm_idx ON anime USING gin (title_en gin_trgm_ops);
