-- The learned order's share of rec_candidate.bonus and Safe Bets' shift toward
-- the prediction (rank.liked_shift), kept apart so "Why this?" can name them:
-- the panel listed the learned order's push as "fits your older ratings too",
-- the long-memory mix it was lumped with (2026-12-05).
ALTER TABLE rec_candidate ADD COLUMN IF NOT EXISTS learned real NOT NULL DEFAULT 0;
ALTER TABLE rec_candidate ADD COLUMN IF NOT EXISTS liked real NOT NULL DEFAULT 0;
