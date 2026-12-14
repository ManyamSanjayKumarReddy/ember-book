-- Where each reader is in each chapter. One row per (reader, chapter); the newest row is "continue reading".
CREATE TABLE IF NOT EXISTS reading_progress (
  user_id    text        NOT NULL REFERENCES "user"(id) ON DELETE CASCADE,
  slug       text        NOT NULL,
  anchor     text        NOT NULL DEFAULT '',   -- id of the section heading last at the top of the screen
  ratio      real        NOT NULL DEFAULT 0,    -- 0..1, how far down the chapter
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (user_id, slug)
);
CREATE INDEX IF NOT EXISTS reading_progress_recent ON reading_progress (user_id, updated_at DESC);
-- Set once the reader has scrolled to the end (ratio >= 0.95) and kept from then on: the contents shows a tick.
ALTER TABLE reading_progress ADD COLUMN IF NOT EXISTS finished boolean NOT NULL DEFAULT false;
UPDATE reading_progress SET finished = true WHERE ratio >= 0.95 AND NOT finished;
