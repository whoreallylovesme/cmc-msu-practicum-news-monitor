CREATE TABLE IF NOT EXISTS comments (
    entity TEXT NOT NULL,
    id TEXT NOT NULL,
    story_id TEXT NOT NULL,
    parent_id TEXT,
    published_at TEXT NOT NULL,
    story_title TEXT NOT NULL,
    text TEXT NOT NULL,
    parent_text TEXT,
    url TEXT NOT NULL,
    source TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY (entity, id)
);
CREATE INDEX IF NOT EXISTS comments_entity_date
    ON comments (entity, published_at DESC, id);
CREATE VIRTUAL TABLE IF NOT EXISTS comment_search USING fts5(
    story_title, text, parent_text, content='comments', content_rowid='rowid'
);

CREATE TABLE IF NOT EXISTS predictions (
    entity TEXT NOT NULL,
    model_id TEXT NOT NULL,
    comment_id TEXT NOT NULL,
    probabilities TEXT NOT NULL,
    score REAL CHECK (score BETWEEN 0 AND 1),
    relevant INTEGER NOT NULL CHECK (relevant IN (0, 1)),
    PRIMARY KEY (entity, model_id, comment_id),
    CHECK ((relevant = 1 AND score IS NOT NULL) OR (relevant = 0 AND score IS NULL)),
    FOREIGN KEY (entity, comment_id) REFERENCES comments (entity, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS predictions_comment ON predictions (entity, comment_id);

CREATE TABLE IF NOT EXISTS labels (
    entity TEXT NOT NULL,
    teacher TEXT NOT NULL,
    comment_id TEXT NOT NULL,
    probabilities TEXT NOT NULL,
    input_hash TEXT,
    PRIMARY KEY (entity, teacher, comment_id),
    FOREIGN KEY (entity, comment_id) REFERENCES comments (entity, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS labels_comment ON labels (entity, comment_id);

CREATE TRIGGER IF NOT EXISTS comments_search_insert AFTER INSERT ON comments BEGIN
    INSERT INTO comment_search(rowid, story_title, text, parent_text)
    VALUES (NEW.rowid, NEW.story_title, NEW.text, NEW.parent_text);
END;
CREATE TRIGGER IF NOT EXISTS comments_search_delete AFTER DELETE ON comments BEGIN
    INSERT INTO comment_search(comment_search, rowid, story_title, text, parent_text)
    VALUES ('delete', OLD.rowid, OLD.story_title, OLD.text, OLD.parent_text);
END;
CREATE TRIGGER IF NOT EXISTS comments_search_update
AFTER UPDATE OF story_title, text, parent_text ON comments
WHEN OLD.story_title IS NOT NEW.story_title OR OLD.text IS NOT NEW.text
     OR OLD.parent_text IS NOT NEW.parent_text BEGIN
    INSERT INTO comment_search(comment_search, rowid, story_title, text, parent_text)
    VALUES ('delete', OLD.rowid, OLD.story_title, OLD.text, OLD.parent_text);
    INSERT INTO comment_search(rowid, story_title, text, parent_text)
    VALUES (NEW.rowid, NEW.story_title, NEW.text, NEW.parent_text);
END;
CREATE TRIGGER IF NOT EXISTS comments_invalidate_scores
AFTER UPDATE OF content_hash ON comments
WHEN OLD.content_hash <> NEW.content_hash BEGIN
    DELETE FROM labels WHERE entity = OLD.entity AND comment_id = OLD.id;
    DELETE FROM predictions WHERE entity = OLD.entity AND comment_id = OLD.id;
END;
