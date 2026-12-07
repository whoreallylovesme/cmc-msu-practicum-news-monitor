INSERT INTO comments (entity, id, story_id, parent_id, published_at, story_title,
                      text, parent_text, url, source, content_hash)
VALUES (:entity, :id, :story_id, :parent_id, :published_at, :story_title,
        :text, :parent_text, :url, :source, :content_hash)
ON CONFLICT (entity, id) DO UPDATE SET
    story_id = excluded.story_id,
    parent_id = excluded.parent_id,
    published_at = excluded.published_at,
    story_title = excluded.story_title,
    text = excluded.text,
    parent_text = excluded.parent_text,
    url = excluded.url,
    source = excluded.source,
    content_hash = excluded.content_hash;
