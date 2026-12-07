SELECT
    CASE
        WHEN :bucket = 'day' THEN date(c.published_at)
        ELSE date(c.published_at, '-6 days', 'weekday 1')
    END AS date,
    c.source,
    p.comment_id,
    p.relevant,
    p.score
FROM comments c
LEFT JOIN predictions p
    ON p.entity = c.entity AND p.comment_id = c.id AND p.model_id = :model_id
WHERE c.entity = :entity;
