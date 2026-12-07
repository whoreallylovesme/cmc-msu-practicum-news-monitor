SELECT l.*, c.content_hash
FROM labels l
JOIN comments c ON c.entity = l.entity AND c.id = l.comment_id
WHERE l.entity = :entity AND l.teacher = :teacher
ORDER BY l.comment_id
LIMIT :limit OFFSET :offset;
