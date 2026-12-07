SELECT content_hash
FROM comments
WHERE entity = :entity AND id = :comment_id;
