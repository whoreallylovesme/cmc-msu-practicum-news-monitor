SELECT c.*
FROM comments c
WHERE c.entity = :entity
  AND (
      :search IS NULL
      OR (:search <> '' AND c.rowid IN (
          SELECT rowid FROM comment_search WHERE comment_search MATCH :search
      ))
  )
  AND (:from_date IS NULL OR c.published_at >= :from_date)
  AND (:to_date IS NULL OR c.published_at < :to_date)
ORDER BY c.published_at DESC, c.id
LIMIT :limit OFFSET :offset;
