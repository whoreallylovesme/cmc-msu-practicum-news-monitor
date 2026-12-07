SELECT c.*, p.model_id, p.comment_id, p.probabilities, p.score, p.relevant
FROM predictions p
JOIN comments c ON c.entity = p.entity AND c.id = p.comment_id
WHERE p.entity = :entity AND p.model_id = :model_id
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
