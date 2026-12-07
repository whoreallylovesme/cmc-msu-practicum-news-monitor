INSERT INTO predictions (entity, model_id, comment_id, probabilities, score, relevant)
VALUES (:entity, :model_id, :comment_id, :probabilities, :score, :relevant)
ON CONFLICT (entity, model_id, comment_id) DO UPDATE SET
    probabilities = excluded.probabilities,
    score = excluded.score,
    relevant = excluded.relevant;
