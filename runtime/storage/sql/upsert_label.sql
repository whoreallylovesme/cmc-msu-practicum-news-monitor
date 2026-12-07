INSERT INTO labels (entity, teacher, comment_id, probabilities, input_hash)
VALUES (:entity, :teacher, :comment_id, :probabilities, :input_hash)
ON CONFLICT (entity, teacher, comment_id) DO UPDATE SET
    probabilities = excluded.probabilities,
    input_hash = excluded.input_hash;
