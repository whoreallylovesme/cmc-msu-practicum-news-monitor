UPDATE predictions
SET score = score / 5.0
WHERE score IS NOT NULL;
