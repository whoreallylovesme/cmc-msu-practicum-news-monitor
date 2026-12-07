SELECT COUNT(*)
FROM labels l
WHERE l.entity = :entity AND l.teacher = :teacher;
