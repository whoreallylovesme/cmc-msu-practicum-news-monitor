# Storage

SQLite + FTS5. Хранит исходные комментарии, Teacher-метки и предсказания Student.
SQL находится в `runtime/storage/sql/`.

## Таблицы

| Таблица | Что хранит |
|---|---|
| `comments` | entity, ID story/comment/родителя, дату, тексты, URL, source, content_hash |
| `comment_search` | FTS5-индекс заголовка, комментария и родителя |
| `predictions` | `model_id:version`, шесть вероятностей, score 0–1, relevant |
| `labels` | Teacher revision, шесть вероятностей, hash полного входа |

`comments` имеет PK `(entity, id)`. `predictions` — PK
`(entity, model_id, comment_id)`, `labels` — PK `(entity, teacher, comment_id)`.
Изменение `content_hash` удаляет устаревшие labels/predictions. Удаление comment
каскадно удаляет связанные строки. Upsert предотвращает дубли при повторном импорте.

## Примеры строк

`comments`:

```text
Kubernetes | 42724173 | 42723406 | 2025-01-16T12:01:26Z
Mathematicians discover new way for spheres to 'kiss' | hacker_news
```

`predictions`:

```text
Kubernetes | 741b159739e2428f84d8f3cdf42aca29:1 | 44442859
score=0.55336 | relevant=1
```

`labels`:

```text
Kubernetes | dataset-e6304e68… | 44014477 | input_hash=5ae90236a3328656…
```

Вероятности хранятся JSON-списком из шести чисел A–F. Score есть только у
релевантного комментария; для off-topic он `NULL`.

Основные API: `POST /comments/batch`, `PUT /comments/{id}`, `DELETE /comments/{id}`,
`GET /comments`, `POST /predictions/batch`, `GET /predictions`,
`POST /labels/batch`, `GET /labels`, `GET /analytics`, `GET /health`.
