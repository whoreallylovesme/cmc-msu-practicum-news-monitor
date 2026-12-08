# Collector

Получает HN-истории и комментарии. Не фильтрует тексты regex или entity query:
выдаёт широкий список story, а ML в Web Master выбирает `story_id` для загрузки.

## Источники

- `hacker_news`: `/search_by_date?tags=story` без `query`, затем `/items/{id}` только
  для принятых моделью story. Live-лимит считается в story-кандидатах.
- `hn_snapshot`: replay файла `snapshot_path`, если он существует. Лимит считается
  в комментариях. Снимок содержит Teacher silver, не human gold.

## API

| Метод | Назначение |
|---|---|
| `GET /sources` | Доступные источники |
| `POST /stories` | Страница live-кандидатов и `next_cursor` |
| `POST /threads` | Комментарии только переданных `story_ids` |
| `POST /batches` | Комментарии из snapshot с cursor |
| `GET /loads` | Последние записи журнала загрузок |

Поля запроса: `entity`, `aliases`, `source`, `limit`, `cursor`; для `/threads` —
`story_ids`. Продолжайте с теми же source/entity/aliases и версией модели.
HTML очищается, даты приводятся к UTC, сохраняются родитель и URL оригинала.

Основные поля `runtime/collector/config.yaml`: `base_url`, `lookback_days`,
`stories_per_page`, `requests_per_batch`, `timeout_seconds`,
`min_request_interval_seconds`, `max_response_bytes`.

Новый источник реализует `NewsProvider` из `lib.news.models`: `batch` для replay,
при необходимости `stories` и `thread` для live. Регистрация —
`register_provider(...)` в `runtime/collector/main.py`.
