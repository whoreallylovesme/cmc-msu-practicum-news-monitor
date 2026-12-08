# ML Service

Обучает и применяет **одного joint Student** для story relevance и comment
relevance+sentiment. Каскада и независимых моделей для двух задач нет.

## Модель

`cardiffnlp/twitter-roberta-base-sentiment-latest` с Hugging Face; commit и
SHA-256 закреплены в `runtime/ml/config.yaml`. Веса около 0,50 ГБ.

- Backbone уже имеет три sentiment-выхода: negative, neutral, positive.
- Четвёртый relevance-logit добавляется с нулевой инициализацией.
- Default `training_mode: full`: совместное дообучение encoder и classifier.
- Story получает title + HN self-text и возвращает только relevance.
- Комментарий получает text + parent + story title и возвращает relevance и score 0–1.

## Дистилляция

Teacher размечает A–F. Student обучается на `A+B = negative`, `C = neutral`,
`D+E = positive`, `F = off-topic`. Решение — `P(F) < 0.5`, без regex.
Все holdout-метрики — согласие с Teacher silver, не человеческая accuracy.

Artifact содержит обученные веса, входной формат и историю обучения. Он сохраняется
в SQLite Registry; `model_id/version` фиксирует одну версию для story и comment.
Incremental без новых данных возвращает `skipped`.

## Ключевые поля конфига

`student_encoder.model_weights`: pinned path/SHA-256; `training_mode`, `epochs`,
`batch_size`, `gradient_accumulation`, `max_length`, `learning_rate`, `threads`,
`device`, `dtype`. `pipeline.teacher` выбирает `dataset` или `service`.

Основные API: `POST /models`, `POST /models/{id}/train`,
`POST /models/{id}/predict`, `POST /models/{id}/predict/stories`,
`GET /models/{id}/summary`, `GET /jobs/{job_id}`.
