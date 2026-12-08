# ML Service

Обучает и применяет **одного ученике** для оценки релевантности запросу и тональности комментариев

## Модель

`cardiffnlp/twitter-roberta-base-sentiment-latest` с Hugging - веса около 0,50 ГБ

- Backbone уже имеет три sentiment-выхода: negative, neutral, positive
- Default `training_mode: full`: совместное дообучение энкодера и классификатор

## Дистилляция

Teacher размечает A–F. Student обучается на `A+B = negative`, `C = neutral`,
`D+E = positive`, `F = off-topic`. Решение - `P(F) < 0.5`.

Артефакт содержит обученные веса, входной формат и историю обучения. Он сохраняется
в SQLite: `model_id/version`
