# Teacher

Опциональный сервис для новой silver-разметки. Не нужен для inference Student.

Поставляемая модель: `Qwen/Qwen3-4B-Instruct-2507`, GGUF Q8_0, около 4,28 ГБ.
Запускается через llama.cpp. Веса скачиваются при первой разметке.

## Разметка

- `POST /label`: комментарий + родитель + заголовок → короткое `EVIDENCE` и
  constrained A–F.
- `POST /stories/label`: заголовок + HN self-text -> constrained `C` (relevant)
  или `F` (off-topic), без evidence.
- `GET /health`, `GET /metadata`: состояние и закреплённая ревизия.

A+B/C/D+E/F преобразуются учеником в negative/neutral/positive/off-topic.

## Конфигурация

Промпты: `runtime/prompts/target_sentiment_evidence.txt`,
`runtime/prompts/story_relevance.txt`.

Docker: `docker compose --profile training up --build --wait`.
Нативно: `python runtime/teacher/main.py --config runtime/teacher/config.yaml`.
Swagger: `http://127.0.0.1:8082/docs`.

Локальный GGUF: скопируйте в `models/teacher.gguf` и укажите
`model_weights.path: /local-model/teacher.gguf`, `is_local: true`.
Каталог `models/` смонтирован read-only; `TEACHER_CONFIG_FILE` выбирает другой YAML.
Для внешнего llama-server задайте `llama.url`; его alias должен быть SHA-256 весов
