# Мониторинг обсуждений Kubernetes на Hacker News

Система собирает обсуждения, определяет релевантность и тональность относительно
сущности, показывает динамику, исходные комментарии и HTML-отчёт.
Отбор live story выполняет ML-модель, а не regex или поиск ключевых слов.

## Архитектура

| Сервис | Ответственность |
|---|---|
| Collector | Live story-кандидаты, загрузка выбранных тредов, курсоры и журнал |
| Storage | SQLite, CRUD, FTS5, метки, предсказания и аналитика |
| ML | Обучение Student, версии артефактов, валидация и inference |
| Web Master | Авторизация, gateway и пользовательские сценарии |
| Visualization | Plotly Dash, интерактивный GUI и общий Swagger |
| Teacher, опционально | Генерация новых silver-меток через GGUF/llama.cpp |

Первые пять сервисов обязательны. Teacher подключается отдельным профилем
`training`; для применения обученного Student он не нужен.
Каждый сервис имеет собственные конфиг, Dockerfile и API.

## Запуск на Mac

Нужен Docker с Compose. Команды из корня проекта:

```sh
cp -n .env.example .env
mkdir -p .local-data/data
docker compose up --build --wait
```

| Интерфейс | Адрес |
|---|---|
| Дашборд | http://127.0.0.1:8080/ |
| Общий Swagger | http://127.0.0.1:8080/gateway-docs |
| Web Master | http://127.0.0.1:8081/docs |

Локальные учётные записи: `admin / admin-demo`, `viewer / viewer-demo`.
Пароли и порты меняются в `.env`.

Запуск поднимает приложение, **но не импортирует данные и не обучает модель**.
Данные и обученные модели сохраняются в Docker volumes. На чистой установке
дашборд пуст, пока администратор не подготовит Student и не запустит сбор.
Перезапуск существующих томов не требует повторного обучения.

```sh
docker compose down
```

Эта команда сохраняет данные и модели; не добавляйте `-v`, если они нужны.

### Подготовка Student и живой показ

Для первого обучения нужны комментарии с метками и story-выборка. Большие снимки
не входят в Git: положите собственные данные по путям `snapshot_path` и
`story_snapshot_path` из `config.yaml`. Каталог `.local-data/data` подключён
к Collector и ML только для чтения. Сохранённый снимок регистрирует источник
`hn_snapshot`; без файла доступен только live-источник `hacker_news`.

Через Swagger, под администратором:

1. Импортируйте подготовленные комментарии: `POST /api/import` с
   `{"source":"hn_snapshot","limit":100}`; продолжайте с `next_cursor`.
2. Создайте Student: `POST /services/ml/models` с `{"entity":"Kubernetes"}`.
3. Обучите его: `POST /services/ml/models/{id}/train` с
   `{"teacher":"dataset","mode":"from_scratch","limit":1200}`.
   Дождитесь `status: succeeded` у `GET /services/ml/jobs/{job_id}`.
4. Начните **живой сбор**: `POST /api/import` с
   `{"source":"hacker_news","model_id":"<id>","limit":20}`.
   Модель отберёт story, Collector скачает комментарии выбранных тредов.
5. Оцените комментарии: `POST /api/score` с
   `{"model_id":"<id>","entity":"Kubernetes","limit":5000}`.
   Выберите модель в дашборде: доступны графики, поиск и HTML-отчёт.

Для следующих live-запросов можно записать ID готовой модели в
`pipeline.model_id` и пересоздать сервисы через `docker compose up -d --force-recreate`.
Без обученной модели live-импорт возвращает `409`: классификация story обязательна.
При наличии готового Student начинайте сразу с шага 4.

Новые метки можно получать от отдельного Teacher (`teacher: service`), но
GGUF-модель требует дополнительных ресурсов. Для показа с готовыми данными и
Student поднимать Teacher не нужно.

## Конфигурация и модели

`config.yaml` задаёт сущность, псевдонимы, live-источник, ID модели и локальные пути:

```yaml
monitoring:
  query: Kubernetes
  aliases: [K8s]
  source: hacker_news
pipeline:
  model_id: null
  teacher: dataset
  training_limit: 1200
snapshot_path: .local-data/data/kubernetes.json
story_snapshot_path: .local-data/data/kubernetes-stories.json
```

По умолчанию используется **один joint CardiffNLP RoBERTa encoder** из
`runtime/ml/config.yaml`: relevance и sentiment обучаются совместно.
При первом обучении или загрузке артефакта скачиваются закреплённые базовые веса
около **0,50 ГБ**, затем используется проверенный кэш. Сам запуск сервисов веса
не скачивает. Готовые обученные артефакты хранятся в SQLite ML-сервиса.

Экспериментальный каскад включается только явно:

```sh
docker compose -f docker-compose.yml -f docker-compose.cascade.yml up --build --wait
```

Он использует `config-cascade.yaml` и `runtime/ml/cascade.yaml`: ModernBERT Gate
для релевантности и RoBERTa Tone для тональности. Обе роли сохраняются в одном
атомарном артефакте с общими model ID и version. Tone обучается только на
релевантных комментариях, story обрабатывает только Gate, без sentiment score.
Суммарная загрузка базовых весов — около **0,80 ГБ**, не расход RAM.
Не запускайте оба Compose-варианта одновременно на одних портах.

Версии артефактов immutable и проверяются по SHA-256. API позволяет явно выбрать
версию; incremental-обучение без новых данных возвращает `skipped`.
Настройки Student и источников весов находятся в `runtime/ml/*.yaml`,
SQL — в `runtime/storage/sql/`, промпты Teacher — в `runtime/prompts/`.
Для собственных базовых весов задайте `model_weights.is_local: true` и путь.

### Ресурсы и ограничения качества

Docker на macOS использует **CPU, не MPS**. Для реальной пары каскада serving
пяти сервисов измерен на Linux CPU: пик **2,73 ГиБ RSS** без Teacher.
Это не замер Docker VM, полного обучения или M3/MPS. На Mac проверялись только
tiny-модели; полного замера реальных весов на M3 нет. Оставляйте запас для
Docker, ОС и обучения; используйте один ML worker.

**Каскад экспериментальный: цель «все 27 метрик ≥70%» не достигнута.**
В завершённом исследовании на fixed holdout прошли **10/27**:
comment relevance F1 — **77,17%**, conditional sentiment macro-F1 — **49,55%**,
story recall — **25%**. Есть регрессия joint macro-F1 и story recall;
каскад не заменяет default. Метрики измеряют согласие с Teacher silver,
а не человеческую accuracy. Последующее исследование остановлено;
незавершённая пара не подключена к сервису.

## Проверки

В `ut/` оставлены три основных smoke-теста:

- обучение, сериализация и inference обеих ролей каскада;
- CRUD хранилища и удаление устаревших предсказаний после редактирования;
- одна явно выбранная версия модели в comment/story API.

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s ut -p 'test_*.py' -v
```

`demo/` оставлена **только для CI**: генератор 24 синтетических комментариев и
8 story, tiny-моделей со случайными весами и API E2E. Реальные выгрузки, веса,
лаунчеры и исследовательский код там не хранятся. CI собирает пять контейнеров,
проверяет права, импорт, обучение, scoring, аналитику, HTML-отчёт,
новый текст, story inference и неизменный incremental.
Базовые модели и Teacher для этих проверок не скачиваются.
Синтетический E2E проверяет контракты, **не качество модели**.

[grade.md](grade.md) связывает реализацию с критериями задания.
