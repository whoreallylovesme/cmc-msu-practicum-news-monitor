# Мониторинг обсуждений Kubernetes на Hacker News

Система собирает HN-обсуждения, определяет их релевантность Kubernetes и
тональность комментариев, показывает динамику, исходные тексты и HTML-отчёт.
Live story отбирает ML-модель, а не regex или поиск ключевых слов.

## Состав системы

| Сервис | Чем запускается | Ответственность |
|---|---|---|
| Collector | FastAPI | Широкие HN-кандидаты, выбранные треды, replay, курсоры |
| Storage | FastAPI + SQLite/FTS5 | CRUD, метки, предсказания, поиск и аналитика |
| ML | PyTorch + Transformers + FastAPI | Обучение Student, версии, story/comment inference |
| Web Master | FastAPI + HTTPX | Авторизация, gateway и пользовательские сценарии |
| Visualization | Plotly Dash | Графики, комментарии, поиск, Swagger и HTML-отчёт |
| Teacher, опционально | llama.cpp + FastAPI | Генерация новых silver-меток |

Первые пять сервисов обязательны и запускаются Docker Compose. Teacher нужен
только для получения новых меток; для применения готового Student он не нужен.

## Один Student

Используется **один joint Student**, а не каскад и не две независимые модели:

- backbone: `cardiffnlp/twitter-roberta-base-sentiment-latest`, закреплённый
  commit и SHA-256 в `runtime/ml/config.yaml`;
- три предобученных sentiment-logit: negative, neutral, positive;
- четвёртый relevance-logit добавляется к ним с нулевой инициализацией;
- по умолчанию весь encoder и classifier дообучаются совместно
  (`training_mode: full`), а artifact сохраняет веса и конфигурацию в SQLite;
- один `model_id/version` используется и для story, и для комментариев.

Story получает заголовок и HN self-text и возвращает только relevance. Комментарий
получает текст, родителя и заголовок треда и возвращает relevance и тональность.
Для релевантного комментария вычисляется score в диапазоне 0–1; off-topic score
не получает. Внешние статьи по URL не скачиваются.

Teacher-разметка A–F сворачивается в рабочие классы:
`A+B = negative`, `C = neutral`, `D+E = positive`, `F = off-topic`.
Релевантность определяется классификатором по `P(F) < 0.5`, не по наличию слова
Kubernetes или alias в тексте. **Все метрики качества — согласие с Teacher silver,
а не человеческая accuracy.**

## Teacher

Поставляемая конфигурация Teacher — `Qwen/Qwen3-4B-Instruct-2507` в GGUF Q8_0,
запущенная через **llama.cpp b12192**. Веса около 4,28 ГБ скачиваются только при
первом запросе разметки, а не при обычном запуске приложения.

- Комментарий: короткое `EVIDENCE`, затем grammar-constrained выбор A–F.
- Story: прямой constrained выбор `C` (relevant) или `F` (off-topic).
- Промпты: `runtime/prompts/target_sentiment_evidence.txt` и
  `runtime/prompts/story_relevance.txt`.
- Модель, revision и параметры llama.cpp задаются в
  `runtime/teacher/config.yaml`; в Python-коде название модели не зашито.

`pipeline.teacher: dataset` использует готовые silver-метки из снимка и не вызывает
Teacher. `teacher: service` обращается к отдельному Teacher API для новой разметки.

## Запуск на Mac

Нужны Docker с Compose и Python 3. Docker на macOS использует **CPU, а не MPS**.
Полное обучение большой модели лучше выполнять на GPU-сервере; на Mac предназначены
обычный serving и tiny-тесты.

```sh
cp -n .env.example .env
mkdir -p .local-data/data models
docker compose up --build --wait
```

Используется только `docker-compose.yml`; overlay-файлы не нужны. Команда поднимает
сервисы, **но не импортирует данные, не обучает Student и не скачивает его веса**.
Веса RoBERTa около 0,50 ГБ скачиваются при первом обучении или загрузке artifact.

| Интерфейс | Адрес |
|---|---|
| Дашборд | http://127.0.0.1:8080/ |
| Общий Swagger | http://127.0.0.1:8080/gateway-docs |
| Web Master | http://127.0.0.1:8081/docs |

Локальные учётные записи: `admin / admin-demo`, `viewer / viewer-demo`.
Пароли и порты меняются в `.env`.

Остановка с сохранением данных и моделей:

```sh
docker compose down
```

Не добавляйте `-v`, если Docker volumes с комментариями и моделями нужны.

### Данные и первое обучение

Большие датасеты и веса не входят в Git. Положите размеченные данные по путям из
`config.yaml`:

```yaml
snapshot_path: .local-data/data/kubernetes.json
story_snapshot_path: .local-data/data/kubernetes-stories.json
```

Каталог `.local-data/data` подключён к Collector и ML только для чтения. Snapshot
должен содержать Teacher-метки A–F для комментариев и C/F для story. Источник
`hn_snapshot` появляется только при наличии файла; `hacker_news` доступен всегда.

Через Swagger под администратором:

1. Импортируйте комментарии: `POST /api/import` с
   `{"entity":"Kubernetes","source":"hn_snapshot","limit":100}` и продолжайте с
   `next_cursor`.
2. Создайте Student: `POST /services/ml/models` с `{"entity":"Kubernetes"}`.
3. Запустите обучение: `POST /services/ml/models/{id}/train` с
   `{"teacher":"dataset","mode":"from_scratch","limit":1200}`.
   Дождитесь `status: succeeded` у `GET /services/ml/jobs/{job_id}`.
4. Начните живой сбор: `POST /api/import` с
   `{"entity":"Kubernetes","source":"hacker_news","model_id":"<id>","limit":20}`.
   Student отберёт story, Collector скачает их комментарии.
5. Оцените комментарии: `POST /api/score` с
   `{"model_id":"<id>","entity":"Kubernetes","limit":5000}` и выберите модель в GUI.

Без обученной модели live-импорт возвращает `409`: story-фильтр не заменяется
лексическим правилом. ID готовой модели можно записать в `pipeline.model_id`.
Повторное использование существующих томов не требует нового обучения.

### Конфигурация без overlay-файлов

| Переменная | Значение по умолчанию | Назначение |
|---|---|---|
| `MONITOR_CONFIG_FILE` | `./config.yaml` | Сущность, источник, датасеты, pipeline |
| `ML_CONFIG_FILE` | `./runtime/ml/config.yaml` | Backbone и обучение Student |
| `TEACHER_CONFIG_FILE` | `./runtime/teacher/config.yaml` | GGUF, prompts и llama.cpp |

Переменные задают пути **на компьютере** и подключают файлы в стандартные места
внутри контейнеров. Например, `ML_CONFIG_FILE=$PWD/runtime/ml/config.yaml`.

Teacher включается профилем Compose:

```sh
docker compose --profile training up --build --wait
```

Для локального GGUF скопируйте файл в `models/teacher.gguf` и укажите в Teacher
YAML `model_weights.path: /local-model/teacher.gguf` и `is_local: true`.
Каталог `models/` подключён read-only, а `models/*.gguf` игнорируется Git.
SHA-256 локального файла вычисляется при запуске.

## Почему в зависимостях SentencePiece и Protobuf

Они были явно добавлены в `runtime/ml/requirements.txt` коммитом `2c34461` для
поддержки нативных SentencePiece/DeBERTa tokenizer-ов:

- `sentencepiece` читает и обучает SentencePiece-модели;
- `protobuf` нужен Transformers для чтения сериализованного `ModelProto` при
  преобразовании slow SentencePiece tokenizer в fast tokenizer.

Это не новый сервис и не зависимость Qwen. Default RoBERTa использует
`vocab.json + merges.txt` и не вызывает этот путь; зависимости нужны только для
совместимых SentencePiece/DeBERTa конфигураций.

## Проверки

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s ut -p 'test_*.py' -v
```

`demo/` нужна только CI: один tiny joint Student со случайными весами,
24 синтетических комментария и 8 story. CI собирает сервисы и проверяет права,
импорт, обучение, story/comment inference, scoring, аналитику, HTML-отчёт и
incremental. Настоящие веса и Teacher не скачиваются; CI проверяет контракты,
а не качество.

[grade.md](grade.md) связывает реализацию с критериями задания.
