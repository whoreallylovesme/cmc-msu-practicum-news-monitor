# Мониторинг обсуждений Kubernetes на Hacker News

Система собирает комментарии Hacker News, определяет их отношение к Kubernetes и
релевантность, показывает динамику, источники и исходные тексты. Пользователь
работает с дашбордом и HTML-отчётом; сущность, источник и параметры обучения
задаются в YAML.

## Пользовательские сценарии

1. **Импорт данных:** replay сохранённого снимка либо модельный отбор live story и загрузка их комментариев.
2. **Обучение и применение модели:** создать Student, обучить или дообучить его,
   классифицировать story, оценить комментарии и получить предсказание для нового текста.
3. **Анализ обсуждений:** смотреть динамику по дням/неделям, источники, сводку и
   комментарии выбранного периода, искать слова в текстах.
4. **Экспорт результата:** скачать HTML-отчёт по выбранной модели и сущности.

Первые два сценария доступны администратору через API; читателю доступны анализ,
поиск, комментарии и отчёт в GUI и через API. ML-модель участвует в отборе live
story, оценке, аналитике, фильтрации релевантных упоминаний и отчёте.

## Архитектура

| Сервис | Адрес в Docker-сети | Ответственность |
|---|---|---|
| Collector | `collector:8000` | Широкие story-кандидаты, выбранные треды, replay, курсоры и журнал |
| Storage | `storage:8000` | CRUD, SQLite, FTS5, метки, предсказания и аналитика |
| ML | `ml:8000` | Обучение, дообучение, версии, валидация и inference |
| Web Master | `web_master:8000` | Авторизация, gateway и пользовательские API-сценарии |
| Visualization | `visualization:8000` | Plotly Dash, интерактивный GUI и общий Swagger |
| Teacher, опционально | `teacher:8000` | Разметка новых примеров отдельной GGUF-моделью |

Пять основных сервисов независимы и обязательны для демонстрации. Teacher нужен
для генерации новых silver-меток и подключается профилем Compose `training`.
У каждого сервиса есть собственные `main.py`, `config.yaml`, Dockerfile и HTTP API.
Наружу обычно публикуются только Web Master и Visualization; внутренние адреса не
являются публичными.

## Запуск

Нужны Docker с Compose и Python 3. Команды выполняются из корня проекта:

```sh
cp -n .env.example .env
python3 -m pip install -r demo/requirements.txt
python3 demo/start.py --config demo/kubernetes.yaml
```

Команда собирает пять сервисов, импортирует 1200 размеченных комментариев,
обучает Student, выполняет полный API E2E и оставляет UI работающим. При первом
запуске скачиваются закреплённые базовые веса Student, около 0,50 ГБ. GGUF Teacher для
готовой разметки не нужен.

| Интерфейс | Адрес |
|---|---|
| Дашборд | http://127.0.0.1:8080/ |
| Общий Swagger | http://127.0.0.1:8080/gateway-docs |
| Web Master | http://127.0.0.1:8081/docs |

Учётные записи по умолчанию: `admin / admin-demo` и `viewer / viewer-demo`.
Пароли и порты меняются в `.env` и `demo/kubernetes.yaml`.

Остановка с сохранением данных и моделей:

```sh
docker compose -p hn-monitor-demo-kubernetes down
```

Повторная проверка уже запущенного демо:

```sh
python3 demo/e2e.py --config demo/kubernetes.yaml
```

## Данные и модели

`demo/data/kubernetes.json` содержит 1200 публичных комментариев из 26 обсуждений
HN за фиксированный интервал 2025 года. Сохранены исходный текст, дата, ссылка,
заголовок и родительский комментарий. Выборка использует наиболее обсуждаемые треды среди первых 100 search hits на термин
и один глобальный детерминированный cap по SHA-256, без квот по
тональности, релевантности или типу ответа. Metadata рядом содержит источник,
границы, фактическое покрытие по неделям, число строк и SHA-256.

`demo/data/kubernetes-stories.json` содержит 146 story-кандидатов с заголовком и
HN self-text. Сюда входят story из снимка комментариев и широкая выдача HN без
entity query; все они размечены Teacher как `C` (релевантно) или `F` (off-topic).
Разбиение train/holdout стратифицировано по Teacher-классу. Metadata раскрывает
`origin`, классы и временные границы каждой подвыборки: широкие кандидаты собраны
из нескольких chronological pages, а не из всего полугодового окна, поэтому origin
и класс могут быть связаны. Внешние статьи по URL не скачиваются. Это обогащённая
silver-выборка, а не оценка живой частоты релевантных story на HN.

Эффективный story split согласован с comment split: story train не пересекается с
comment holdout, а story-holdout, попавшие в comment train, исключаются из оценки
с явным `story_excluded_items` и списком ID. Изменение story-снимка или конфликт
старых story-train ролей с новым comment holdout требуют `from_scratch`.

Разметка A–F получена от Teacher и является **model-generated silver**, а не
человеческим эталоном. Согласие Student с ней измеряет дистилляцию, а не
независимую точность на HN. Story и comment holdout-метрики сохраняются отдельно.
Hard silver для комментариев строится по тому же coarse-правилу A+B/C/D+E/F, что и
inference, а не по raw six-way argmax. Conditional polarity считается на принятых
релевантных комментариях; совместные gold-relevant метрики сохранены отдельно.

Один Student — encoder с четырьмя выходными logits: отрицательный,
нейтральный, положительный и off-topic. В конфигурации выбран
[CardiffNLP RoBERTa](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest):
предобученные три sentiment-выхода сохраняются, добавляется relevance-выход,
после чего дообучается вся модель. Базовые веса распространяются под CC BY 4.0;
источник — CardiffNLP, [TimeLMs](https://aclanthology.org/2022.acl-demo.25/).
Прежние ModernBERT LoRA-артефакты продолжают поддерживаться.
Вход явно содержит `Input type: story`
или `Input type: comment`. Story обучает только relevance-logit мягкой целью
Teacher `P(F)`; комментарий совместно обучает relevance и три тона через A–F
дистилляцию. Комментарий получает текст, заголовок и родительский контекст.
Веса классов вычисляются только по train-частотам; holdout не участвует в их
подборе. Окончательная релевантность на обоих уровнях определяется классификатором
по `P(F) < 0.5`, не regex и не проверка наличия упоминания. Скалярная оценка 0–1
выдаётся только релевантным комментариям; story sentiment score не получает.

Живой сбор работает так: Collector получает широкую страницу
`/search_by_date?tags=story` без entity query, Web Master вызывает
`/predict/stories`, Collector скачивает только принятые моделью треды, затем тот же
artifact оценивает их комментарии. Лексического story-фильтра нет. Offline-снимок
воспроизводится целиком без сетевого story-gate.

ML поддерживает immutable-версии артефактов с SHA-256, предсказание явной версии,
дообучение на новых/изменённых примерах и `skipped`, если данных для обновления
нет. Registry хранится в SQLite.

Teacher — отдельная model-agnostic HTTP-граница. Поставляемая GGUF-конфигурация
использует llama.cpp b12192: комментарии получают короткое `EVIDENCE` и
grammar-constrained A–F, story — прямой constrained C/F. Промпты находятся в
`runtime/prompts/target_sentiment_evidence.txt` и
`runtime/prompts/story_relevance.txt`; модель и параметры задаются в YAML.

## Исходный замер качества: ModernBERT

Полный CUDA E2E модели `de028c5af77e486190e82114797d18fe`, version 1, прошёл:
импорт и scoring 1200 комментариев, story inference тем же artifact и unchanged
incremental → `skipped`. Обучение заняло 214 секунд; trainable parameters 2,43 млн
из 398,27 млн, несжатый adapter 9,72 МБ.

| Teacher silver holdout | Examples | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Story relevance | 27, включая 4 relevant | 100% | 100% | 100% | 100% |
| Comment relevance | 504 из 5 тредов | 89,29% | 90,51% | 89,86% | 90,18% |

Для комментариев coarse class agreement 66,07%, macro-F1 54,22%. Conditional
polarity на 248 принятых релевантных комментариях: accuracy 52,82%, macro-F1
48,26%; positive recall 21,62%. Поэтому результат не является доказательством
одинаково высокого качества всех метрик.

Это **согласие с Teacher silver**, а не человеческая accuracy. Story holdout очень
мал: одна ошибка relevant меняет recall на 25 процентных пунктов; origin и класс
в обогащённой выборке связаны. Пять story, пересекающихся с comment train,
исключены из story-оценки. Comment holdout содержит только пять независимых тредов.
100% story relevance на этой выборке не является оценкой качества на всём HN.

## Fine-tuning: CardiffNLP RoBERTa

Модель `741b159739e2428f84d8f3cdf42aca29`, version 1, использует полный
fine-tuning CardiffNLP RoBERTa. Выбор модели и эпохи сделан по четырём dev-тредам
(227 комментариев), выделенным только из исходного train. Финальный holdout
не использовался для выбора модели, эпохи или порога.

Затем модель обучена через ML API на 696 train-комментариях и 114 story:
6 эпох, 306 optimizer steps, 113 секунд CUDA. Все 124,65 млн параметров
дообучаются; несжатый полный checkpoint — 498,59 МБ, а не небольшой LoRA adapter.

Сравнение с baseline выше на тех же 504 holdout-комментариях из пяти тредов:

| Teacher silver metric | ModernBERT LoRA | RoBERTa full fine-tuning |
|---|---:|---:|
| Conditional sentiment accuracy | 52,82% | 69,72% |
| Conditional sentiment macro-F1 | 48,26% | 65,63% |
| Positive recall, все 74 Teacher-positive | 21,62% | 63,51% |
| Joint polarity accuracy, все 276 Teacher-relevant | 47,46% | 63,41% |
| Joint polarity macro-F1, все 276 Teacher-relevant | 45,36% | 62,37% |
| Comment relevance F1 | 90,18% | 90,45% |
| Four-class accuracy | 66,07% | 74,40% |
| Four-class macro-F1 | 54,22% | 66,47% |

Conditional sentiment оценивается на пересечении Teacher-relevant и
Student-accepted: 248 комментариев у baseline и 251 у новой модели. Эти подмножества
различаются. Joint-метрики используют одни и те же 276 Teacher-relevant
комментариев и штрафуют также ошибочные отказы по relevance.

**Компромисс на story-уровне:** на прежних 27 story accuracy снизилась со 100%
до 85,19%, precision — до 50%, F1 — до 66,67%; recall остался 100% (4/4).
Четыре off-topic story ошибочно приняты, релевантные story не потеряны.
Это маленькая обогащённая выборка, не оценка качества на всём HN.

Обучение через API и последующая E2E-проверка неизменного артефакта завершены:
1200 комментариев импортированы и оценены, работают story inference тем же
artifact/version, аналитика, HTML-отчёт через Visualization, новый текст и
неизменный incremental → `skipped`. Все показатели остаются **согласием
с Teacher silver**, а не человеческой accuracy.

## Конфигурация

```yaml
monitoring:
  query: Kubernetes
  aliases: [K8s]
  source: hn_snapshot  # или hacker_news
pipeline:
  model_id: null
  teacher: dataset
  training_limit: 1200
snapshot_path: demo/data/kubernetes.json
story_snapshot_path: demo/data/kubernetes-stories.json
```

`monitoring.source` задаёт источник по умолчанию. Для живого сбора нужен обученный
`pipeline.model_id` либо `model_id` в `/api/import`: без Student story не отбираются.
`pipeline.teacher: service` используется при обучении на новых Teacher-метках; для
inference уже обученного artifact Teacher не нужен. Live `limit` ограничивает число
story-кандидатов, их треды загружаются целиком; offline `limit` по-прежнему
ограничивает число комментариев в батче.

Настройки Student находятся в `runtime/ml/config.yaml`. SQL-схема, FTS5, триггеры
и запросы Storage находятся в `runtime/storage/sql/`, а не в Python-строках.
Оба промпта Teacher находятся в `runtime/prompts/`.

Базовые веса Student задаются в `student_encoder.model_weights`: HTTPS URL с
закреплённым commit Hugging Face, SHA-256 и размером файла. Файлы токенизатора
перечислены в `companion_assets`. При первом обучении или загрузке артефакта
отсутствующие файлы автоматически скачиваются в `cache_dir`; проверенный кэш
используется повторно, повреждённые файлы скачиваются заново. Для локальных весов
задайте `is_local: true` и путь к файлу или каталогу.

`training_mode: full` дообучает весь encoder, `lora` — адаптер и головы.
Поддерживаются ModernBERT, RoBERTa и DeBERTa-v2/v3. `input_order` задаёт порядок
пары `target_document` или `document_target`. Смена базовых весов, режима обучения
или порядка входов требует нового обучения с `from_scratch`; сохранённые версии
продолжают использовать собственные веса и настройки. Скачивание базовых весов
не заменяет обучение Student: готовые артефакты хранятся в SQLite ML-сервиса.

## Подготовка нового снимка

`demo/prepare.py` скачивает публичные обсуждения, очищает HTML, применяет один
глобальный cap и пакетно размечает каждый комментарий через Teacher.
`demo/prepare_stories.py` добавляет широкие story-кандидаты, размечает их C/F и
стратифицирует train/holdout. Resume-файлы сохраняются после каждого батча.
Параметры окон, лимитов, URL Teacher и путей находятся в `demo/prepare.yaml`:

```sh
python3 demo/prepare.py --config demo/prepare.yaml
python3 demo/prepare_stories.py --config demo/prepare.yaml
```

Повторная выгрузка может отличаться после редактирования или удаления записей HN.
Датасет в репозитории является границей воспроизводимости демонстрации.

## Проверки

```sh
python3 -m unittest discover -s ut -p 'test_*.py'
python3 demo/e2e.py --config demo/kubernetes.yaml
```

CI собирает пять контейнеров, выполняет модульные тесты и полный Kubernetes E2E:
импорт без дублей, права 401/403, обучение, оценку всех строк, аналитику, поиск,
HTML-отчёт, новый текст и неизменный incremental → `skipped`. CPU-прогон CI
ограничивает обучение двумя шагами: это проверка контрактов, не оценка качества.

Нативный запуск Python 3.12:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo/run.py --config demo/kubernetes.yaml
```

При `native.base_port: 8100` Web Master доступен на 8103, UI — на 8104, опциональный
Teacher — на 8105. Нативный запуск останавливается через Ctrl+C.

[grade.md](grade.md) связывает реализацию с критериями задания. Данные выполнения,
веса, логи и результаты сохраняются в томах или `.local-data/` и не коммитятся.
