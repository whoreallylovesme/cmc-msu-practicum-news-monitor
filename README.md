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
| ML | `ml:8000` | Student, обучение, версии, валидация и inference |
| Web Master | `web_master:8000` | Авторизация, gateway и пользовательские API-сценарии |
| Visualization | `visualization:8000` | Plotly Dash, интерактивный GUI и общий Swagger |
| Teacher, опционально | `teacher:8000` | Разметка новых примеров отдельной GGUF-моделью |

Пять основных сервисов независимы и обязательны для демонстрации. Teacher нужен
для генерации новых silver-меток и подключается профилем Compose `training`.
По умолчанию Student — один joint encoder. Опциональный экспериментальный каскад
использует два encoder внутри того же ML-сервиса, без дополнительных контейнеров.
У каждого сервиса есть собственные `main.py`, `config.yaml`, Dockerfile и HTTP API.
Наружу обычно публикуются только Web Master и Visualization; внутренние адреса не
являются публичными.

## Запуск

> **Каскад остаётся экспериментальным и не включён по умолчанию.** На фиксированном
> final holdout цель «все 27 метрик ≥70%» **не достигнута: 10/27, минимум 25%**.
> Есть регрессия joint macro-F1 и story recall. Гарантии качества нет;
> успешный API E2E её не заменяет. PR подготовлен к ревью; это не рекомендация
> включать экспериментальный профиль по умолчанию.

Нужны Docker с Compose и Python 3. Команды выполняются из корня проекта:

```sh
cp -n .env.example .env
python3 -m pip install -r demo/requirements.txt
python3 demo/start.py --config demo/kubernetes.yaml
```

Команда собирает пять сервисов, импортирует исходные **1200 комментариев** из
`demo/data/kubernetes.json`, обучает **один joint CardiffNLP RoBERTa encoder**
из `runtime/ml/config.yaml`, выполняет полный API E2E и оставляет UI работающим.
Корневой `config.yaml` и этот запуск по умолчанию сохранены без перехода на каскад.
При первом запуске автоматически скачиваются закреплённые базовые веса joint
Student — около **0,50 ГБ**, плюс токенизатор. Это размер загрузки, не расход RAM.
Для готовых dataset-меток GGUF Teacher не загружается, в том числе опциональный
Qwen3.5-9B (7,46 ГБ), использованный для нового reference.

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

### Экспериментальный каскад: только opt-in

Отдельные `config-cascade.yaml`, `runtime/ml/cascade.yaml` и `demo/cascade.yaml`
задают каскад и v2-reference на **1803 комментария**. Они не заменяют default.
Docker-профиль использует отдельный Compose project и его данные, но те же
опубликованные порты 8081/8080: **сначала остановите обычное демо**.

```sh
docker compose -p hn-monitor-demo-kubernetes stop
docker compose -p hn-monitor-cascade -f docker-compose.yml -f docker-compose.cascade.yml up --build --wait
MONITORING_CONFIG="$PWD/config-cascade.yaml" python3 demo/e2e.py --config demo/cascade.yaml
```

Override `docker-compose.cascade.yml` подключает экспериментальные project- и
ML-конфиги. Остановка без удаления данных:

```sh
docker compose -p hn-monitor-cascade -f docker-compose.yml -f docker-compose.cascade.yml stop
```

Нативный opt-in использует отдельные порты 8203/8204 и
`.local-data/demo-cascade`; команда приведена в разделе «Проверки» и
[demo/README.md](demo/README.md#нативный-запуск).

## Данные и модели

Исходный `demo/data/kubernetes.json` содержит 1200 публичных комментариев из 26 обсуждений
HN за фиксированный интервал 2025 года. Сохранены исходный текст, дата, ссылка,
заголовок и родительский комментарий. Выборка использует наиболее обсуждаемые треды среди первых 100 search hits на термин
и один глобальный детерминированный cap по SHA-256, без квот по
тональности, релевантности или типу ответа. Metadata рядом содержит источник,
границы, фактическое покрытие по неделям, число строк и SHA-256.

Новый reference — `demo/data/kubernetes-v2.json` на **1803 комментария** с
`demo/data/kubernetes-v2.metadata.json`. Добавлены 603 реальных HN-комментария
только в fit-часть из тех же 17 fit-тредов. Входные ID DEV (227 комментариев)
и final (504 комментария) не изменены; исходный JSON на 1200 строк не перезаписывается.
Комментарии нового reference размечены замороженным Qwen3.5-9B с grounded-промптом,
revision `gguf-fbd008d255a970393351950603e60693bc2be607b92f17443b2bb2ec69624cae`.
Final-метки созданы только после заморозки выбора Student. По final не
производились повторный выбор модели, Teacher или числа эпох; замороженный
профиль не менялся после получения результата.
Смена Teacher создаёт **другой silver-reference**, а не доказательство повышения
accuracy: независимой человеческой разметки нет.

`demo/data/kubernetes-stories.json` содержит 146 story-кандидатов с заголовком и
HN self-text. Сюда входят story из снимка комментариев и широкая выдача HN без
entity query; все они размечены Teacher как `C` (релевантно) или `F` (off-topic).
Разбиение train/holdout стратифицировано по Teacher-классу. Metadata раскрывает
`origin`, классы и временные границы каждой подвыборки: широкие кандидаты собраны
из нескольких chronological pages, а не из всего полугодового окна, поэтому origin
и класс могут быть связаны. Внешние статьи по URL не скачиваются. Это обогащённая
silver-выборка, а не оценка живой частоты релевантных story на HN.
Снимок из 146 story и его исходные Teacher-метки сохранены без изменений:
установленных ошибок в них нет.

Эффективный story split согласован с comment split: story train не пересекается с
comment holdout, а story-holdout, попавшие в comment train, исключаются из оценки
с явным `story_excluded_items` и списком ID. Изменение story-снимка или конфликт
старых story-train ролей с новым comment holdout требуют `from_scratch`.

Разметка A–F получена от Teacher и является **model-generated silver**, а не
человеческим эталоном. Согласие Student с ней измеряет дистилляцию, а не
независимую точность на HN. Story и comment holdout-метрики сохраняются отдельно.
Hard silver для комментариев строится по тому же coarse-правилу A+B/C/D+E/F, что и
inference, а не по raw six-way argmax. Conditional polarity считается на пересечении
Teacher-relevant и Student-accepted; совместные gold-relevant метрики штрафуют также
ошибочные отказы Gate.

### Student по умолчанию: joint CardiffNLP RoBERTa

`runtime/ml/config.yaml` сохраняет исходный joint-профиль: один encoder с
выходами negative, neutral, positive и off-topic, полное дообучение, 6 эпох.
Сохраняются три pretrained sentiment-выхода CardiffNLP, добавляется relevance-выход.
Story обучает только релевантность; комментарии — релевантность и тональность.
Default использует исходный reference на 1200 строк, а не новый Teacher-reference.
Копия joint-профиля находится в `runtime/ml/joint-roberta.yaml`;
существующие ModernBERT LoRA и joint RoBERTa artifacts поддерживаются.

### Экспериментальный Student: каскад Gate + Tone

**Final: только 10/27 метрик ≥70%, минимум 25%; цель не достигнута.
Каскад не продвигается в default и не даёт гарантии качества.**

Замороженный opt-in профиль `runtime/ml/cascade.yaml` использует два encoder,
не генеративные LLM:

| Роль | Модель | Обучение |
|---|---|---|
| Gate: релевантность комментариев и story | [MoritzLaurer/ModernBERT-base-zeroshot-v2.0](https://huggingface.co/MoritzLaurer/ModernBERT-base-zeroshot-v2.0) | NLI-голова, LoRA, 1 эпоха |
| Tone: тональность относительно сущности | [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | Три sentiment-выхода, полное дообучение, 10 эпох |

Ревизии базовых весов соответственно:
`d421c4545a438fd006fb43f8b981c5d908faa1e1` и
`3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7`.
SHA-256 замороженного ML YAML:
`9ff35d56ab98c92472feb29263e75525ec370d9b7caa8a5dc280f3c880fd216d`.
Лицензии: Gate — Apache-2.0, Tone — CC BY 4.0; источник Tone —
CardiffNLP, [TimeLMs](https://aclanthology.org/2022.acl-demo.25/).

Gate обучается на всех train-комментариях и train-story; Tone — **только на
Teacher-relevant train-комментариях**, без story. Оба используют текст и целевую
сущность, комментарии также получают заголовок и родительский контекст.
Веса классов вычисляются только по train-частотам.
При inference Tone обрабатывает **все** комментарии: вероятности трёх тонов
умножаются на `P(relevant)` Gate, а `P(F)` берётся у Gate. Поэтому каскад не
обещает экономию за счёт пропуска off-topic строк. Окончательная релевантность
определяется по `P(F) < 0.5`, не regex и не наличию ключевого слова.
Скалярная оценка 0–1 выдаётся только релевантным комментариям.
Story проходит только Gate и никогда не получает sentiment score.

Обе роли сохраняются как **один атомарный artifact v4**, с общими model ID и
version. При первой загрузке каскада скачиваются 299 227 092 + 501 045 531 байт
базовых весов, около **0,80 ГБ**, плюс токенизаторы. Это не расход RAM.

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
`runtime/prompts/story_relevance.txt`. Для нового comment-reference предусмотрены
опциональные `runtime/teacher/qwen35-grounded.yaml` и третий промпт
`runtime/prompts/target_sentiment_grounded.txt`; модель и параметры задаются в YAML.

## Ресурсы экспериментального каскада и MacBook Pro M3 Pro

Ориентир для локального запуска — M3 Pro с 36 ГиБ общей памяти без обязательного
Teacher. FP32-параметры выбранной пары занимают примерно **1,10 ГБ**; это не
общий пик пяти сервисов и не размер скачиваемых файлов. Дополнительно нужны
активации, градиенты и Adam при обучении, сериализация, SQLite, Python и ОС.
Обучение ролей последовательное; одна тяжёлая операция и single-flight загрузка
с одним artifact в кэше ограничивают дублирование памяти. Запускайте один ML worker.
Занятые тяжёлые HTTP-операции возвращают `503` с `Retry-After: 1`,
при этом metadata API остаётся отзывчивым.

На MPS проверены обучение и inference tiny-моделей обеих архитектур со случайной
инициализацией: это тест совместимости, **не полный Mac-бенчмарк реальных весов**.
Docker на macOS использует CPU, не MPS.
Для **выбранной пары ModernBERT + RoBERTa** измерен serving пяти HTTP-сервисов
на Linux CPU без Teacher: пик суммарного RSS **2 928 103 424 байт (2,73 ГиБ)**,
ML — 2 673 565 696 байт (2,49 ГиБ). За 30,739 с получены 155 отсчётов с шагом
200 мс при холодном и прогретом inference восьми самых длинных fit-комментариев
и story. Final-входы и quality-метрики в этом probe не использовались.
Это **не замер M3/MPS, Docker VM или полного обучения**. Прежний замер
ModernBERT + DeBERTa ABSA сохранён отдельно и не относится к выбранной паре.
Доказательство: [cascade-memory.json](docs/benchmarks/cascade-memory.json).
Границы замеров:
[docs/model-resources.md](docs/model-resources.md).

## Выбор по DEV: до заморозки

Выбор пары и числа эпох заморожен по DEV по принципу worst-first для 27 метрик.
На DEV порог 70% проходят **11 из 27**: comment Gate F1 — **68,376%**,
conditional Tone macro-F1 — **51,0095%**. Story relevance на DEV — 100%,
но это лишь 23 story с **одной relevant**; такой результат крайне неустойчив.
**Цель «все 27 метрик ≥70%» не достигнута.**
Это согласие с новым Teacher silver, не человеческая accuracy.
Это результаты выбора, **не final**. После заморозки модель, Teacher и число эпох
не подбирались заново; итоговый holdout-результат опубликован ниже.
Публичный протокол заморозки:
[student-selection-freeze.json](docs/benchmarks/student-selection-freeze.json).

## Финальный fixed holdout: цель не достигнута

API E2E модели `c1df55b41d2f49df8b9c65e601aa6b63`, version 1, прошёл:
1803 комментария импортированы и оценены, Teacher не вызывался,
неизменный incremental → `skipped`. Полная API-фаза заняла **201,20 с**;
это не время только обучения.

В финальных 504 комментариях Teacher-support: negative **41**, neutral **86**,
positive **37**, off-topic **340**; всего **164 Teacher-relevant**.
Story holdout — **27**, из них **4 relevant**, с прежними story-метками.
Из 27 quality targets проходят только **10**, минимум — **25%**.
Comment relevance precision **69,607843% <70%**, recall **86,585366%**,
F1 **77,173913%**; precision не округляется до проходных 70%.
Conditional Tone оценивается на **142** принятых Teacher-relevant комментариях.

### Сравнение на одном новом reference

Ниже прежние **кэшированные предсказания** joint-модели
`741b159739e2428f84d8f3cdf42aca29`, version 1, пересчитаны по тем же новым
504 Teacher-меткам: модель **не переобучалась, предсказания не менялись**.
Story-reference остался исходным.

| Teacher silver metric | Старый joint, новый reference | Замороженный каскад |
|---|---:|---:|
| Comment relevance F1 | 74,040632% | 77,173913% |
| Conditional sentiment accuracy | 47,560976% | 54,225352% |
| Conditional sentiment macro-F1 | 47,332234% | 49,554626% |
| Joint polarity accuracy, фиксированные 164 Teacher-relevant | 47,560976% | 46,951219% |
| Joint polarity macro-F1, фиксированные 164 Teacher-relevant | 47,332234% | 45,943563% |
| Four-class accuracy | 60,119048% | 70,436508% |
| Four-class macro-F1 | 46,387030% | 50,759851% |
| Story relevance accuracy | 85,19% | 88,8889% |
| Story relevance precision | 50% | 100% |
| Story relevance recall | 100% (4/4) | 25% (1/4) |
| Story relevance F1 | 66,6667% | 40% |

Conditional-подмножества **различаются: 164 у joint и 142 у каскада**.
Сравнение на фиксированных 164 Teacher-relevant учитывает отказы Gate и
показывает **ухудшение joint macro-F1**, несмотря на рост relevance F1 и
four-class метрик. На story каскад пропустил три из четырёх relevant:
рост precision сопровождается сильной регрессией recall и F1.
Новый каскад обучался на **1299 комментариях с новым Teacher**, прежний joint —
на **696 со старой разметкой**. Поэтому это не чистая абляция архитектуры
и не доказательство независимого улучшения accuracy; человеческого gold нет.

**Каскад сохранён только как opt-in эксперимент; default joint/1200 не заменён.
Цель 27/27 ≥70% не достигнута; ограничения вынесены на ревью.**

Публичные результаты:
[полный API proof с quality targets](docs/benchmarks/cascade-final-e2e.json),
[итоговый отчёт](docs/benchmarks/cascade-final-report.json),
[прежний joint на новом reference](docs/benchmarks/baseline-new-reference.json).

### Итог исследования V3

Дальнейшие прогоны остановлены по запросу пользователя. На отдельном dev-наборе
из 2000 комментариев наиболее успешный по comment F1 завершённый relevance-вариант
дал **72,04%** (recall **68,02%**, то есть ниже 70%); на
80 dev-story — precision **100%**, recall **77,78%**, F1 **87,50%**.
Это **промежуточные dev-результаты одного компонента**, не оценка готовой пары
на final и не прямое сравнение с таблицей выше.

Новый final — 4000 комментариев из 80 тредов и 160 story — остался
неразмеченным и не использовался для выбора. Незавершённое обучение остановлено,
чекпойнты сохранены; неподтверждённый preset не заменяет рабочую конфигурацию.
В репозиторий включён протестированный [прототип общей NLI-базы](demo/research/README.md)
с отдельными Gate/Tone-адаптерами, но без подключения к production API.
Подробный статус: [v3-wrapup.json](docs/benchmarks/v3-wrapup.json).

## Исторический исходный замер: ModernBERT

Этот раздел и следующий сохраняют результаты **исходного reference на 1200
комментариев со старой Teacher-разметкой**. Они не характеризуют текущий каскад
и не сравнимы напрямую с новым Teacher-reference, даже при совпадающих входных ID.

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

## Исторический fine-tuning: joint CardiffNLP RoBERTa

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

Корневой `config.yaml` сохраняет исходный default:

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

Отдельный `config-cascade.yaml` задаёт `training_limit: 1803` и
`snapshot_path: demo/data/kubernetes-v2.json`. Docker override и переменные
`MONITORING_CONFIG`/`ML_CONFIG` в нативном запуске явно выбирают эксперимент;
по умолчанию эти настройки не применяются.

`monitoring.source` задаёт источник по умолчанию. Для живого сбора нужен обученный
`pipeline.model_id` либо `model_id` в `/api/import`: без Student story не отбираются.
`pipeline.teacher: service` используется при обучении на новых Teacher-метках; для
inference уже обученного artifact Teacher не нужен. Live `limit` ограничивает число
story-кандидатов, их треды загружаются целиком; offline `limit` по-прежнему
ограничивает число комментариев в батче.

Настройки default Student находятся в `runtime/ml/config.yaml`, замороженного
каскада — в `runtime/ml/cascade.yaml`. SQL-схема, FTS5, триггеры
и запросы Storage находятся в `runtime/storage/sql/`, а не в Python-строках.
Три промпта Teacher находятся в `runtime/prompts/`; grounded-вариант опционален.

Для каскада базовые веса задаются отдельно в `student_relevance.model_weights`
и `student_sentiment.model_weights`; у legacy joint-профиля —
в `student_encoder.model_weights`. Это HTTPS URL с
закреплённым commit Hugging Face, SHA-256 и размером файла. Файлы токенизатора
перечислены в `companion_assets`. При первом обучении или загрузке артефакта
отсутствующие файлы автоматически скачиваются в `cache_dir`; проверенный кэш
используется повторно, повреждённые файлы скачиваются заново. Для локальных весов
задайте `is_local: true` и путь к файлу или каталогу.

`training_mode: full` дообучает весь encoder, `lora` — адаптер и головы.
У каскада фиксированы Gate LoRA, Tone full и `input_order: document_target`.
Legacy encoder поддерживает ModernBERT, RoBERTa и DeBERTa-v2/v3, а также порядок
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
Не перезаписывайте исходный снимок и не переносите новые комментарии в DEV/final:
расширение v2 относится только к fit; новый Teacher требует отдельного reference
и cache. Story-снимок и его метки не меняются вместе с comment-reference.

## Проверки

```sh
python3 -m unittest discover -s ut -p 'test_*.py'
python3 demo/e2e.py --config demo/kubernetes.yaml
```

Успешный API E2E (`status: passed`) **не означает** достижения качества.
`models[].quality_targets` отдельно оценивает те же 27 компонент:
11 общих comment-метрик, 4 story-метрики и precision/recall/F1 четырёх классов.
Для строгой проверки опубликованного каскадного JSON proof без нового обучения:

```sh
python3 -m lib.ml.quality docs/benchmarks/cascade-final-e2e.json
```

Команда возвращает ненулевой exit code, если хотя бы одна метрика ниже
0,7 либо отсутствует/невалидна. Порог применяется к исходным значениям без
округления до проходного результата. Для опубликованного каскада ожидается
**exit code 1**: проходит только 10/27.

CI собирает пять контейнеров, выполняет модульные тесты и полный Kubernetes E2E:
импорт без дублей, права 401/403, обучение, оценку всех строк, аналитику, поиск,
HTML-отчёт, новый текст и неизменный incremental → `skipped`. CPU-прогон CI
ограничивает обучение двумя CPU-шагами: это проверка контрактов,
не оценка качества и не доказательство достижения 27/27.

Нативный запуск Python 3.12:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo/run.py --config demo/kubernetes.yaml
```

При `native.base_port: 8100` Web Master доступен на 8103, UI — на 8104, опциональный
Teacher — на 8105. Нативный запуск останавливается через Ctrl+C.

Экспериментальный каскад запускается отдельно, без изменения default-конфигов:

```sh
ML_CONFIG="$PWD/runtime/ml/cascade.yaml" MONITORING_CONFIG="$PWD/config-cascade.yaml" .venv/bin/python demo/run.py --config demo/cascade.yaml
```

Здесь Web Master — http://127.0.0.1:8203/, UI — http://127.0.0.1:8204/,
данные — `.local-data/demo-cascade`. Для отдельной E2E-проверки этих портов:

```sh
MONITORING_CONFIG="$PWD/config-cascade.yaml" MONITOR_E2E_URL=http://127.0.0.1:8203 MONITOR_E2E_UI_URL=http://127.0.0.1:8204 .venv/bin/python demo/e2e.py --config demo/cascade.yaml
```

[grade.md](grade.md) связывает реализацию с критериями задания. Данные выполнения,
веса, логи и результаты сохраняются в томах или `.local-data/` и не коммитятся.
