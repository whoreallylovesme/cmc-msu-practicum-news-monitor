# Демонстрация и подготовка данных

## Запуск

> **Default сохранён: joint RoBERTa / 1200 комментариев.** Экспериментальный каскад
> не достиг цели «все 27 метрик ≥70%»: **final 10/27, минимум 25%**.
> Есть регрессия joint macro-F1 и story recall; гарантии качества нет.
> PR подготовлен к ревью с этими ограничениями. Успешный API E2E не заменяет качество.

Из корня проекта с Docker и Compose:

```sh
python3 -m pip install -r demo/requirements.txt
python3 demo/start.py --config demo/kubernetes.yaml
```

Команда запускает пять основных сервисов, импортирует **1200 комментариев** из
исходного `demo/data/kubernetes.json`, обучает **один joint CardiffNLP RoBERTa
encoder**, проверяет API и оставляет UI работающим. Корневой `config.yaml` и
`runtime/ml/config.yaml` остаются исходными default-профилями.
Первый запуск скачивает около **0,50 ГБ** базовых весов плюс токенизатор;
это размер загрузки, не RAM. Копия joint-профиля —
`runtime/ml/joint-roberta.yaml`; старые artifacts поддерживаются.
Дашборд: http://127.0.0.1:8080/. Общий Swagger:
http://127.0.0.1:8080/gateway-docs.

`with_teacher: false` оставляет пять сервисов. `true` дополнительно запускает
Teacher профилем Compose `training`; для готовых dataset-меток его GGUF всё равно
не загружается.

Настройки `demo/kubernetes.yaml`:

| Поле | Назначение |
|---|---|
| `with_teacher` | Подключить опциональный Teacher |
| `ports.api`, `ports.ui`, `ports.teacher` | Опубликованные порты |
| `native.base_port`, `native.data_dir` | Нативный запуск и его хранилище |
| `check.url` | Web Master для отдельного E2E |
| `check.training_limit`, `check.timeout` | Лимит обучения и ожидание |

Сущность, алиасы, источник и путь снимка задаются в корневом `config.yaml`.
Размер датасета E2E определяет из самого JSON, отдельного selector 1k/10k нет.

## Экспериментальный каскад: opt-in

Для каскада предусмотрены отдельные `config-cascade.yaml`,
`runtime/ml/cascade.yaml`, `demo/cascade.yaml` и Compose override.
Они используют **1803 комментария**, но **не заменяют default joint/1200**:
качество не прошло целевой gate.

Docker использует отдельный project `hn-monitor-cascade` и его данные.
Опубликованные порты остаются 8081/8080, поэтому сначала остановите обычное демо:

```sh
docker compose -p hn-monitor-demo-kubernetes stop
docker compose -p hn-monitor-cascade -f docker-compose.yml -f docker-compose.cascade.yml up --build --wait
MONITORING_CONFIG="$PWD/config-cascade.yaml" python3 demo/e2e.py --config demo/cascade.yaml
```

`docker-compose.cascade.yml` переопределяет mounts project- и ML-конфигов.
Для нативного opt-in с портами 8203/8204 и отдельным каталогом данных см.
раздел «Нативный запуск».

Каскад — два encoder **в одном ML-сервисе и одном атомарном artifact v4**:
Gate ModernBERT NLI (LoRA, 1 эпоха) для story/comment relevance и Tone CardiffNLP
RoBERTa (полное дообучение, 10 эпох) для тональности комментариев.
Замороженная пара находится в `runtime/ml/cascade.yaml`; модели, ревизии и SHA —
в [основном README](../README.md#экспериментальный-student-каскад-gate--tone).

Первое обучение или загрузка cascade artifact автоматически скачивает закреплённые
веса Gate и Tone: 299 227 092 + 501 045 531 байт, около **0,80 ГБ**, плюс
токенизаторы. FP32-параметры занимают около **1,10 ГБ**, но это не полный расход
RAM пяти сервисов. Опциональный Teacher Qwen3.5-9B добавляет GGUF 7,46 ГБ только
при работе с новой разметкой, не в dataset-демо.
На M3 Pro 36 ГиБ проверены train/inference tiny-моделей обеих архитектур со
случайной инициализацией через MPS; полного Mac-бенчмарка реальных весов нет.
Для выбранной пары ModernBERT + RoBERTa на Linux CPU измерен serving пяти
HTTP-сервисов без Teacher: **2 928 103 424 байт (2,73 ГиБ)** суммарного RSS,
ML — 2 673 565 696 байт (2,49 ГиБ). Probe: холодный и прогретый inference восьми
самых длинных fit-комментариев и story, 155 отсчётов через 200 мс за 30,739 с;
без final-входов и quality-метрик. Это не замер M3/MPS, Docker VM или всего обучения.
Доказательство: [cascade-memory.json](../docs/benchmarks/cascade-memory.json).
Подробности: [model-resources.md](../docs/model-resources.md).

## Снимки и граница оценки

- Исходный `demo/data/kubernetes.json`: 1200 комментариев, без изменений.
- Новый `demo/data/kubernetes-v2.json`: 1803 комментария; metadata —
  `demo/data/kubernetes-v2.metadata.json`. Добавлены 603 реальных HN-комментария
  только из тех же 17 fit-тредов. Входные ID DEV (227) и final (504) сохранены.
- `demo/data/kubernetes-stories.json`: прежние 146 story с прежними метками;
  установленных ошибок в них нет.

Новый comment Teacher-reference использует frozen Qwen3.5-9B с grounded-промптом,
revision `gguf-fbd008d255a970393351950603e60693bc2be607b92f17443b2bb2ec69624cae`.
Опциональный профиль — `runtime/teacher/qwen35-grounded.yaml`, промпт —
`runtime/prompts/target_sentiment_grounded.txt`; исходные evidence- и story-промпты
остаются в `runtime/prompts/`.
Final-метки созданы только после заморозки выбора Student. После получения final
не производился повторный выбор модели, Teacher или числа эпох.
`snapshot_path: demo/data/kubernetes-v2.json` и `pipeline.training_limit: 1803`
находятся только в экспериментальном `config-cascade.yaml`, не в default.
Смена Teacher — не заявленное улучшение accuracy: человеческого gold нет.
Исторические ModernBERT/joint RoBERTa результаты в основном README относятся к
исходной Teacher-разметке и напрямую с новым reference не сравниваются.

Gate обучается на всех train-комментариях и train-story. Tone обучается только
на Teacher-relevant train-комментариях, но при inference обрабатывает все строки
для мягкой композиции с вероятностями Gate. Story проходит только Gate,
без sentiment score.

## E2E и остановка

```sh
python3 demo/e2e.py --config demo/kubernetes.yaml
docker compose -p hn-monitor-demo-kubernetes down
```

Остановка экспериментального Docker-демо с сохранением данных:

```sh
docker compose -p hn-monitor-cascade -f docker-compose.yml -f docker-compose.cascade.yml stop
```

E2E проверяет полный импорт без дублей, fingerprints, права 401/403, обучение,
отдельные story/comment holdout-метрики, story inference тем же artifact,
предсказания всех комментариев, аналитику, HTML-отчёт, новый текст и неизменный
incremental → `skipped`.

`status: passed` означает успешную проверку API-контрактов, а не качество ≥70%.
В `models[].quality_targets` отдельно проверяются все 27 метрик.
Опубликованный final proof проверяется без повторного обучения:

```sh
python3 -m lib.ml.quality docs/benchmarks/cascade-final-e2e.json
```

Команда завершается ненулевым кодом, если хотя бы одна компонента ниже 0,7,
отсутствует или невалидна. Для опубликованного каскада ожидается **exit code 1**.
CI ограничивает обучение двумя CPU-шагами: это проверка контрактов, не качества.

### Выбор по DEV: до заморозки

Замороженный выбор по **DEV**, worst-first: **11/27** метрик ≥70%,
comment Gate F1 **68,376%**, conditional Tone macro-F1 **51,0095%**.
Story relevance DEV — 100% на 23 story с единственной relevant: результат
крайне неустойчив. Это результаты выбора, не final.
Протокол: [student-selection-freeze.json](../docs/benchmarks/student-selection-freeze.json).

### Опубликованный final: 10/27, цель не достигнута

API E2E модели `c1df55b41d2f49df8b9c65e601aa6b63`, version 1, прошёл за
**201,20 с полной API-фазы**: импортированы и оценены 1803 комментария, без
Teacher; неизменный incremental → `skipped`. Это успех контрактов, не качества.
На 504 holdout-комментариях support: negative **41**, neutral **86**, positive
**37**, off-topic **340** — всего **164 Teacher-relevant**.
Story holdout: 27 story, из них 4 relevant.
Проходят только **10/27** метрик, минимум — **25%**.
Comment Gate precision **69,607843% <70%**, recall **86,585366%**.

Прежние кэшированные предсказания joint-модели пересчитаны на **том же новом
reference из 504 комментариев**, без переобучения или изменения предсказаний:

| Teacher silver metric | Старый joint, новый reference | Каскад |
|---|---:|---:|
| Comment relevance F1 | 74,040632% | 77,173913% |
| Conditional sentiment accuracy | 47,560976% | 54,225352% |
| Conditional sentiment macro-F1 | 47,332234% | 49,554626% |
| Joint polarity macro-F1, фиксированные 164 Teacher-relevant | 47,332234% | 45,943563% |
| Four-class accuracy | 60,119048% | 70,436508% |
| Four-class macro-F1 | 46,387030% | 50,759851% |
| Story precision / recall / F1, неизменный reference | 50% / 100% / 66,6667% | 100% / 25% / 40% |

Conditional-подмножества различаются: **164 у joint против 142 у каскада**.
На фиксированных 164 Teacher-relevant joint macro-F1 **ухудшился**.
На story каскад принял только одну из четырёх relevant вместо прежних четырёх;
story accuracy 88,8889% не отменяет регрессии recall до 25%.
Каскад обучался на **1299 комментариях с новым Teacher**, прежний joint —
на **696 со старой разметкой**: это не чистое сравнение архитектур и не
независимое улучшение accuracy. Человеческого gold нет.
**Каскад остаётся opt-in, default joint/1200 сохранён.**

Дальнейшее исследование V3 остановлено по запросу пользователя, неразмеченный
новый final не использовался. Проверенный исследовательский код общей базы
с двумя отдельными LoRA-адаптерами находится в [research/](research/README.md);
он не подключён к ML API. Статус и промежуточные dev-метрики:
[v3-wrapup.json](../docs/benchmarks/v3-wrapup.json).

Публичные результаты:
[API proof и quality targets](../docs/benchmarks/cascade-final-e2e.json),
[итоговый отчёт](../docs/benchmarks/cascade-final-report.json),
[старый joint на новом reference](../docs/benchmarks/baseline-new-reference.json).

Запускайте один ML worker: одна тяжёлая операция, single-flight загрузка и кэш
одного artifact ограничивают копии моделей. При занятости тяжёлый HTTP-запрос
получает `503` с `Retry-After: 1`; metadata API остаётся доступным.

## Регенерация Kubernetes-снимка

`prepare.yaml` задаёт сущность, алиасы, фиксированное окно, лимиты обсуждений и
комментариев, выходные файлы и URL Teacher. `operation` и `story_operation`
принимают `collect`, `label` или `all`.

```sh
python3 demo/prepare.py --config demo/prepare.yaml
python3 demo/prepare_stories.py --config demo/prepare.yaml
```

Сбор комментариев выбирает наиболее обсуждаемые треды среди первых 100 search hits
на термин и применяет один глобальный SHA256-cap без квот по тональности, direct
mentions или root/reply. Story-подготовка добавляет широкую HN-выдачу без entity
query; Teacher C/F размечает все кандидаты, включая story из comment-снимка.
Перед `label` или `all` Teacher уже должен быть запущен: для нативного демо
используйте `teacher_url` порта 8105, для Docker — опубликованный порт Teacher
(по умолчанию 8082) и `with_teacher: true`. `label_cache` и `story_label_cache`
позволяют продолжить разметку после остановки; при смене revision Teacher нужен
новый cache.
При подготовке нового reference сохраняйте его в отдельных файлах и cache:
не перезаписывайте исходные 1200 комментариев, входные ID DEV/final и story-разметку.

Metadata содержит источник, окно, параметры выборки, размеры, покрытие по неделям,
Teacher revision и SHA-256. Story-метки используют только title и HN self-text.
Все метки остаются model-generated silver, а не человеческой оценкой.

## Нативный запуск

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo/run.py --config demo/kubernetes.yaml
```

При `native.base_port: 8100` Web Master работает на 8103, UI — на 8104, Teacher —
на 8105. Это исходный joint/default. Для отдельного E2E задайте `check.url`
в копии YAML. Остановка — Ctrl+C.

Экспериментальный opt-in без изменения default-конфигов:

```sh
ML_CONFIG="$PWD/runtime/ml/cascade.yaml" MONITORING_CONFIG="$PWD/config-cascade.yaml" .venv/bin/python demo/run.py --config demo/cascade.yaml
```

`demo/cascade.yaml` задаёт `native.base_port: 8200` и
`native.data_dir: .local-data/demo-cascade`: Web Master — на 8203, UI — на 8204.
Отдельный E2E использует project-config эксперимента и соответствующие URL:

```sh
MONITORING_CONFIG="$PWD/config-cascade.yaml" MONITOR_E2E_URL=http://127.0.0.1:8203 MONITOR_E2E_UI_URL=http://127.0.0.1:8204 .venv/bin/python demo/e2e.py --config demo/cascade.yaml
```

Логи, веса, базы и resume-файлы сохраняются в `.local-data/` и не коммитятся.
`device: auto` выбирает CUDA, затем MPS, затем CPU; Docker на macOS работает
через Linux CPU, не MPS.
