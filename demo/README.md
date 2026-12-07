# Демонстрация и подготовка данных

## Запуск

Из корня проекта с Docker и Compose:

```sh
python3 -m pip install -r demo/requirements.txt
python3 demo/start.py --config demo/kubernetes.yaml
```

Команда запускает пять основных сервисов, импортирует 1200 комментариев из
снимка Kubernetes, обучает одного Student на story и comment уровнях, проверяет API
и оставляет UI работающим.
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

## E2E и остановка

```sh
python3 demo/e2e.py --config demo/kubernetes.yaml
docker compose -p hn-monitor-demo-kubernetes down
```

E2E проверяет полный импорт без дублей, fingerprints, права 401/403, обучение,
отдельные story/comment holdout-метрики, story inference тем же artifact,
предсказания всех комментариев, аналитику, HTML-отчёт, новый текст и неизменный
incremental → `skipped`.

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
на 8105. Для отдельного E2E задайте `check.url` в копии YAML. Остановка — Ctrl+C.
Логи, веса, базы и resume-файлы сохраняются в `.local-data/` и не коммитятся.
