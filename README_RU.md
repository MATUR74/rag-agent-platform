[English](README.md) | **Русский**

# RAG + AI-Agent Platform

[![tests](https://github.com/MATUR74/rag-agent-platform/actions/workflows/tests.yml/badge.svg)](https://github.com/MATUR74/rag-agent-platform/actions/workflows/tests.yml)

Корпоративная система «RAG + AI-Агент»: мультитенантность и ACL, загрузка
документов, гибридный поиск, ответы со ссылками, PII-маскировка, HITL для
опасных операций, наблюдаемость.

[Страница с доказательствами](https://matur74.github.io/rag-agent-platform/) —
измеренные числа, архитектура на одном листе и провалы, которые ещё открыты.

## Статус

| Этап | Статус |
|--------|--------|
| 0. Bootstrap & Auth | ✅ |
| 1. DB & Infra | ✅ |
| 2. Ingestion | ✅ |
| 3. RAG /ask | ✅ |
| 4. Agent / HITL | ✅ |
| 5. LLMOps & QA | ✅ |
| 6. Security audit | ✅ 2 HIGH исправлены, 3 риска приняты |

Подробности: [`docs/reports/01-platform-and-auth.md`](docs/reports/01-platform-and-auth.md),
[`docs/reports/02-ingestion.md`](docs/reports/02-ingestion.md),
[`docs/reports/03-rag-ask.md`](docs/reports/03-rag-ask.md),
[`docs/reports/04-agent-and-hitl.md`](docs/reports/04-agent-and-hitl.md),
[`docs/reports/05-llmops-and-evals.md`](docs/reports/05-llmops-and-evals.md),
[`docs/reports/07-cost-and-scale.md`](docs/reports/07-cost-and-scale.md).
Объяснение простым языком: [`docs/reports/plain-platform-and-auth.md`](docs/reports/plain-platform-and-auth.md),
[`docs/reports/plain-ingestion.md`](docs/reports/plain-ingestion.md),
[`docs/reports/plain-rag-ask.md`](docs/reports/plain-rag-ask.md),
[`docs/reports/plain-agent.md`](docs/reports/plain-agent.md),
[`docs/reports/plain-llmops.md`](docs/reports/plain-llmops.md).

## Как это собрано

Требования, схема данных, контракты API, критерии приёмки и правила безопасности — мои.
Код написан AI-агентом под моим управлением: каждый модуль я прочитал и принял.
Тесты генерировались вместе с кодом, а потом просматривались мной — я отношусь к набору
тестов как к аргументу, который надо проверить, а не как к доказательству.

## Демо-стенд «Вектор-Снаб»

Чтобы проверить систему без реальной компании, в репозитории есть вымышленный
оптовый поставщик оборудования: 12 документов, роли `support` / `sales` /
`finance`, 25 вопросов с разметкой и вторая версия политики возврата.

Результат приёмки: **25/25** — 9 фактов, 5 ловушек, 4 вопроса без ответа,
4 проверки ACL, 3 проверки версий; **0 утечек** запрещённых документов.
Отчёт и сырые ответы: [`evals/demo_report.md`](evals/demo_report.md),
[`evals/demo_questions.jsonl`](evals/demo_questions.jsonl).

### Как выглядит ответ

Реальный ответ работающего стенда, роль `support` — модель отвечает только по
найденным фрагментам и ссылается на них:

> Подписанные договоры хранятся в системе электронного документооборота не
> менее пяти лет; оригиналы — в юридическом отделе [1].

Цитата: «Договорной регламент», стр. 1.

Тот же эндпоинт на вопросе, которого нет в корпусе: вызова модели нет, цитат
нет, фиксированный отказ:

> В базе знаний нет информации по этому вопросу

![OpenAPI](docs/screenshots/api-docs.png)

Стенд отдаёт OpenAPI 3.1: `/ask`, `/agent`, `/documents` за JWT, health-проверки
отдельно от liveness. Скриншот снят с `/docs`.

После быстрого старта стенд воспроизводится так:

```powershell
python scripts/build_demo_corpus.py
python scripts/load_demo_corpus.py --reset
python scripts/run_demo_eval.py --phase before
python scripts/load_demo_corpus.py --v2
python scripts/run_demo_eval.py --phase after
```

Демо использует локальные эмбеддинги и ONNX-реранкер, поэтому не требует
внешнего embedding-провайдера. Генерация идёт через OpenAI-compatible
адаптер: подойдёт любой провайдер с `chat/completions`, ключ остаётся в `.env`.

Проверки репозитория: `ruff check` — чисто, `mypy app` — 58 файлов, полный
локальный `pytest` — **253 passed, 1 skipped**. CI гоняет lint, типы и 204
unit/security тестов; интеграционные тесты с PostgreSQL и Redis запускаются
локально.

## Быстрый старт (Docker)

Нужны Python 3.12, Docker Desktop и свободные порты `8000`, `5432`, `6379`, `9000`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[all]"
```

`all` ставит и тяжёлые ML-зависимости. Для более лёгкого набора:
`pip install -e ".[dev,local-embeddings,agent,observability]"` плюс
`pip install pymupdf python-docx` для парсинга PDF/DOCX.

Нужен запущенный Docker Desktop. Все команды выполняются **из корня проекта**
(из корня склонированного репозитория, например `cd rag-agent-platform`): `docker compose` ищет `docker-compose.yml`,
`alembic` — `alembic.ini`, а `scripts/run_dev.py` использует относительные пути.

```powershell
cd rag-agent-platform
Copy-Item .env.example .env      # только если .env ещё нет
docker compose up -d db redis s3
python -m alembic upgrade head
python scripts/run_dev.py
```

Про `.env`: это обычный файл в корне проекта, рядом с `README.md`. `.env.example` —
шаблон, он лежит в git; `.env` — твоя копия с настройками, в git не попадает.
Если `.env` уже существует, шаг `Copy-Item` **пропускается**: иначе рабочие
настройки перезапишутся шаблоном.

`scripts/run_dev.py` использует Selector event loop на Windows: только так
`psycopg` и Postgres-checkpointer LangGraph работают локально. Обычный
`python -m uvicorn app.main:app` тоже запустится, но на Windows откатится на
`MemorySaver` (HITL-состояние не переживёт рестарт).

Локальный S3 — это LocalStack (MinIO больше не публикует образы на Docker Hub).
Код работает с любым S3: в production достаточно поменять `S3_ENDPOINT`.
Порт хоста оставлен `9000`, чтобы конфигурация не менялась.

Проверка:

```powershell
curl.exe http://127.0.0.1:8000/healthz
curl.exe http://127.0.0.1:8000/readyz
```

`/readyz` вернёт `503`, пока не подняты PostgreSQL и Redis.

### Остановка и повторный запуск

| Команда | Что делает | Данные |
|---------|-----------|--------|
| `Ctrl+C` в окне приложения | останавливает API | сохраняются |
| `docker compose stop` | останавливает контейнеры | остаются в volume |
| `docker compose down` | удаляет контейнеры | остаются в volume |
| `docker compose down -v` | удаляет контейнеры и volume | **стираются** |

После выключения или перезагрузки машины достаточно повторить три шага:

```powershell
cd rag-agent-platform
docker compose up -d db redis s3
python -m alembic upgrade head
python scripts/run_dev.py
```

`alembic upgrade head` безопасно запускать сколько угодно раз: если схема уже
актуальна, он ничего не меняет. Загруженные документы, очередь и состояние
агента лежат в volume и переживают перезагрузку.

### Демо-токен (только dev)

Эндпоинт работает, только если `APP_ENV=dev` (или `test`) и в `.env` задан
`DEV_AUTH_KEY`. В production он отключён.

`tenant_id` и `user_id` должны **существовать в базе**: `documents.tenant_id`
ссылается на `tenants.id`, иначе загрузка упадёт на внешнем ключе. Взять реальные:

```powershell
docker compose exec -T db psql -U rag_owner -d rag -c "select t.id as tenant_id, u.id as user_id, u.email from tenants t join users u on u.tenant_id = t.id;"
```

Если ты переопределял `POSTGRES_DB` / `POSTGRES_OWNER` в `.env`, подставь свои
значения базы и роли.

Затем выпустить токен:

```powershell
$body = @{
    tenant_id = "<tenant_id из запроса выше>"
    user_id   = "<user_id из запроса выше>"
    roles     = @("support")
} | ConvertTo-Json

$resp = Invoke-RestMethod -Method Post `
    -Uri http://127.0.0.1:8000/api/v1/auth/dev-token `
    -Headers @{ "X-Dev-Auth-Key" = "dev-only-key-change-me" } `
    -ContentType "application/json" `
    -Body $body

$token = $resp.access_token
```

`X-Dev-Auth-Key` должен совпадать с `DEV_AUTH_KEY` из `.env`.

> **Windows PowerShell 5.1:** не передавай JSON в `curl.exe -d $body` — PowerShell
> съедает внутренние кавычки, и сервер вернёт `VALIDATION_ERROR` / `JSON decode
> error`. Используй `Invoke-RestMethod`, как показано выше (так проверено).
> В PowerShell 7 поведение другое, там `curl.exe` работает.

Полученный `access_token` передаётся как `Authorization: Bearer <token>`.
Проверить, что токен живой (TTL — 1 час):

```powershell
curl.exe -s http://127.0.0.1:8000/api/v1/auth/me -H "Authorization: Bearer $token"
```

### Загрузка документа

```powershell
Set-Content -Path "$env:TEMP\policy.txt" `
  -Value "Политика возврата: деньги возвращаются в течение 14 дней." -Encoding UTF8

curl.exe -s -w " HTTP %{http_code}" -X POST http://127.0.0.1:8000/api/v1/documents `
  -H "Authorization: Bearer $token" `
  -F "file=@$env:TEMP\policy.txt" `
  -F "acl=all" -F "acl=support"
```

Ожидаемый ответ — `202` и JSON с `document_id` и `"status":"queued"`.

`202` означает «принято и поставлено в очередь», а **не** «обработано»: файл
сохранён в S3, строка в БД закоммичена, событие лежит в Redis Streams. Дальше
работает воркер:

```powershell
python -m app.workers.ingestion_worker
```

### Что нужно для полного прогона

`202` — это граница того, что можно проверить без внешних сервисов. Чтобы
документ реально попал в индекс и `/ask` ответил, нужны:

| Компонент | Требование | Что без него |
|-----------|-----------|--------------|
| Эмбеддинги | `EMBEDDING_PROVIDER=local` + `pip install -e ".[local-embeddings]"`, либо `EMBEDDING_PROVIDER=gemini` + `GEMINI_API_KEY` | документ остаётся `queued`, воркер уходит в DLQ после 3 попыток |
| Генерация | `LLM_PROVIDER=openai_compatible` + `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_PRIMARY`, либо `LLM_PROVIDER=gemini` + `GEMINI_API_KEY` | `/ask` не сможет сгенерировать ответ |
| Реранкер | `pip install -e ".[local-embeddings]"` + `RERANKER_PROVIDER=onnx`; модель `BAAI/bge-reranker-v2-m3` (~2 ГБ) скачивается при первом запуске | `/ask` не может посчитать порог честности |
| Трейсы | `pip install -e ".[observability]"` + `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | система работает, спаны no-op |

Провайдеры абстрагированы: Gemini — значение по умолчанию,
`openai_compatible` подходит для DeepSeek и других совместимых API. Ключи
читаются только из `.env`.

Проверка трейсов: `python scripts/check_langfuse.py` отправляет два спана и
печатает ссылку на трейс. Для Langfuse Cloud укажите
`LANGFUSE_HOST=https://cloud.langfuse.com` (EU) или
`https://us.cloud.langfuse.com` (US); для self-hosted — адрес своего сервера.
SDK ставится отдельно: `pip install -e ".[observability]"`.

Один вопрос — один трейс. Корневой span `rag.answer` показывает общую
длительность и итог: `grounded`, `refused`, число чанков и максимальный балл
реранкера. Внутри — этапы `rag.embed`, `rag.search`, `rag.rerank` и
`rag.generate`. Если сработал порог честности, `rag.generate` в трейсе нет, а
в корне стоит `refused=true` — по одному взгляду видно, что модель не
вызывалась.

### Если что-то не работает

| Симптом | Причина и решение |
|---------|-------------------|
| `VALIDATION_ERROR` с `JSON decode error` | PowerShell 5.1 съел кавычки в `curl.exe -d`; используй `Invoke-RestMethod` |
| `{"code":"UNAUTHORIZED"}` | `$token` пустой (dev-token не выдался) или истёк за 1 час |
| ошибка внешнего ключа при загрузке | `tenant_id` из токена отсутствует в `tenants`; возьми реальный ID |
| `/readyz` → `503` | не подняты `db` или `redis`: `docker compose up -d db redis` |
| в логах `checkpointer_unavailable` | запущен обычный `uvicorn`, а не `scripts/run_dev.py` |
| `file not found` от alembic или compose | терминал не в корне проекта: `cd rag-agent-platform` |

## Тесты

```powershell
python -m pytest
```

- **253 passed, 1 skipped** в полном локальном прогоне. Юнит-тесты не требуют инфраструктуры.
- Интеграционные тесты БД поднимают PostgreSQL 16 + pgvector через `pgserver`.
- Тесты ingestion и `/ask` используют реальный Redis (compose); без него они
  пропускаются.
- Живой S3-roundtrip включается флагом:
  `$env:S3_INTEGRATION='1'; python -m pytest tests/integration/test_storage_s3.py`.

### Golden Set

160 размеченных вопросов по демо-корпусу проверяют retrieval, ACL и порог
честности без вызова генеративной модели:

```powershell
python scripts/build_golden_set.py
python scripts/run_golden_eval.py
```

Подробности и состав: [`docs/GOLDEN_SET.md`](docs/GOLDEN_SET.md). Результаты:
[`evals/golden_report.md`](evals/golden_report.md).

Полный прогон на демо-стенде: **157/160** — 119/120 фактов, 7/8 ловушек,
14/15 вопросов без ответа, 12/12 ACL, 5/5 версий; **0 утечек**. Ожидаемый
документ попал в top-5 во всех 140 отвечаемых вопросах, нужный фрагмент текста —
тоже во всех 140. Медиана retrieval+rerank 12.2 с, p95 15.5 с на CPU.

Три промаха описаны, а не спрятаны: пограничный балл реранкера на отвечаемом
вопросе (`sf09`, 0.0323 — чуть ниже порога 0.05), явный промах ранжирования
(`t04`, 0.0132 — нужный документ найден, но балл почти нулевой) и ложный ответ,
который порог не отделяет (`u15`, 0.2722 — см. ADR-0010).

```powershell
python -m ruff check .
python -m ruff format --check .
python -m mypy app
```

## Что уже гарантировано

- `tenant_id`, `user_id`, `roles` — только из подписанного JWT.
- RLS `ENABLE + FORCE` на всех мультитенантных таблицах; приложение ходит под
  ролью `rag_app`, а не владельцем.
- ACL и `is_active` фильтруются **до** векторного расстояния и `ts_rank_cd`.
- `chunks` партиционирован по `tenant_id` (ADR-0016): у каждого bucket свой
  HNSW-граф, поэтому поиск не обходит чужие чанки. Замер до/после —
  `docs/reports/07-cost-and-scale.md`.
- Новая версия документа активируется целиком (Blue/Green), старые чанки
  выключаются в той же транзакции.
- `audit_logs` — append-only на уровне БД.
- Деньги — `Decimal`, возвраты и тикеты идемпотентны в рамках тенанта;
  возврат проверяет платёж, валюту и остаток суммы.
- Загрузка: размер, расширение, сигнатура и ACL проверяются до записи; ключ S3
  строится из UUID; имя файла санитизируется.
- Повторная доставка ingestion не дублирует чанки, а повторный текст не тратит
  эмбеддинги (дедуп по SHA-256).
- Битый документ уходит в DLQ после 3 попыток; зависшие сообщения
  перехватываются `XAUTOCLAIM`.
- `/ask`: порог честности по вероятности; ниже порога — фиксированный отказ
  **без вызова LLM**. Значение измеряется `scripts/calibrate_reranker.py`
  (для ONNX-модели это `0.05`, а не константа `0.35` из методички — см. ADR-0010).
  Кэш изолирован по `tenant_id`, `acl_hash` и `kb_version`.
- PII (телефоны, карты, email) маскируются до отправки в LLM и восстанавливаются
  в потоке; ответы с PII не кэшируются. Карта замен шифруется Fernet и в `/ask`,
  и в `/agent`; без секрета маскер не создаётся вовсе.
- Агент выполняет read-only инструменты сам, а возврат/тикет — только после
  `interrupt()` и подтверждения человека. Карта PII шифруется и хранится в Redis.
- Повторный `approve` не создаёт второй возврат: ключ идемпотентности
  детерминирован от `thread_id` и аргументов.
- Чужой `thread_id` → `403`; `recursion_limit=8` защищает от циклов.
- Чекпоинтер LangGraph работает под runtime-ролью: таблицы создаёт владелец,
  права выдаются явным `GRANT`, суперпользовательского соединения в приложении
  нет.
- Парсер ограничен по числу страниц PDF, распакованному размеру DOCX и объёму
  извлечённого текста; парсинг и чанкинг идут в отдельном потоке и не блокируют
  event loop воркера.
- Rate limit и дневная квота разделены; квота работает через атомарный
  reserve/settle, поэтому гонка «проверили до, списали после» невозможна.
- LLM вызывается через retry/backoff/jitter, fallback-модель и circuit breaker;
  каждая деградация логируется.
- Langfuse-трейсы fail-open и не содержат содержимого документов/PII.
- Golden Set на 160 вопросов: 157/160, 0 утечек; release gate — по-прежнему
  дашборд, потому что 3 промаха известны и один из них (`u15`) — ограничение
  порога, а не регрессия.
- `X-Trace-ID` на каждом запросе и в JSON-логах.
- Единый формат ошибки: `{"error":{"code","message","trace_id","details"}}`.

## Структура

```text
app/
  api/            HTTP-роутинг, JWT-зависимости, загрузка документов
  core/           конфиг, безопасность, логи, middleware, Redis
  db/             модели, сессии, репозитории
  schemas/        contracts.py — единый источник DTO
  services/       RAG, ingestion, agent, quota, PII
  workers/        Redis Streams consumer, retry/DLQ
alembic/          миграции
docker/           init-скрипты Postgres
scripts/          dev-runner (Selector loop на Windows)
docs/             ADR, отчёты и объяснения простым языком
tests/            unit + integration
```

## Схемы системы

Две одностраничные схемы в A4 (векторный PDF — можно печатать и увеличивать):

- [`docs/diagrams/RAG_Platform_Technical.pdf`](docs/diagrams/RAG_Platform_Technical.pdf)
  — техническая архитектура: путь документа, путь вопроса, агент, хранилища.
- [`docs/diagrams/RAG_Platform_Plain.pdf`](docs/diagrams/RAG_Platform_Plain.pdf)
  — та же система простыми словами, без терминов.

Отдельный лист A3 отвечает на другой вопрос — куда ведёт путь и кто отвечает за исход:

- [`docs/diagrams/RAG_Platform_Flow.pdf`](docs/diagrams/RAG_Platform_Flow.pdf) —
  входы, пять шагов, шесть исходов, ответственность и сценарии сбоя;
- [`flow.html`](docs/diagrams/flow.html) / [`flow-en.html`](docs/diagrams/flow-en.html) —
  тот же лист в HTML с переключателем RU/EN.

<a href="docs/diagrams/RAG_Platform_Technical.pdf"><img src="docs/diagrams/preview_technical.png" width="620" alt="Техническая схема"></a>
<a href="docs/diagrams/RAG_Platform_Plain.pdf"><img src="docs/diagrams/preview_plain.png" width="620" alt="Схема простыми словами"></a>

Исходники схем — `.html` рядом с PDF: правятся в любом редакторе и
пересобираются командой `msedge --headless --print-to-pdf`.

## Документация

- [`docs/adr/`](docs/adr/) — почему приняты ключевые решения.
- [`docs/GOLDEN_SET.md`](docs/GOLDEN_SET.md) — состав, результаты и запуск Golden Set на 160 вопросов.
- [`docs/reports/01-platform-and-auth.md`](docs/reports/01-platform-and-auth.md) — Этапы 0–1.
- [`docs/reports/02-ingestion.md`](docs/reports/02-ingestion.md) — ingestion.
- [`docs/reports/03-rag-ask.md`](docs/reports/03-rag-ask.md) — RAG `/ask`.
- [`docs/reports/04-agent-and-hitl.md`](docs/reports/04-agent-and-hitl.md) — агент и HITL.
- [`docs/reports/05-llmops-and-evals.md`](docs/reports/05-llmops-and-evals.md) — LLMOps/QA.
- [`docs/reports/06-security-review.md`](docs/reports/06-security-review.md) — самопроверка по
  чек-листу аудитора.
- [`docs/reports/07-cost-and-scale.md`](docs/reports/07-cost-and-scale.md) — стоимость
  одного ответа и замер поиска на 100 000 чанков с recall.
- [`docs/reports/audit-brief.md`](docs/reports/audit-brief.md) — бриф и формат независимого
  аудита этапов 0–5.
- [`docs/reports/audit-report.md`](docs/reports/audit-report.md) — отчёт независимого
  аудитора (2 HIGH, 4 MEDIUM, 1 LOW).
- [`docs/reports/audit-fixes.md`](docs/reports/audit-fixes.md) — что
  исправлено, чем подтверждено и какие риски приняты.

## Лицензия

MIT. См. [`LICENSE`](LICENSE).

Безопасность: [`SECURITY.md`](SECURITY.md).
