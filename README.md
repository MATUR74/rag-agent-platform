# RAG + AI-Agent Platform (v7 reference architecture)

Корпоративная система «RAG + AI-Агент»: мультитенантность и ACL, загрузка
документов, гибридный поиск, ответы со ссылками, PII-маскировка, HITL для
опасных операций, наблюдаемость.

## Статус

| Модуль | Статус |
|--------|--------|
| 0. Bootstrap & Auth | ✅ |
| 1. DB & Infra | ✅ |
| 2. Ingestion | ✅ |
| 3. RAG /ask | ✅ |
| 4. Agent / HITL | ✅ |
| 5. LLMOps & QA | ✅ |
| 6. Security audit | ✅ 2 HIGH исправлены, 3 риска приняты |

Подробности: [`docs/MODULE_0_1_REPORT.md`](docs/MODULE_0_1_REPORT.md),
[`docs/MODULE_2_REPORT.md`](docs/MODULE_2_REPORT.md),
[`docs/MODULE_3_REPORT.md`](docs/MODULE_3_REPORT.md),
[`docs/MODULE_4_REPORT.md`](docs/MODULE_4_REPORT.md),
[`docs/MODULE_5_REPORT.md`](docs/MODULE_5_REPORT.md).
Объяснение простым языком: [`docs/PROSTO_MODUL_0_1.md`](docs/PROSTO_MODUL_0_1.md),
[`docs/PROSTO_MODUL_2.md`](docs/PROSTO_MODUL_2.md),
[`docs/PROSTO_MODUL_3.md`](docs/PROSTO_MODUL_3.md),
[`docs/PROSTO_MODUL_4.md`](docs/PROSTO_MODUL_4.md),
[`docs/PROSTO_MODUL_5.md`](docs/PROSTO_MODUL_5.md).

## Быстрый старт (Docker)

Нужен запущенный Docker Desktop.

```powershell
Copy-Item .env.example .env
docker compose up -d db redis s3
python -m alembic upgrade head
python scripts/run_dev.py
```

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

### Демо-токен (только dev)

```powershell
$body = '{"tenant_id":"11111111-1111-1111-1111-111111111111","user_id":"22222222-2222-2222-2222-222222222222","roles":["support"]}'
curl.exe -s -X POST http://127.0.0.1:8000/api/v1/auth/dev-token `
  -H "Content-Type: application/json" `
  -H "X-Dev-Auth-Key: dev-only-key-change-me" `
  -d $body
```

Полученный `access_token` передаётся как `Authorization: Bearer <token>` в
`/api/v1/auth/me`. В production эндпоинт отключён.

### Загрузка документа

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/documents `
  -H "Authorization: Bearer <token>" `
  -F "file=@policy.txt" `
  -F "acl=all" -F "acl=support"
```

Ответ `202` означает: файл сохранён, строка в БД закоммичена, событие в
очереди. Дальше работает воркер (нужен реальный `GEMINI_API_KEY`):

```powershell
python -m app.workers.ingestion_worker
```

## Тесты

```powershell
python -m pytest
```

- **187 passed, 1 skipped.** Юнит-тесты не требуют инфраструктуры.
- Интеграционные тесты БД поднимают PostgreSQL 16 + pgvector через `pgserver`.
- Тесты ingestion и `/ask` используют реальный Redis (compose); без него они
  пропускаются.
- Живой S3-roundtrip включается флагом:
  `$env:S3_INTEGRATION='1'; python -m pytest tests/integration/test_storage_s3.py`.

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
- `/ask`: порог честности 0.35 по вероятности; ниже порога — фиксированный отказ
  **без вызова LLM**. Кэш изолирован по `tenant_id`, `acl_hash` и `kb_version`.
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
- Golden Set и отчёт метрик готовы; release gate — дашборд до стабилизации.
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

## Документация

- [`docs/adr/`](docs/adr/) — почему приняты ключевые решения.
- [`docs/MODULE_0_1_REPORT.md`](docs/MODULE_0_1_REPORT.md) — Модули 0–1.
- [`docs/MODULE_2_REPORT.md`](docs/MODULE_2_REPORT.md) — ingestion.
- [`docs/MODULE_3_REPORT.md`](docs/MODULE_3_REPORT.md) — RAG `/ask`.
- [`docs/MODULE_4_REPORT.md`](docs/MODULE_4_REPORT.md) — агент и HITL.
- [`docs/MODULE_5_REPORT.md`](docs/MODULE_5_REPORT.md) — LLMOps/QA.
- [`docs/SECURITY_AUDIT_0_1.md`](docs/SECURITY_AUDIT_0_1.md) — самопроверка по
  чек-листу аудитора.
- [`docs/AUDIT_BRIEF.md`](docs/AUDIT_BRIEF.md) — бриф и формат независимого
  аудита модулей 0–5.
- [`docs/AUDIT_MODULES_0_5.md`](docs/AUDIT_MODULES_0_5.md) — отчёт независимого
  аудитора (2 HIGH, 4 MEDIUM, 1 LOW).
- [`docs/AUDIT_RESULT_MODULES_0_5.md`](docs/AUDIT_RESULT_MODULES_0_5.md) — что
  исправлено, чем подтверждено и какие риски приняты.
