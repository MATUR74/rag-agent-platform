# RAG + AI-Agent Platform (v7 reference architecture)

Корпоративная система «RAG + AI-Агент»: мультитенантность и ACL, загрузка
документов, гибридный поиск, ответы со ссылками, PII-маскировка, HITL для
опасных операций, наблюдаемость.

## Статус

| Модуль | Статус |
|--------|--------|
| 0. Bootstrap & Auth | ✅ |
| 1. DB & Infra | ✅ |
| 2. Ingestion | ⏳ следующий |
| 3. RAG /ask | ⏳ |
| 4. Agent / HITL | ⏳ |
| 5. LLMOps & QA | ⏳ |

Подробности: [`docs/MODULE_0_1_REPORT.md`](docs/MODULE_0_1_REPORT.md).

## Быстрый старт (Docker)

Нужен запущенный Docker Desktop.

```powershell
Copy-Item .env.example .env
docker compose up -d db redis minio minio-init
python -m alembic upgrade head
python -m uvicorn app.main:app --reload
```

Проверка:

```powershell
curl.exe http://localhost:8000/healthz
curl.exe http://localhost:8000/readyz
```

`/readyz` вернёт `503`, пока не подняты PostgreSQL и Redis. Это нормально.

### Демо-токен (только dev)

```powershell
$body = '{"tenant_id":"11111111-1111-1111-1111-111111111111","user_id":"22222222-2222-2222-2222-222222222222","roles":["support"]}'
curl.exe -s -X POST http://localhost:8000/api/v1/auth/dev-token `
  -H "Content-Type: application/json" `
  -H "X-Dev-Auth-Key: dev-only-key-change-me" `
  -d $body
```

Полученный `access_token` передаётся как `Authorization: Bearer <token>` в
`/api/v1/auth/me`. В production эндпоинт отключён.

## Тесты (Docker не нужен)

```powershell
python -m pytest -q
```

Юнит-тесты не требуют БД. Интеграционные тесты сами поднимают PostgreSQL 16 +
pgvector через `pgserver` (пакет из `dev`-зависимостей) и проверяют миграцию,
RLS, ACL, Blue/Green, идемпотентность и append-only аудит.

```powershell
python -m ruff check .
python -m ruff format --check .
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
- Повторная доставка ingestion не дублирует чанки: уникальный индекс
  `(document_id, content_hash)`.
- `X-Trace-ID` на каждом запросе и в JSON-логах.
- Единый формат ошибки: `{"error":{"code","message","trace_id","details"}}`.

## Структура

```text
app/
  api/            HTTP-роутинг, JWT-зависимости
  core/           конфиг, безопасность, логи, middleware, Redis
  db/             модели, сессии, репозитории
  schemas/        contracts.py — единый источник DTO
alembic/          миграции
docker/           init-скрипты Postgres
docs/             ADR и отчёты
tests/            unit + integration (pgserver)
```

## Документация

- [`docs/adr/`](docs/adr/) — почему приняты ключевые решения.
- [`docs/MODULE_0_1_REPORT.md`](docs/MODULE_0_1_REPORT.md) — что проверено и
  какие остались риски.
- [`docs/SECURITY_AUDIT_0_1.md`](docs/SECURITY_AUDIT_0_1.md) — самопроверка по
  чек-листу аудитора и список исправленных дефектов.
