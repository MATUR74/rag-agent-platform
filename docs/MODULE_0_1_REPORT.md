# Отчёт по Модулям 0–1

Дата: 2026-12-08. Проект: `D:\AI\rag-agent-platform`.

## Что сделано

### Модуль 0 — Bootstrap & Auth

- Каркас пакетов `app/core`, `app/api`, `app/schemas`, `app/db`.
- `Settings` (pydantic-settings) с валидацией: `EMBEDDING_DIM == 768`, порог
  реранкера в `(0,1)`, `RECURSION_LIMIT >= 2`, запрет дефолтного `JWT_SECRET` и
  `DEV_AUTH_KEY` в production.
- JWT: `create_access_token` / `decode_token`, fail closed. Claims: `sub`, `tid`,
  `roles`, `iat`, `exp`, `jti`.
- Зависимости: `get_token_claims`, `get_tenant_context`, `require_roles`.
  `tenant_id`/`user_id`/`roles` берутся только из подписанного токена.
- JSON-логгер с `trace_id`, `tenant_id`, `user_id`; middleware `X-Trace-ID`.
- Единый формат ошибки `{error:{code,message,trace_id,details}}`.
- `/healthz`, `/readyz` (Redis + PostgreSQL), `/api/v1/auth/me`,
  dev-only `/api/v1/auth/dev-token`.
- `Dockerfile` (multi-stage, non-root, healthcheck), `.env.example`, `.gitignore`.

### Модуль 1 — DB & Infra

- `docker-compose.yml`: `pgvector/pgvector:pg16`, `redis:7-alpine`, MinIO +
  `minio-init`, сеть `ragnet`, healthcheck, volume, профиль `app`.
- Две роли: `rag_owner` (DDL) и `rag_app` (runtime, не владелец).
- Alembic-миграция `0001_initial`: 10 таблиц, индексы, RLS, append-only аудит,
  гранты.
- Таблицы: `tenants`, `users`, `documents`, `chunks`, `audit_logs`,
  `subscriptions`, `payments`, `refunds`, `support_tickets`, `thread_owners`.
- `documents`: `UNIQUE(document_group_id, version)`, CHECK версии, непустого ACL,
  допустимого статуса.
- `chunks`: `vector(768)`, generated `tsv` (`russian`), частичный HNSW, частичный
  GIN, `tenant_id INCLUDE (acl)`.
- RLS: `ENABLE` + `FORCE` на всех 10 таблицах, политики по
  `current_setting('app.current_tenant_id', true)::uuid`.
- `audit_logs`: `REVOKE UPDATE, DELETE, TRUNCATE` + триггер, который бросает
  исключение.
- Репозитории: `hybrid_search` (RRF k=60, ACL до `<=>`), `get_chunks_by_hashes`,
  `upsert_chunks_blue_green`, `next_version`, `set_status`, `log_action`,
  `get_subscription`, `get_payments`, `create_refund_idempotent`,
  `create_ticket_idempotent`, `claim_thread`.
- `get_db` ставит tenant-контекст через `set_config(..., true)` внутри
  транзакции.

## Проверки

| Проверка | Результат |
|----------|-----------|
| `python -m pytest -q` | **55 passed** (44 unit + 11 integration) |
| `python -m ruff check .` | All checks passed |
| `python -m ruff format --check .` | 50 files formatted |
| `python -m mypy app` | Success: no issues in 29 source files |
| `docker compose config --quiet` | OK (YAML и переменные валидны) |
| `alembic upgrade head` | OK |
| `alembic downgrade -1 && alembic upgrade head` | OK (отдельная БД в тесте) |
| `CREATE EXTENSION vector` | OK |
| `relrowsecurity` + `relforcerowsecurity` | `true` для всех 10 таблиц |
| Чужой tenant под `rag_app` | 0 строк |
| Вставка чужого `tenant_id` | ошибка RLS |
| ACL до ранжирования | admin-чанк не виден роли `support` |
| Blue/Green | активна только новая версия |
| Возврат/тикет с одним `idempotency_key` | одна запись |
| `UPDATE`/`DELETE` audit_logs | ошибка `append-only` |

Интеграционные тесты поднимают **реальный PostgreSQL 16.2 + pgvector 0.6.2**
через `pgserver`, без Docker. Docker-демон на машине сейчас выключен, поэтому
`docker compose up` вручную не выполнялся — это единственная непроверенная
команда.

## Риски и что проверить вручную

1. **Docker compose не запускался.** Запустить Docker Desktop и выполнить:
   `docker compose up -d`, затем `alembic upgrade head`.
2. **Существующий volume.** Init-скрипт создания `rag_app` работает только на
   пустом `pgdata`. Если volume уже был — создать роль вручную или удалить
   volume (данных ещё нет).
3. **pgvector версии.** В Docker образе версия может быть новее 0.6.2; синтаксис
   HNSW совместим. `hnsw.iterative_scan` (0.8+) пока не используется.
4. **JWT без `iss`/`aud`/rotation.** Для production добавить проверку issuer и
   audience, ключи — от внешнего IdP.
5. **Redis/MinIO.** Код готов, но живая проверка будет в Модуле 2 (очередь и
   загрузка файлов).
6. **`audit_logs` ACL.** Политика tenant есть; отдельного разграничения по ролям
   чтения аудита пока нет — это задача Модуля 5/6.

## Следующий шаг

Модуль 2 — Ingestion: загрузка PDF в MinIO, Redis Streams, парсинг, чанкинг,
эмбеддинги, Blue/Green, `XAUTOCLAIM`, DLQ. Перед началом прогнать
`08_MODULE_6_SECURITY_AUDITOR.md` по Модулям 0–1.
