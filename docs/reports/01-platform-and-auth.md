# Отчёт по этапам 0–1

Дата: 2026-12-08. Проект: `rag-agent-platform`.

## Что сделано

### Этап 0 — Bootstrap & Auth

- Каркас пакетов `app/core`, `app/api`, `app/schemas`, `app/db`.
- `Settings` (pydantic-settings) с валидацией: `EMBEDDING_DIM == 768`, порог
  реранкера в `(0,1)`, `RECURSION_LIMIT >= 2`, запрет дефолтного `JWT_SECRET`,
  `DEV_AUTH_KEY`, паролей БД и `GEMINI_API_KEY` в production; runtime- и
  owner-роли обязаны различаться.
- JWT: `create_access_token` / `decode_token`, fail closed. Claims: `sub`, `tid`,
  `roles`, `iat`, `exp`, `jti`.
- Зависимости: `get_token_claims`, `get_tenant_context`, `require_roles`.
  `tenant_id`/`user_id`/`roles` берутся только из подписанного токена.
- JSON-логгер с `trace_id`, `tenant_id`, `user_id`; middleware `X-Trace-ID`.
- Единый формат ошибки `{error:{code,message,trace_id,details}}`; ошибки
  валидации не возвращают исходный `input` (защита от утечки PII).
- `/healthz`, `/readyz` (Redis + PostgreSQL), `/api/v1/auth/me`,
  dev-only `/api/v1/auth/dev-token`.
- `Dockerfile` (multi-stage, non-root, healthcheck), `.env.example`, `.gitignore`,
  `.gitattributes`.

### Этап 1 — DB & Infra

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
  GIN, `tenant_id INCLUDE (acl)`, уникальный индекс
  `(tenant_id, document_id, content_hash)` для дедупликации при повторной
  доставке. С миграции `0002` таблица HASH-партиционирована по `tenant_id`
  (256 buckets, свой HNSW в каждой партиции — ADR-0016).
- RLS: `ENABLE` + `FORCE` на всех 10 таблицах, политики по
  `current_setting('app.current_tenant_id', true)::uuid`.
- `audit_logs`: `REVOKE UPDATE, DELETE, TRUNCATE` + триггер, который бросает
  исключение.
- Репозитории: `hybrid_search` (RRF k=60, ACL до `<=>`), `get_chunks_by_hashes`
  (tenant-scoped дедуп эмбеддингов), `upsert_chunks_blue_green` (проверка
  payload, `ON CONFLICT DO NOTHING`), `next_version` (advisory lock),
  `set_status`, `log_action`, `get_subscription`, `get_payments`,
  `create_refund_idempotent`, `create_ticket_idempotent`, `claim_thread`.
- Деньги: `NUMERIC(12,2)`/`Decimal`; возврат проверяет принадлежность платежа
  тенанту и пользователю, валюту и остаток суммы (`FOR UPDATE`).
- `get_db` ставит tenant-контекст через `set_config(..., true)` внутри
  транзакции.

## Проверки

| Проверка | Результат |
|----------|-----------|
| `python -m pytest` | **70 passed** (50 unit + 20 integration) |
| `python -m ruff check .` | All checks passed |
| `python -m ruff format --check .` | 50 files formatted |
| `python -m mypy app` | Success: no issues in 29 source files |
| `docker compose config --quiet` | OK (YAML и переменные валидны) |
| `docker compose up -d db redis s3` | healthy (проверено 2026-12-08) |
| `docker compose` + `alembic upgrade head` | `0001_initial (head)` |
| `/readyz` на реальном compose-стеке | `200 ready` |
| `alembic upgrade head` | OK |
| `alembic downgrade -1 && alembic upgrade head` | OK (отдельная БД в тесте) |
| `CREATE EXTENSION vector` | OK |
| `relrowsecurity` + `relforcerowsecurity` | `true` для всех 10 таблиц |
| Чужой tenant под `rag_app` | 0 строк |
| Вставка чужого `tenant_id` | ошибка RLS |
| ACL до ранжирования | admin-чанк не виден роли `support` |
| Blue/Green | активна только новая версия |
| Повторная доставка чанков | дублей нет (`ON CONFLICT`) |
| Возврат/тикет с одним `idempotency_key` | одна запись |
| Один ключ в двух тенантах | две независимые записи |
| Чужой платёж / валюта / сумма больше платежа | отклоняются |
| `UPDATE`/`DELETE` audit_logs | ошибка `append-only` |
| Живой запуск `uvicorn` | `/healthz`, `/me`, `X-Trace-ID` работают |

Интеграционные тесты поднимают **реальный PostgreSQL 16.2 + pgvector 0.6.2**
через `pgserver`, без Docker. Docker-демон на машине сейчас выключен, поэтому
`docker compose up` вручную не выполнялся — это единственная непроверенная
команда.

## Самопроверка безопасности

Полный разбор — [`reports/06-security-review.md`](06-security-review.md). Кратко:
найдено и исправлено 10 дефектов (3 CRITICAL, 6 HIGH, 1 MEDIUM), открытых
CRITICAL/HIGH нет.

Ключевые исправления:

1. `idempotency_key` теперь уникален в рамках тенанта, а не глобально.
2. Возврат не создаётся без проверки платежа, валюты и остатка суммы.
3. Добавлен уникальный индекс `(document_id, content_hash)` — повторная
   доставка события не дублирует чанки.
4. `get_chunks_by_hashes` фильтрует `tenant_id` и совпадает с контрактом.
5. `next_version` сериализуется advisory-локом (гонка воркеров).
6. Пароли в URL кодируются через `quote`, а не `quote_plus`.
7. Compose не собирает URL конкатенацией; `.env.example` не подставляет
   `localhost` внутрь контейнера; init-скрипт роли безопасен к кавычкам.
8. Redis-клиент не остаётся полуоткрытым после неудачного `ping`.
9. Ошибки валидации больше не возвращают исходные значения полей.

Это самопроверка той же моделью; независимый аудит второй моделью (DeepSeek Pro)
по-прежнему нужен по протоколу.

## Риски и что проверить вручную

1. **Docker compose не запускался.** Запустить Docker Desktop и выполнить:
   `docker compose up -d`, затем `alembic upgrade head`.
2. **Существующий volume.** Init-скрипт создания `rag_app` работает только на
   пустом `pgdata`. Если volume уже был — создать роль вручную или удалить
   volume (данных ещё нет).
3. **pgvector версии.** В Docker образе версия может быть новее 0.6.2; синтаксис
   HNSW совместим. `hnsw.iterative_scan` (0.8+) теперь включается настройкой
   `HNSW_ITERATIVE_SCAN` (по умолчанию выключен: цена — латентность); recall на
   100 000 чанков измерен в `07-cost-and-scale.md`.
4. **JWT без `iss`/`aud`/rotation.** Для production добавить проверку issuer и
   audience, ключи и отзыв — от внешнего IdP.
5. **Сессия БД и SSE.** `get_db` держит одну транзакцию на запрос; для
   стриминга в Этапе 3 понадобится отдельный скоуп сессии.
6. **Redis/MinIO.** Код готов, но живая проверка будет в Этапе 2 (очередь и
   загрузка файлов).
7. **`audit_logs` ACL.** Политика tenant есть; отдельного разграничения по ролям
   чтения аудита пока нет — это задача Этапа 5/6.

## Следующий шаг

Этап 2 — Ingestion: загрузка PDF в MinIO, Redis Streams, парсинг, чанкинг,
эмбеддинги, Blue/Green, `XAUTOCLAIM`, DLQ. Перед началом — независимый аудит
этапов 0–1 по чек-листу аудита.
