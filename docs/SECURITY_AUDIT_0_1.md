# Security self-audit: Модули 0–1

**Дата:** 2026-12-08. **Область:** `app/`, `alembic/`, `docker/`,
`docker-compose.yml`.

> Это **самопроверка** по чек-листу
> `PLAYBOOK_V7/08_MODULE_6_SECURITY_AUDITOR.md`, выполненная той же моделью,
> которая писала код. Она полезна как список известных дефектов, но не заменяет
> независимый аудит второй моделью (по протоколу — DeepSeek Pro). Перед началом
> Модуля 2 прогнать промпт аудитора отдельно.

## Вердикт: APPROVED (с оговоркой про независимый аудит)

- Открытых CRITICAL: **0**.
- Открытых HIGH: **0**.
- Исправлено в этой самопроверке: **10** дефектов (3 CRITICAL, 6 HIGH, 1 MEDIUM).
- Осталось MEDIUM/риски: **5** (перечислены ниже, не блокируют Модуль 2).

## Сводка

| Параметр | Значение |
|----------|----------|
| Модули | 0 (Bootstrap & Auth), 1 (DB & Infra) |
| Исходных файлов | 29 |
| Тестов | 70 (59 unit + 11 integration) |
| `ruff check` / `format` | чисто |
| `mypy app` | чисто |
| PostgreSQL 16.2 + pgvector 0.6.2 | реальные тесты через `pgserver` |
| Docker Compose | `config` валиден; запуск не проверялся (нет демона) |

## Исправленные дефекты

| Уровень | Файл | Суть | Исправление |
|---------|------|------|-------------|
| CRITICAL | `alembic/versions/0001_initial.py`, `app/db/models/business.py` | `idempotency_key` был уникален глобально: ключ одного тенанта мог заблокировать операцию другого | `UNIQUE (tenant_id, idempotency_key)`, `ON CONFLICT` по паре |
| CRITICAL | `app/db/repositories/business_repo.py` | Возврат создавался без проверки платежа: чужой платёж, чужая валюта, сумма больше платежа | Платёж ищется по `tenant_id`+`user_id` с `FOR UPDATE`; проверяются статус, валюта и сумма всех одобренных возвратов |
| CRITICAL | `alembic/versions/0001_initial.py`, `app/db/models/chunk.py` | Не было уникального индекса `(document_id, content_hash)`, `ON CONFLICT` из спеки ingestion невозможен; повторная доставка дублировала чанки | Уникальный индекс `uq_chunks_document_content_hash`; вставка `ON CONFLICT DO NOTHING` |
| HIGH | `app/db/repositories/chunk_repo.py` | `get_chunks_by_hashes` не фильтровал `tenant_id` и не совпадал с контрактом `(tenant_id, hashes, embed_model)` | Явный фильтр тенанта, сигнатура по спеке |
| HIGH | `app/db/repositories/document_repo.py` | Гонка `next_version`: два воркера получали одну версию | `pg_advisory_xact_lock(hashtext(group_id))` |
| HIGH | `app/core/config.py` | `quote_plus` кодировал пробел как `+`, что в userinfo URL не декодируется в пробел | `quote(..., safe="")` |
| HIGH | `docker-compose.yml`, `.env.example` | URL БД собирался интерполяцией без кодирования, а `.env.example` подставлял `localhost` внутрь контейнера | Compose больше не задаёт `DATABASE_URL`; URL строится из `POSTGRES_*` в коде |
| HIGH | `docker/postgres/init/01-create-app-role.sh` | Пароль подставлялся в SQL конкатенацией: кавычка ломала скрипт | `psql -v` + `format('%I', '%L')` |
| HIGH | `app/core/redis.py` | При неудачном `ping` клиент оставался полуоткрытым и не переподключался | `aclose()` перед пробросом ошибки |
| MEDIUM | `app/core/errors.py` | Ошибки валидации возвращали `input` — потенциальные PII в ответе | В ответе только `loc`, `msg`, `type` |

Дополнительно: в `upsert_chunks_blue_green` добавлена проверка
`document_id`/`tenant_id`/`version`/`embed_dim` каждого чанка и сверка версии
документа; в production-валидатор добавлены проверки длины `JWT_SECRET`,
различия runtime/owner ролей, дефолтных паролей БД и `GEMINI_API_KEY`; удалён
`pass` в парсере `X-Trace-ID`; коды HTTP-ошибок маппятся точнее.

## Остаточные риски (MEDIUM, не блокируют Модуль 2)

| Риск | Почему пока приемлемо | Когда закрыть |
|------|----------------------|---------------|
| JWT без `iss`/`aud` и без списка отзыва | Токены выпускает внешний IdP; в dev — только тестовый эндпоинт | Перед production-деплоем |
| `get_db` живёт в одной транзакции на запрос | Для коротких запросов это плюс; для SSE сессия закроется после ответа | Модуль 3: отдельная сессия/скоуп для стриминга |
| HNSW-индекс частичный, фильтры tenant/ACL применяются после выбора кандидатов | При малых объёмах recall высокий; `iterative_scan` требует pgvector ≥ 0.8 | Модуль 5 при нагрузочном тесте |
| `docker compose up` не запускался | Демона Docker нет на машине; `config` валиден, миграции проверены на реальном PostgreSQL | Первый запуск на машине с Docker |
| Нет отдельного ACL на чтение `audit_logs` | Аудит tenant-изолирован; роли чтения — продуктовое требование | Модуль 5/6 |

## Что проверено и в порядке

- Zero-stub: `TODO`, `FIXME`, `NotImplementedError`, `pass`, `...` отсутствуют.
- `tenant_id`, `user_id`, `roles` — только из подписанного JWT; истёкший/битый
  токен → 401; роли без значения → 401; `tenant_id` из query/body игнорируется.
- RLS `ENABLE + FORCE` на 10 таблицах; приложение ходит под `rag_app`
  (не владелец); без tenant-контекста — 0 строк; вставка чужого тенанта падает.
- ACL и `is_active` фильтруются до `<=>` и `ts_rank_cd`; admin-чанк не виден
  роли `support`.
- Blue/Green: активна ровно одна версия; повторная доставка не дублирует чанки.
- `audit_logs`: `UPDATE`/`DELETE` отбиваются триггером, `TRUNCATE` отозван.
- Деньги: `NUMERIC(12,2)`/`Decimal`; повтор с тем же ключом не создаёт вторую
  запись; чужая валюта/платёж/превышение суммы отклоняются.
- Ошибки — единый конверт `{error:{code,message,trace_id,details}}`; 500 не
  раскрывает внутренние детали; в логах нет тел запросов и PII.
- Секретов в репозитории нет: только `.env.example` с заглушками; `.env` в
  `.gitignore`; в production дефолтные значения запрещены валидатором.
- Миграции: `upgrade head` → `downgrade -1` → `upgrade head` на отдельной БД.

## Неприменимо к Модулям 0–1 (проверить в своих модулях)

Кэш (`acl_hash`+`kb_version`), порог честности 0.35, HITL/`interrupt()`,
PII-маскировка, `XACK`/`XAUTOCLAIM`, квоты, prompt injection — этих компонентов
ещё нет. Они обязательны к проверке в Модулях 2–6 и не считаются «закрытыми».

## Условие повторной проверки

1. Независимый аудит второй моделью по промпту из
   `08_MODULE_6_SECURITY_AUDITOR.md` (файлы `app/`, `alembic/`, тесты).
2. Ручной `docker compose up -d` на машине с Docker и `alembic upgrade head`.
3. После Модуля 2 — отдельный аудит ingestion (идемпотентность, DLQ, `XAUTOCLAIM`,
   `kb_version` строго после commit).
