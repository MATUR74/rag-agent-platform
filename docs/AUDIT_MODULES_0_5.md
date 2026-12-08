# Аудит модулей 0–5

**Дата:** 2026-12-08
**Коммит аудита:** `303db4e` (тег `modules-0-5`)
**HEAD на момент прогона:** `32e8547` — HEAD опережает тег на 1 коммит, который
трогает только `README.md` (+2 строки) и добавляет `docs/AUDIT_BRIEF.md`.
Исходный код `app/`, `tests/`, `alembic/`, `docker/`, `scripts/` на HEAD
**побайтово идентичен** `303db4e` (`git diff --stat 303db4e..HEAD` → только
README + AUDIT_BRIEF). Дерево чистое (`git status --short` — пусто).
**Окружение:** Windows, PowerShell, Python 3.12.4.
**Режим:** live repo (статический анализ + локальные тесты на fake-провайдерах;
живые Gemini/Langfuse/reranker и `docker compose` не запускались).
**Длительность:** ~1 сессия.

---

## Вердикт: REJECTED

Открыто **0 CRITICAL** и **2 HIGH** (PII-карта RAG-пути лежит в Redis открытым
текстом; чекпоинтер агента работает под ролью-владельцем/суперпользователем и
хранит сырой контент вне RLS). Оба — точечно исправимые, патчи приложены.

---

## Сводка

| Модуль | Файлов проверено | CRITICAL | HIGH | MEDIUM | LOW |
|--------|------------------|----------|------|--------|-----|
| 0–1 (auth/DB/RLS) | 24 | 0 | 1 (SEC-002) | 1 (DOC-001) | 0 |
| 2 (ingestion) | 9 | 0 | 0 | 2 (PERF-001, SEC-003) | 0 |
| 3 (RAG /ask) | 7 | 0 | 1 (SEC-001) | 1 (SEC-004) | 0 |
| 4 (agent/HITL/PII) | 7 | 0 | 0 | 0 | 1 (SEC-005) |
| 5 (LLMOps/QA) | 5 | 0 | 0 | 0 | 0 |
| **Итого** | **52** | **0** | **2** | **4** | **1** |

**Фактический baseline (прогон в этой сессии):**

| Проверка | Фактический результат |
|----------|----------------------|
| `python -m pytest` | **177 passed, 1 skipped** (skip = живой S3 roundtrip) |
| `python -m ruff check .` | All checks passed |
| `python -m ruff format --check .` | чисто (0 файлов требуют переформатирования) |
| `python -m mypy app` | 57 source files, no issues |

Замечание по `ruff format --check .`: ruff на аргументе `.` отдаёт сводку
«125 files already formatted» (в baseline заявлено «124»), хотя на диске ровно
**97** `.py`-файлов, и `ruff format --check app tests alembic scripts evals`
даёт ровно «97 files already formatted». Расхождение 124/125/97 — артефакт
перечисления файлов ruff при передаче `.` (кэш `.ruff_cache`), а не дефект кода:
переформатирование не требуется ни в одном варианте.

---

## Таблица дефектов

| ID | Уровень | Файл:строка | Суть | Почему важно | Как исправить | Тест |
|----|---------|-------------|------|--------------|---------------|------|
| SEC-001 | HIGH | `app/services/pii_guard.py:68-76` | `PiiMasker` (RAG `/ask`) хранит карту `[PHONE_1]→"+7 …"` в Redis **открытым текстом** (plain JSON), в отличие от агентного `AgentPiiGuard`, который шифрует Fernet | Сырые телефоны/карты/email из БЗ лежат в Redis (и в AOF-файле, т.к. `--appendonly yes`) до 1 ч; нарушает ADR-0012 «Карта не лежит в Redis открытым текстом» и D10 «зашифрована» | Шифровать значение Fernet (ключ из `JWT_SECRET`), как в `AgentPiiGuard` | `assert "+7 999" not in redis.data[key]` и `json.loads(stored)` бросает `JSONDecodeError` |
| SEC-002 | HIGH | `app/core/config.py:190-195`, `app/services/agent/checkpointer.py:22-24` | Чекпоинтер подключается по `resolved_migration_database_url` = роль `rag_owner` (владелец/суперпользователь), а не runtime-роль `rag_app` | Нарушает ADR-0002 (runtime не владелец, не суперпользователь); чекпоинты хранят сырые user-сообщения и сырые `quote_snippet` (потенциальный PII) вне RLS и без шифрования; суперпользовательское соединение в приложении расширяет радиус поражения любой SQL-ошибки | Разделить DSN: `setup()` — под owner один раз, runtime-чтение/запись — под `rag_app` (или выделенной ролью) с GRANT на таблицы чекпоинтера | `urlparse(resolved_checkpoint_dsn).username != settings.postgres_owner` |
| PERF-001 | MEDIUM | `app/workers/ingestion_worker.py:189-196` | `parse_document` (PyMuPDF/python-docx) и `chunk_blocks` — синхронные CPU-bound вызовы, выполняются прямо в `async`-цикле воркера, без `asyncio.to_thread` (в отличие от реранкера) | Блокирует event loop воркера на время парсинга/чанкинга; рост задержки и деградация throughput; нарушает HIGH-14 чек-листа («парсер через to_thread/пул») | Обернуть `parse_document`/`chunk_blocks` в `await asyncio.to_thread(...)` | Сложно юнит-тестом; проверка — трасса/профиль, что loop не блокируется |
| SEC-003 | MEDIUM | `app/services/ingestion/parser.py:104-200, 208` | Нет лимита числа страниц PDF и нет защиты от zip-бомбы в DOCX: `DocxDocument(io.BytesIO(data))` распаковывает без ограничения размера декомпрессии | 50 МБ (лимит загрузки) zip-бомбы или PDF с огромным числом страниц → OOM/зависание воркера (DoS на ingestion) | Лимит `page_count`, лимит распакованного размера/суммы элементов zip перед чтением | Тест: DOCX с аномальным `zipfile` ratio отклоняется до распаковки |
| SEC-004 | MEDIUM | `app/workers/ingestion_worker.py:354-369`, `app/services/rag/cache.py:46-57` | При исчерпании попыток `INCR kb_version:{tenant}` воркер только логирует ошибку и продолжает; следующий `/ask` читает старое значение версии и может отдать устаревший кэшированный ответ (stale) | После Blue/Green-активации пользователь до TTL (1 ч) может получить ответ по старой версии БЗ | При неудаче инкремента — принудительно инвалидировать кэш тенанта (DEL по паттерну) либо вернуть промах (cache bypass) | Тест: сбой `INCR` → следующий `cache.get` возвращает `None` |
| DOC-001 | MEDIUM | `app/db/models/tenant.py:24-26`, `app/main.py:106` | Колонка `tenants.daily_token_limit` не читается нигде; квота строится только из глобального `settings.daily_token_limit` | Все тенанты делят один глобальный лимит; пер-тенантная квота из спеки D13 («задаётся на тенанта — БД + config») не работает; столбец — мёртвый код | `DailyQuota` принимать лимит из строки тенанта (или переопределяемый per-tenant) | Тест: два тенанта с разными лимитами в БД дают разные `daily_limit` |
| SEC-005 | LOW | `app/services/agent/tools.py:174-201` | `get_payment_history`/`check_subscription` отдают в `tool_result` (→ LLM) неотмаскированные `payment_id`, суммы, `plan`, `renews_at`, `seats` | Финансовые/бизнес-атрибуты уходят внешней LLM без маскировки (не PII-контакт, но чувствительно) | Маскировать идентификаторы платежей перед отправкой в LLM, либо не включать их в `tool_result` | Тест: в `tool_result` нет `payment_id` |

---

## Детали CRITICAL/HIGH

### SEC-001 — Карта PII RAG-пути хранится в Redis открытым текстом

**Доказательство** (`app/services/pii_guard.py:68-76`):

```python
class PiiMasker:
    def __init__(self, redis: Redis | None, *, ttl_seconds: int = 3600) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    async def mask(self, text: str, *, trace_id: UUID) -> MaskedText:
        result = mask_text(text)
        if result.mapping and self._redis is not None:
            await self._redis.set(
                f"pii_map:{trace_id}",
                json.dumps(result.mapping, ensure_ascii=False),  # <-- сырой PII, без шифрования
                ex=self._ttl,
            )
        return result
```

Контраст с агентным путём, который шифрует (`app/services/agent/pii_guard.py:87-96`):

```python
async def _save_map(self, thread_id: str, mapping: dict[str, str]) -> None:
    if self._redis is None or not mapping:
        return
    token = self._fernet.encrypt(json.dumps(mapping, ensure_ascii=False).encode("utf-8")).decode(
        "ascii"
    )
    await self._redis.set(self._key(thread_id), token, ex=self._ttl)
```

**Воспроизведение (выполнено в этой сессии):**

```
MASKED: ... [PHONE_1], ... [CARD_1]
RAW_STORED_IN_REDIS: {"[PHONE_1]": "+7 999 123-45-67", "[CARD_1]": "4111 1111 1111 1111"}
CONTAINS_RAW_PHONE: True
IS_PLAIN_JSON: True
```

**Сценарий:** БЗ тенанта содержит телефон/карту. `/ask` маскирует контекст перед
LLM, но обратную карту кладёт в Redis как plain JSON. Compose запускает Redis с
`--appendonly yes`, т.е. сырой PII попадает в AOF-файл на диск. `drop()` вызывается
в `finally`, но при падении процесса между `mask()` и `drop()` сырой PII живёт до
TTL = 1 ч. Любой, кто может читать Redis (или AOF-файл), получает телефоны/карты/email.

**Почему тесты не ловят:** `tests/test_pii.py::test_mapping_is_persisted_in_redis_and_dropped`
проверяет только наличие ключа и TTL, без проверки шифрования. Шифрование проверяется
только для агентного `AgentPiiGuard` в `tests/security/test_pii_masking.py`.

**Патч** (привести `PiiMasker` к тому же инварианту, что и `AgentPiiGuard`):

```diff
+import base64
+import hashlib
 import json
 import re
 from dataclasses import dataclass, field
 from uuid import UUID
 
+from cryptography.fernet import Fernet
 from redis.asyncio import Redis
 
 class PiiMasker:
-    def __init__(self, redis: Redis | None, *, ttl_seconds: int = 3600) -> None:
+    def __init__(
+        self, redis: Redis | None, *, ttl_seconds: int = 3600, secret: str | None = None
+    ) -> None:
         self._redis = redis
         self._ttl = ttl_seconds
+        self._fernet = None
+        if secret:
+            key = base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest())
+            self._fernet = Fernet(key)
 
     async def mask(self, text: str, *, trace_id: UUID) -> MaskedText:
         result = mask_text(text)
         if result.mapping and self._redis is not None:
+            payload = json.dumps(result.mapping, ensure_ascii=False).encode("utf-8")
+            value = (
+                self._fernet.encrypt(payload).decode("ascii")
+                if self._fernet is not None
+                else payload.decode("utf-8")
+            )
             await self._redis.set(
                 f"pii_map:{trace_id}",
-                json.dumps(result.mapping, ensure_ascii=False),
+                value,
                 ex=self._ttl,
             )
         return result
```

и в `app/main.py:73`: `masker=PiiMasker(redis_client, secret=settings.jwt_secret)`.

**Regression-тест:**

```python
@pytest.mark.asyncio
async def test_rag_pii_map_is_encrypted_in_redis():
    redis = FakeRedis()
    masker = PiiMasker(redis, ttl_seconds=60, secret="shared-secret")
    result = await masker.mask("тел +7 999 123-45-67, карта 4111 1111 1111 1111", trace_id=uuid4())
    key = f"pii_map:{result_trace_id}"
    stored = redis.data[key]
    assert "+7 999" not in stored
    assert "4111" not in stored
    with pytest.raises(json.JSONDecodeError):
        json.loads(stored)
```

---

### SEC-002 — Чекпоинтер работает под ролью-владельцем/суперпользователем

**Доказательство** (`app/core/config.py:190-195`):

```python
@property
def resolved_checkpoint_dsn(self) -> str:
    """psycopg DSN for the LangGraph checkpointer (no asyncpg driver)."""
    return self.resolved_migration_database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
```

`resolved_migration_database_url` — это URL роли `rag_owner` (владельца таблиц).
Чекпоинтер подключается именно им (`app/services/agent/checkpointer.py:22-24`):

```python
async with AsyncPostgresSaver.from_conn_string(settings.resolved_checkpoint_dsn) as checkpointer:
    await checkpointer.setup()
```

**Воспроизведение (конфигурация, в этой сессии):**

```
runtime url role:  postgresql+asyncpg://rag_app:...@127.0.0.1:5432/rag
checkpoint url:    postgresql://rag_owner:...@127.0.0.1:5432/rag
owner==checkpoint role: rag_owner vs rag_app
```

`rag_owner` в compose — это `POSTGRES_USER` официального образа postgres, то есть
**суперпользователь** (см. `docker-compose.yml:11`, `POSTGRES_USER: ${POSTGRES_OWNER:-rag_owner}`).

**Сценарий:** Каждое обращение к чекпоинтеру агента (запись состояния графа с
сырым `HumanMessage` пользователя и сырыми `quote_snippet` цитат) идёт под
суперпользователем, минуя RLS и любые ограничения привилегий. Сырой контент
(потенциальный PII из БЗ и из сообщений пользователя) хранится в таблицах
`checkpoints*` без RLS и без шифрования. Нарушает ADR-0002 («приложение ходит под
`rag_app`, не владелец») и D4. Прямой эксплуатации без отдельной уязвимости нет,
но это осознанное расширение радиуса поражения и PII-at-rest без RLS.

**Почему тесты не ловят:** интеграционные тесты чекпоинтера
(`tests/integration/test_checkpoint_persistence.py`) поднимают тестовую БД с одной
ролью и не проверяют, под какой ролью выполняется runtime-подключение. Свойство
`resolved_checkpoint_dsn` — чистая функция конфигурации, не покрытая тестом на
разделение ролей.

**Патч:** разделить DSN — runtime под `rag_app`, `setup()` (создание таблиц) — под
owner один раз (или через миграцию), затем GRANT на таблицы чекпоинтера:

```diff
     @property
     def resolved_checkpoint_dsn(self) -> str:
-        """psycopg DSN for the LangGraph checkpointer (no asyncpg driver)."""
-        return self.resolved_migration_database_url.replace(
+        """Runtime checkpointer DSN: least-privilege runtime role."""
+        return self.resolved_database_url.replace(
             "postgresql+asyncpg://", "postgresql://", 1
         )
+
+    @property
+    def resolved_checkpoint_setup_dsn(self) -> str:
+        """Owner DSN used ONLY for one-time table creation."""
+        return self.resolved_migration_database_url.replace(
+            "postgresql+asyncpg://", "postgresql://", 1
+        )
```

и в `checkpointer.py` выполнить `setup()` через setup-DSN, а рантайм открывать через
runtime-DSN; после `setup()` однократно выполнить
`GRANT SELECT, INSERT, UPDATE, DELETE ON checkpoints, checkpoint_writes, checkpoint_blobs TO rag_app`.

**Regression-тест:**

```python
def test_checkpointer_runtime_uses_non_owner_role():
    s = Settings(_env_file=None)
    runtime = s.resolved_checkpoint_dsn
    assert urlparse(runtime).username != s.postgres_owner
    assert urlparse(runtime).username == s.postgres_user
```

---

## Зоны для проверки (не дефекты)

1. **DOCX zip-bomb / PDF-бомба — фактический DoS.** Подтверждён только статически
   (нет лимитов распаковки/числа страниц). Для подтверждения нужен сгенерированный
   zip-bomb и запущенный воркер (docker/postgres не поднимались в этой сессии).
2. **Окно «красного» состояния при `set_config` вне транзакции.** В компенсационном
   пути `documents.py` после `session.commit()` повторно вызывается
   `set_config(..., true)`; корректно из-за autobegin SQLAlchemy, но хрупко при
   будущих правках — требует интеграционного теста.
3. **SSE-обрыв и утечка задачи.** `ask_stream` закрывает генератор через
   `CancelledError`; явных утечек соединений не найдено, но нет теста, что при
   обрыве клиента Gemini-стрим реально закрывается (проверить с реальным
   транспортом).
4. **Агентный `/run` не резервирует квоту на промежуточные LLM-вызовы**
   (несколько `decide` + `search_knowledge_base`). Учёт токенов — грубая оценка
   `estimate_tokens_from_chars`; не влияет на безопасность, но занижает расход.
5. **ФИО в `/ask` не маскируются** — это в пределах спеки Модуля 3 (минимум
   телефоны/карты, `05_MODULE_3_RAG_ASK.md:145`), фиксируется как осознанный риск.

---

## Что проверено и в порядке

- **Zero-stub:** `TODO`/`FIXME`/`NotImplementedError`/`pass`/`...` в `app/`
  отсутствуют; единственный `NotImplementedError` — обработка Windows-сигналов
  (`ingestion_worker.py:383`), легитимен.
- **Изоляция тенантов (chunks):** `hybrid_search` фильтрует
  `tenant_id = :tid AND acl && :roles AND is_active = TRUE` **внутри SQL до**
  `<=>` и `ts_rank_cd` (`chunk_repo.py:40-56`); пост-фильтрации ACL в Python нет.
- **Auth fail-closed:** `decode_token` — любой сбой → `InvalidTokenError` → 401;
  роли пустые → 401; dev-токен отключён вне dev/test и требует `DEV_AUTH_KEY`
  (`auth.py:32-35`, `config.py:143-144`).
- **RLS:** `ENABLE + FORCE` на 10 таблицах, `rag_app` не владелец и не `BYPASSRLS`,
  `set_config('app.current_tenant_id', :tid, true)` в транзакции (`0001_initial.py:466-477`).
- **Semantic cache:** ключ `rag_cache:{tenant}:{acl_hash}:{kb_version}:{emb_hash}`;
  `kb_version` сверяется внутри значения (`cache.py:60-104`); ответы с PII не
  кэшируются (`service.py:237-244`).
- **Порог реранкера:** `sigmoid(logit)`; при `max_score < 0.35` возвращается
  `is_confident=False` и LLM физически не вызывается (`service.py:116-119,165-191`).
- **Blue/Green:** новые чанки `is_active=FALSE`; переключение в одной транзакции;
  `INCR kb_version` строго после commit (`ingestion_worker.py:224-261`).
- **HITL:** мутирующие инструменты идут через `interrupt()`; `recursion_limit=8`;
  чужой `thread_id` → 403 через `claim_thread` (`agent.py:39-52`); повторный resume
  идемпотентен (пустое `snapshot.next` → возврат сохранённого исхода).
- **Деньги:** `Decimal`/`NUMERIC(12,2)`; `UNIQUE(tenant_id, idempotency_key)`;
  платёж блокируется `FOR UPDATE`, возврат не превышает остаток
  (`business_repo.py:104-199`).
- **Секреты:** только env; дефолты запрещены в prod-валидаторе; `.env` в
  `.gitignore`; по `git grep` в истории не найдено типовых секретов.
- **Очередь:** `XACK` после успеха/DLQ; retry с backoff; DLQ после исчерпания;
  `XAUTOCLAIM` для зависших; дедуп по `(document_id, content_hash)`.
- **Prompt injection:** контекст в `<retrieved_context>`, маркеры экранируются
  (`generator.py:58-62`), системная политика «контекст — данные».
- **Ошибки:** единый конверт `{error:{code,message,trace_id,details}}`; 500 не
  раскрывает стектрейсы; валидация не эхоит ввод.
- **Логи:** JSON + `trace_id`, без тел документов и PII.

---

## Остаточные риски

Из `KNOWN LIMITATIONS` + не покрытое аудитом:

- Живые Gemini / Langfuse / `BAAI/bge-reranker-v2-m3` не проверялись (нет ключей
  и модели); тесты на fake-провайдерах.
- Circuit breaker — в памяти процесса (осознанно).
- Windows + обычный `uvicorn` → `MemorySaver`; HITL требует `scripts/run_dev.py`.
- Golden Set — 6 вопросов, LLM-as-a-Judge, не `ragas`.
- `rag_owner` в compose — суперпользователь (поведение официального образа); в
  сочетании с SEC-002 это превращается из «ограничения» в активный HIGH.
- OCR выключен (`OCR_ENABLED=false`).
- Контейнер `app` (profile) не собирался; `docker compose up` не запускался
  (нет проверки live-инфраструктуры в этой сессии — тесты БД шли через `pgserver`).
- Не проверялись: реальный S3 roundtrip (1 skipped), нагрузочные/гонки на
  нескольких воркерах, отказ Redis в момент `INCR kb_version` и `settle`.

---

## Условие повторной проверки

1. Закрыть SEC-001: `PiiMasker` шифрует карту (патч выше) + regression-тест
   `test_rag_pii_map_is_encrypted_in_redis` зелёный.
2. Закрыть SEC-002: чекпоинтер рантайма ходит под не-owner ролью (патч выше) +
   тест на `resolved_checkpoint_dsn`; `setup()` отделён от рантайма.
3. Подтвердить/отклонить SEC-003 и SEC-004 на live-инфраструктуре
   (`docker compose up -d db redis s3`, `alembic upgrade head`), либо принять как
   осознанный риск с ADR.
4. Зафиксировать решение по DOC-001 (пер-тенантная квота) и SEC-005 (маскировка
   финансовых полей в `tool_result`).
5. Прогнать baseline заново: `pytest`, `ruff check .`, `ruff format --check .`,
   `mypy app` — зелёные.

После выполнения пунктов 1–2 (закрытие обоих HIGH) вердикт меняется на `APPROVED`
при сохранении остальных пунктов как MEDIUM/LOW/рисков.
