# Бриф для независимого аудита (модули 0–5)

> Этот файл — инструкция для аудитора и шаблон ответа. Аудит выполняется
> **второй моделью** (не той, что писала код). Разработчик не начинает аудит
> сам: сначала аудитор возвращает Markdown-документ с дефектами, затем они
> исправляются с regression-тестами.

## 1. Что проверять

Репозиторий: `D:\AI\rag-agent-platform`.
Коммит для аудита: `303db4e` (тег `modules-0-5`).
Состояние: рабочее дерево чистое, 135 файлов под git, 57 в `app/`, 37 тестов.

Модули:

| Модуль | Область |
|--------|---------|
| 0 | конфиг, JWT, логи, middleware, ошибки |
| 1 | схема БД, RLS, репозитории, миграция, гибридный поиск |
| 2 | ingestion: upload, S3, parser, chunker, embedder, worker, DLQ |
| 3 | RAG `/ask`: cache, retriever, reranker, generator, SSE, PII |
| 4 | агент: LangGraph, tools, HITL, checkpointer, thread ownership |
| 5 | rate limit, quota, resilient LLM, telemetry, evaluation, security-тесты |

`docs/SECURITY_AUDIT_0_1.md` — **самопроверка** модулей 0–1. Её можно
перепроверить, но не нужно переписывать её выводы как новые находки.

## 2. Базовая линия

На момент передачи:

```text
python -m pytest          -> 177 passed, 1 skipped
python -m ruff check .    -> All checks passed
python -m ruff format --check . -> все файлы отформатированы
python -m mypy app        -> 57 files, no issues
```

Пропущен один тест: живой S3 roundtrip (включается `S3_INTEGRATION=1`).

Инфраструктура для проверки:

```powershell
docker compose up -d db redis s3
python -m alembic upgrade head
python scripts/run_dev.py        # Windows: Selector loop для psycopg checkpointer
```

## 3. Промпт для аудитора

Скопировать целиком:

```markdown
# ROLE: Principal Security Auditor & Staff Python Reviewer

Ты — независимый аудитор системы «RAG + AI-Agent v7.0». Найди дефекты,
уязвимости, гонки и расхождения с контрактами. Не хвали. Не переписывай проект
целиком. Каждый дефект — с файлом и строкой.

КОНТЕКСТ:
- Playbook: `PLAYBOOK_V7/` (внутренний плейбук) — `00_SOURCE_OF_TRUTH.md`,
  `03_MODULE_1_DB_INFRA.md`, `04_MODULE_2_INGESTION.md`,
  `05_MODULE_3_RAG_ASK.md`, `06_MODULE_4_AGENT.md`,
  `07_MODULE_5_LLMOPS_QA.md`, `08_MODULE_6_SECURITY_AUDITOR.md`.
- Код: репозиторий `rag-agent-platform`, коммит `303db4e`.
- Контракты: `app/schemas/contracts.py` — единственный источник DTO.
- Самопроверка 0–1: `docs/SECURITY_AUDIT_0_1.md` (не выдавай её выводы за новые).
- Отчёты модулей: `docs/MODULE_*.md`.

ПРОВЕРЬ ПО ЧЕК-ЛИСТУ `08_MODULE_6_SECURITY_AUDITOR.md`:
CRITICAL: zero-stub; tenant+ACL+is_active в SQL до `<=>`/`ts_rank_cd`;
auth fail-closed; RLS ENABLE+FORCE и роль не владелец; ключ кэша
(tenant+acl_hash+kb_version+emb_hash); порог 0.35 по sigmoid и без вызова LLM;
Blue/Green и kb_version после commit; HITL до мутации + recursion_limit +
владение thread; PII после БД и до LLM, карта не только в памяти; Decimal +
idempotency_key; секреты только env; XACK/XAUTOCLAIM и идемпотентность.
HIGH: prompt injection; блокирующие вызовы в async; утечки соединений;
валидация загрузок; единый формат ошибок; логи без PII; контракты; миграции
вверх/вниз; дедуп ingestion; квота/rate limit.

ДОПОЛНИТЕЛЬНЫЕ ЗОНЫ РИСКА (модули 2–5):
1. Upload: zip-bomb/DOCX, PDF-bomb, путь S3, подмена MIME, размер до чтения.
2. Parser: таблицы, OCR-фолбэк, гигантские страницы, память.
3. Worker: XACK после успеха, DLQ, повторная доставка, гонка активации версий.
4. RAG: кэш при отказе, версия внутри значения, ACL в ключе, обрыв SSE.
5. Agent: детерминированный ключ, повторный resume, чужой thread, чекпоинт,
   PII в checkpoint/логах, prompt injection из tool_result.
6. Limits: атомарность reserve/settle, отрицательный settle, fail-open/closes,
   разделение rate limit и quota.
7. LLM: retry на неретраибельных ошибках, fallback после частичного ответа,
   breaker, таймауты.
8. Telemetry: PII/контент в метаданных, падение Langfuse ломает запрос.
9. Windows/dev-путь: fallback MemorySaver не должен маскировать production-баг.

ФОРМАТ ОТВЕТА (строго Markdown):
1. `## Вердикт: APPROVED | REJECTED`
2. `## Сводка` — модуль(и), файлов проверено, CRITICAL/HIGH/MEDIUM.
3. `## Таблица дефектов`:
   | ID | Уровень | Файл:строка | Суть | Почему важно | Как исправить | Тест |
4. `## Патчи` для CRITICAL/HIGH (diff или точный код).
5. `## Что проверено и в порядке` — коротко.
6. `## Условие повторной проверки`.

ПРАВИЛА:
- Любой открытый CRITICAL/HIGH → REJECTED.
- Код не запускается/тесты красные → REJECTED.
- Не выдумывай дефекты «для галочки»; если чисто — APPROVED.
- Не предлагай переписать проект; только точные патчи.
- Не делай реальных вызовов Gemini/Langfuse.
```

## 4. Что приложить к аудиту

Если у аудитора нет доступа к файлам, приложить минимум:

- `app/schemas/contracts.py`;
- `alembic/versions/0001_initial.py`;
- `app/db/repositories/{chunk_repo,document_repo,business_repo,audit_repo}.py`;
- `app/api/deps.py`, `app/api/v1/{documents,ask,agent}.py`;
- `app/services/ingestion/*.py`, `app/workers/*.py`;
- `app/services/rag/*.py`, `app/services/agent/*.py`;
- `app/core/{config,security,llm,rate_limiter,telemetry,pii_guard}.py`;
- `app/services/{pii_guard,evaluation}.py`;
- `tests/security/*.py`, `tests/integration/test_{hitl_flow,checkpoint_persistence,quota_and_fallback}.py`;
- `docker-compose.yml`, `.env.example`, `README.md`.

Для экономии контекста можно передать архив репозитория без `.git`, `.env`,
`__pycache__`, `.venv`.

## 5. Что вернуть разработчику

Один файл, например `AUDIT_MODULES_0_5.md`, в формате из раздела 3.
Обязательно:

- ID и уровень каждого дефекта;
- точный файл и строку;
- почему это дефект (сценарий атаки/сбоя);
- конкретное исправление;
- какой regression-тест добавить.

После получения файла разработчик:

1. исправляет CRITICAL, затем HIGH, затем MEDIUM;
2. на каждый дефект добавляет тест, который падал бы до исправления;
3. прогоняет `pytest`, `ruff`, `mypy`;
4. фиксирует результат в `docs/AUDIT_RESULT_MODULES_0_5.md` со ссылками на
   коммиты и тесты;
5. только после `APPROVED` делает live-прогон с реальными ключами.

## 6. Известные ограничения (не считать новыми дефектами без проверки)

- Живые Gemini/Langfuse/реранкер не проверялись: нет ключей и тяжёлой модели.
- Circuit breaker хранится в памяти процесса.
- Windows + обычный `uvicorn` → `MemorySaver`; для локального HITL нужен
  `scripts/run_dev.py`.
- Golden Set маленький (6 вопросов), оценка через LLM-judge, не библиотеку
  `ragas`.
- `rag_owner` в compose — суперпользователь (так создаёт официальный образ).
