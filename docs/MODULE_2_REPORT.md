# Отчёт по Модулю 2 — Ingestion

Дата: 2026-12-08. Проект: `D:\AI\rag-agent-platform`.

## Что сделано

| Файл | Роль |
|------|------|
| `app/api/v1/documents.py` | `POST /documents`: размер, расширение, сигнатура, ACL, `202` |
| `app/services/ingestion/storage.py` | S3 (MinIO/LocalStack), `ensure_bucket`, безопасные ключи |
| `app/services/ingestion/parser.py` | PDF (PyMuPDF), DOCX, TXT, таблицы → Markdown, OCR-фолбэк |
| `app/services/ingestion/chunker.py` | 700–900 токенов, overlap 100–150, таблицы атомарны |
| `app/services/ingestion/embedder.py` | SHA-256, дедуп по тенанту, батчи Gemini, проверка 768 |
| `app/workers/streams.py` | `XREADGROUP`, `XACK`, `XAUTOCLAIM`, публикация событий |
| `app/workers/ingestion_worker.py` | пайплайн, ретраи, DLQ, Blue/Green, `kb_version` |
| `app/db/repositories/document_repo.py` | `create_document`, `delete_document`, `group_exists` |
| `app/schemas/contracts.py` | `ParsedBlock`, `ChunkDraft`, `BlockType` |

## Порядок обработки

```text
POST /documents
  validate -> S3 put -> INSERT documents(queued) -> COMMIT -> XADD -> 202

worker:
  status=parsing -> download -> parse -> chunk
  status=embedding -> dedup lookup -> embed missing (Gemini)
  BEGIN
    INSERT chunks (is_active=FALSE, ON CONFLICT DO NOTHING)
    old versions of group -> is_active=FALSE
    new version -> is_active=TRUE
    documents.status=ready
    audit DOCUMENT_ACTIVATED
  COMMIT
  INCR kb_version:{tenant}
  XACK
```

Ошибка: до 3 попыток с backoff → DLQ → `status=failed` + `error_reason` +
аудит → `XACK`.

## Проверки

| Проверка | Результат |
|----------|-----------|
| `python -m pytest` | **110 passed, 1 skipped** |
| Unit | 81 (chunker, parser, embedder, storage, validation) |
| Integration | 29 (20 DB + 5 ingestion + 4 HTTP) |
| `python -m ruff check .` | All checks passed |
| `python -m ruff format --check .` | 69 files formatted |
| `python -m mypy app` | Success: no issues in 39 source files |
| `docker compose up -d db redis s3` | healthy |
| `alembic upgrade head` на compose-Postgres | `0001_initial (head)` |
| `POST /documents` на живом стеке | `202`, строка в БД, событие в Redis, объект в S3 |
| `/readyz` на живом стеке | `200 ready` |
| S3 roundtrip (put/get/presigned/delete) | OK |
| Повторная доставка | дублей чанков нет |
| Повторный текст | Gemini не вызывается, вектор переиспользован |
| v1 → v2 | поиск видит только новую версию |
| Битый PDF | DLQ + `failed` + аудит |
| `XAUTOCLAIM` | сообщение мёртвого консьюмера перехвачено |

`S3_INTEGRATION=1 pytest tests/integration/test_storage_s3.py` включает живой
roundtrip к S3 (по умолчанию тест пропускается).

## Важные решения, принятые по ходу

1. **`202` после коммита.** Сначала строка коммитится, затем публикуется событие.
   Иначе воркер мог прочитать событие раньше, чем документ станет виден.
2. **Идемпотентность загрузки.** Уникальный индекс `(document_id, content_hash)`
   и `ON CONFLICT DO NOTHING`; повторная доставка не дублирует чанки.
3. **ACL не фильтруется в Python.** Куски наследуют ACL документа, поиск
   фильтрует его в SQL до ранжирования.
4. **Таблицы не режутся.** Markdown-таблица всегда отдельный чанк.
5. **S3-эмулятор.** MinIO убрал образы с Docker Hub; локально LocalStack 3.8,
   код остаётся S3-совместимым (ADR-0007).

## Риски и что проверить

1. **Живой Gemini.** Интеграционные тесты используют детерминированный
   провайдер. Нужен реальный `GEMINI_API_KEY` и один ручной прогон воркера,
   чтобы проверить сетевой вызов и лимиты.
2. **OCR.** По умолчанию выключен: сканированный PDF даёт понятную ошибку, а не
   пустой документ. Для включения нужны `OCR_ENABLED=true`, tesseract и
   `pytesseract`.
3. **Backoff блокирует воркер** на 1–8 с. Для одного воркера приемлемо; при
   нагрузке — отдельный retry-стрим.
4. **Профиль `app` в compose** не собирался: проверены API на хосте + compose
   сервисы. Сборка образа — отдельный шаг.
5. **`rag_owner` в compose — суперпользователь** (так создаёт официальный образ).
   Для production нужен owner без `SUPERUSER`, чтобы FORCE RLS применялся и к
   нему.

## Следующий шаг

Модуль 3 — RAG `/ask`: гибридный поиск, реранкер с порогом 0.35, генерация со
ссылками, Semantic Cache с `acl_hash` + `kb_version`, SSE-стриминг.
