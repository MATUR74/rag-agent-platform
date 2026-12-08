# Отчёт по Модулю 3 — RAG `/ask`

Дата: 2026-12-08. Проект: `D:\AI\rag-agent-platform`.

## Что сделано

| Файл | Роль |
|------|------|
| `app/services/rag/cache.py` | Semantic Cache: `acl_hash`, `kb_version`, `query_emb_hash` |
| `app/services/rag/retriever.py` | гибридный поиск, tenant-контекст, `hnsw.ef_search=40` |
| `app/services/rag/reranker.py` | cross-encoder, sigmoid, ленивый singleton |
| `app/services/rag/generator.py` | контекст, экранирование, Gemini stream, цитаты |
| `app/services/rag/service.py` | `RAGService.retrieve_and_rerank`, `ask_stream` |
| `app/services/pii_guard.py` | телефоны/карты/email, карта в Redis, потоковый unmask |
| `app/services/quota.py` | дневная квота токенов, fail-closed |
| `app/api/v1/ask.py` | `POST /api/v1/ask` через `sse-starlette` |
| `app/main.py` | сборка сервиса в lifespan |
| `app/api/deps.py` | `get_rag_service`, `get_quota_service` |

## Формулы

```text
acl_hash       = sha256(",".join(sorted(effective_roles)))
query_emb_hash = sha256(struct.pack("<768f", round(v, 4)))
key            = rag_cache:{tenant_id}:{acl_hash}:{kb_version}:{query_emb_hash}

score = sigmoid(logit)          # вероятность, не логит
is_confident = max(score) >= 0.35
```

Внутри значения кэша лежит `{"kb_version": N, "response": AskResponse}`; при
чтении версия сверяется повторно.

## Пайплайн

```text
POST /ask (SSE)
  quota.assert_within_limit
  kb_version = GET kb_version:{tenant}
  embedding = Gemini(RETRIEVAL_QUERY)
  cache.get -> hit: token* -> citations -> done (cached=true)
  hybrid_search (tenant+acl+active ДО <=>/ts_rank_cd)
  reranker -> sigmoid -> top-5
  if max < 0.35:
      REFUSAL_TEXT, cache refusal, audit, БЕЗ вызова LLM
  else:
      mask PII -> <retrieved_context> -> escape markers
      Gemini stream -> unmask -> token*
      citations -> cache (если не было PII) -> audit -> done
```

## Проверки

| Проверка | Результат |
|----------|-----------|
| `python -m pytest` | **142 passed, 1 skipped** |
| Unit | 105 (включая кэш, PII, порог, контекст) |
| Integration | 36 (20 DB + 5 ingestion + 4 upload + 7 ask) |
| `ruff check` / `format` | чисто, 89 файлов |
| `mypy app` | 48 файлов, без ошибок |
| Ответ по документу | токены + `citations` с `document_id` и цитатой |
| «Как сварить борщ» | ровно `REFUSAL_TEXT`, **0 вызовов генератора** |
| Кэш `hr` vs `sales` | два разных ключа, кросс-чтения нет |
| `kb_version` +1 | кэш промахивается, повторный вызов LLM |
| Обрыв стрима | `rag_cache:*` пуст |
| PII | в контексте `[PHONE_1]`, в ответе восстановлен, карта удалена |
| PII-ответ | не кэшируется |
| HTTP SSE | события `token`, `citations`, `done` |
| Квота | `429 QUOTA_EXCEEDED` до вызова LLM |

## Принятые решения

1. **Порог по вероятности.** `sigmoid()` вынесен отдельно и покрыт тестом;
   сравнение логита с 0.35 невозможно по типам/тестам.
2. **Отказ кэшируется.** Спека разрешает; экономит вызовы на повторных
   нерелевантных вопросах.
3. **PII-ответы не кэшируются.** Иначе пользователи с одинаковыми ролями могли
   бы получить чужие персональные данные из кэша.
4. **Карта PII в Redis + TTL + удаление после ответа.** Не только в памяти
   процесса.
5. **Квота fail-closed.** Если Redis недоступен, `/ask` возвращает 503, а не
   позволяет неограниченный расход.
6. **Кэш деградирует безопасно.** Redis недоступен → кэш отключается, но ответ
   всё равно строится.

## Риски

1. **Живой Gemini и реранкер не проверены.** Нет ключа и не установлен
   `sentence-transformers` (torch ~2 ГБ). Логика покрыта fake-провайдерами;
   перед демо нужен один ручной прогон.
2. **Реранкер на CPU** может добавлять 100–500 мс на запрос; для production —
   GPU/отдельный inference-сервис.
3. **`SET LOCAL hnsw.ef_search`** работает на pgvector ≥ 0.5; в compose образ
   новее, проверено на 0.6.2.
4. **Квота по символам** (÷3.2), а не по токенизатору модели; Модуль 5 уточнит
   резерв/списание.
5. **SSE-тест** проверяет контракт событий, но не тайминги и не backpressure
   под медленным клиентом.

## Следующий шаг

Модуль 4 — агент: LangGraph, инструменты (поиск, возврат, тикет), HITL через
`interrupt()`, `recursion_limit=8`, владелец thread, PII-маскировка ФИО.
