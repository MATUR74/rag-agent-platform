# Отчёт по Модулю 5 — LLMOps и QA

Дата: 2026-12-08. Проект: `D:\AI\rag-agent-platform`.

## Что сделано

| Файл | Роль |
|------|------|
| `app/core/rate_limiter.py` | token bucket + дневная квота reserve/settle (Lua) |
| `app/core/llm.py` | retry/backoff/jitter, fallback, circuit breaker |
| `app/core/telemetry.py` | Langfuse-спаны, fail-open, только идентификаторы |
| `app/services/evaluation.py` | Golden Set, агрегация, release gate, Gemini-judge |
| `app/api/v1/ask.py` | rate limit + квота до стрима, settle в `finally`, заголовки квоты |
| `app/api/v1/agent.py` | rate limit + квота на запуск агента |
| `app/services/rag/service.py` | спаны embed/search/rerank/generate |
| `app/services/agent/graph.py` | спаны agent.run/agent.resume, LLM через `ResilientLLM` |
| `tests/security/*` | ACL, порог, HITL, PII — 8 тестов |
| `tests/integration/test_quota_and_fallback.py` | квота, bucket, fallback, breaker |
| `tests/test_evaluation.py` | агрегация метрик и release gate |
| `tests/eval_ragas.py`, `evals/golden_set.json` | ручной прогон Golden Set |

## Схема ключей Redis

```text
rl:{tenant_id}:{user_id}                 # token bucket: hash tokens/ts
quota:tokens:{tenant_id}:{YYYY-MM-DD}    # дневной бюджет токенов
```

Квота:

```text
reserve: GET used -> if used + expected > limit: reject
         else INCRBY expected, EXPIRE 2d
settle:  INCRBY (actual - expected), clamp at 0
```

Оба скрипта — атомарные Lua, поэтому гонка «проверили до, списали после»
невозможна.

## LLM

```text
for model in [primary, fallback]:
    if breaker.open(model): skip + log
    for attempt in 1..max_retries:
        try: stream
        except retryable (429/5xx/timeout):
            breaker.record_failure
            log llm_call_failed
            sleep(base * 2^(n-1) + jitter)
        except non-retryable: break
raise LLMError
```

Circuit breaker: N подряд ошибок → модель временно пропускается. Состояние
per-process (ограничение зафиксировано).

## Трассировка

- `Telemetry.span(name, trace_id, metadata)`.
- Langfuse trace id детерминирован от нашего `trace_id` (`create_trace_id(seed=...)`).
- Спаны: `rag.embed`, `rag.search`, `rag.rerank`, `rag.generate`, `agent.run`,
  `agent.resume`.
- Метаданные: `tenant_id`, `thread_id`, `top_k`, число кандидатов, `cached`,
  `pii_masked`; без содержимого и сырых PII.
- Langfuse недоступен → no-op span + warning; запрос не ломается.

## Проверки

| Проверка | Результат |
|----------|-----------|
| `python -m pytest` | **187 passed, 1 skipped** (177 на момент отчёта + аудит-фиксы) |
| `ruff check` / `format` | чисто, 113 файлов |
| `mypy app` | 57 файлов, без ошибок |
| Security-тесты | 8 (ACL, порог, HITL, PII) |
| Квота: reserve 60/100, затем 50 | `QUOTA_EXCEEDED` |
| Квота: settle 60 → 10 | возвращено 50 |
| Token bucket 2, третий запрос | `RATE_LIMITED` |
| Primary 503 | ответ с fallback, событие в логе |
| Breaker после N ошибок | primary больше не вызывается |
| Квота исчерпана на `/ask` | `429`, генератор не вызван |
| Langfuse down | запрос завершается, спаны no-op |
| Живой старт | `redis_connected`, `s3_bucket_ready`, `checkpointer_ready` |

## Принятые решения

1. **Два разных лимита.** Rate limit — частота; квота — дневной расход.
   Разные ключи, разные коды ошибок.
2. **Резерв атомарный.** Lua исключает гонку; settle может вернуть токены.
3. **Квота fail-closed.** Redis недоступен → 503, а не безлимитный расход.
4. **Трассировка fail-open.** Наблюдаемость не должна ронять продукт.
5. **Деградация логируется.** Fallback не скрывает проблему.
6. **Eval — дашборд, не гейт.** `passed_release_gate` есть, но блокировка
   релиза включается после стабилизации.

## Риски

1. **Живой Langfuse/Gemini не проверялся.** Нет ключей и сервера; тесты на
   fake-клиентах. Перед демо нужен один ручной прогон.
2. **Circuit breaker в памяти.** После рестарта состояние теряется; для
   кластера нужен Redis-счётчик.
3. **Оценка через LLM-judge**, а не библиотеку RAGAS: метрики приблизительные,
   зависят от промпта судьи.
4. **Golden Set расширен до 160 вопросов** по демо-корпусу; прогон
   retrieval/ACL/порога — `scripts/run_golden_eval.py`, отчёт —
   `evals/golden_report.md`.
5. **Квота считает токены приблизительно** (по символам), а не токенизатором
   Gemini; резерв 800 — эвристика. Для точности нужен `usage_metadata` от
   провайдера.

## Следующий шаг

Все рабочие модули 0–5 готовы. Дальше — независимый аудит по
`08_MODULE_6_SECURITY_AUDITOR.md`, ручной live-прогон с реальными ключами
(Gemini, Langfuse) и упаковка в портфолио.
