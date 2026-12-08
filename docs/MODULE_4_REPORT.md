# Отчёт по Модулю 4 — агент, инструменты, HITL

Дата: 2026-12-08. Проект: `D:\AI\rag-agent-platform`.

## Что сделано

| Файл | Роль |
|------|------|
| `app/services/agent/graph.py` | `AgentState`, узлы `agent`/`tools`/`approval_gate`, `AgentRuntime` |
| `app/services/agent/tools.py` | read-only и мутирующие инструменты, контекст из `ToolContext` |
| `app/services/agent/pii_guard.py` | маскировка + шифрованная карта в Redis |
| `app/services/agent/checkpointer.py` | `AsyncPostgresSaver` (psycopg), `setup()` |
| `app/api/v1/agent.py` | `POST /agent`, `POST /agent/resume`, аудит HITL |
| `scripts/run_dev.py` | Windows Selector loop для psycopg |
| `tests/test_agent_pii.py` | маскировка, шифрование, восстановление |
| `tests/test_agent_graph.py` | разбор решений, recursion guard, PII roundtrip |
| `tests/integration/test_hitl_flow.py` | пауза/approve/reject, 403, аудит |
| `tests/integration/test_checkpoint_persistence.py` | состояние переживает смену воркера |

## Граф

```text
START -> agent --final--> END
           |--read-only--> tools -> agent
           |--mutating--> approval_gate --interrupt()--> [resume] -> END
```

- `AgentState`: `messages` (`add_messages`), `tenant_id`, `user_id`, `user_roles`,
  `trace_id`, `thread_id`, `final_answer`, `citations`, `rejected`,
  `pending_tool`, `pending_args`.
- Контекст безопасности берётся из состояния, которое заполняет API из JWT.
  Аргументы LLM не могут его переопределить.
- `recursion_limit` из `Settings` (по умолчанию 8). `GraphRecursionError` →
  `status="recursion_limit_reached"`.

## HITL и идемпотентность

Ключ мутации:

```text
key = uuid5(NAMESPACE_URL,
            f"agent:{thread_id}:{tool}:{sha256(canonical_json(args))}")
```

- Ключ детерминирован, поэтому повторный `resume` или повторный `approve`
  использует тот же `idempotency_key`.
- `interrupt()` вызывается **до** любого обращения к БД.
- `approve` → `create_refund_idempotent`/`create_ticket_idempotent`;
  `reject` → `status="rejected"`, записи нет.
- Аудит: `HITL_INTERRUPT`, `HITL_APPROVED`, `HITL_REJECTED`.

## PII

- Маскируются: телефоны, карты, email (общий модуль), ФИО (regex).
- Карта замен: `pii_map:agent:{thread_id}`, значение — Fernet-шифротекст,
  ключ = SHA-256(`JWT_SECRET`), TTL 1 час.
- В LLM уходят только маски и `tool_result`, очищенный от блока `citations`
  (сырые цитаты остаются в состоянии для финального ответа пользователю).
- Финальный ответ размаскируется, аудит содержит только маски/идентификаторы.

## Thread ownership

`thread_owners(thread_id, tenant_id, user_id)`; на `/agent` и `/resume`
вызывается `claim_thread`:
- новый thread → insert;
- существующий → сравнение `(tenant_id, user_id)`, иначе `403`.

## Проверки

| Проверка | Результат |
|----------|-----------|
| `python -m pytest` | **157 passed, 1 skipped** |
| Unit | 116 (PII, graph, cache, RAG, chunker, parser…) |
| Integration | 40 (БД + ingestion + upload + ask + HITL + checkpointer) |
| `ruff check` / `format` | чисто, 102 файла |
| `mypy app` | 54 файла, без ошибок |
| До `approve` | `refunds` = 0 |
| После `approve` | `refunds` = 1 |
| Повторный `approve` | `refunds` = 1 |
| `reject` | `refunds` = 0, аудит `hitl_rejected` |
| Чужой `thread_id` | `403` |
| `check_subscription` | только текущий пользователь |
| PII | в сообщениях LLM `[PHONE_1]`, в ответе телефон восстановлен |
| Зацикливание | `recursion_limit_reached` |
| Перезапуск воркера | HITL продолжен вторым checkpointer-соединением |
| Живой старт | `checkpointer_ready` под `scripts/run_dev.py` |

## Принятые решения

1. **Детерминированный ключ вместо ключа от LLM.** LLM не должен управлять
   идентичностью операции; иначе повторный approve создаст дубль.
2. **Цитаты не уходят в LLM.** В `tool_result` остаются только маскированный
   текст и метаданные; сырые сниппеты — в состоянии для ответа пользователю.
3. **Карта PII в Redis + шифрование.** Переживает смену воркера, не лежит
   открытым текстом.
4. **Prompt-based JSON вместо function calling.** Проще валидировать и
   тестировать; нативный function calling — следующий шаг.
5. **Windows: Selector loop через отдельный runner.** Иначе psycopg падает на
   Proactor и checkpointer деградирует до памяти.

## Риски

1. **Живой Gemini-мозг не проверялся.** Prompt-based JSON может ошибаться в
   выборе инструмента; нужен manual-прогон и, желательно, переход на нативный
   function calling.
2. **Windows + обычный `uvicorn`** → `MemorySaver`: HITL работает в пределах
   процесса, но не переживает рестарт. Для демо использовать
   `python scripts/run_dev.py`.
3. **ФИО по regex** даёт ложные срабатывания на заголовках. Для production —
   natasha/spaCy.
4. **Сырые цитаты в checkpoint-таблицах** не зашифрованы; это внутренний
   Postgres, но шифрование at-rest не реализовано.
5. **Аудит решения пишется до выполнения графа**: при сбое после approve в
   аудите останется «одобрено», хотя операция не прошла. Для production нужен
   статус результата (`approved` → `executed`/`failed`).

## Следующий шаг

Модуль 5 — LLMOps/QA: квоты с резервом, rate limit, метрики, Golden Set,
RAGAS/LLM-as-a-Judge, release gate, Langfuse-трейсы.
