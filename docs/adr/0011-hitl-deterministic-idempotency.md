# ADR-0011: HITL — пауза до мутации и детерминированный ключ идемпотентности

**Статус:** принято.

## Контекст

Агент умеет вызывать опасные инструменты (возврат, тикет). Нельзя доверять
решению LLM без человека. При этом повторный `resume`/`approve` не должен
создавать вторую операцию: сеть, UI и очереди дают повторы.

## Решение

1. Мутирующий инструмент не вызывается в узле `agent`. Граф маршрутизирует его
   в `approval_gate`.
2. `approval_gate` первым делом вызывает `interrupt(HITLInterruptPayload)`.
   До этого момента **ни одного** обращения к БД с мутацией нет.
3. Ключ идемпотентности вычисляется детерминированно:
   ```text
   key = uuid5(NAMESPACE_URL, f"agent:{thread_id}:{tool}:{sha256(canonical_json(args))}")
   ```
   Он не приходит от LLM и не генерируется заново при resume.
4. `approve` → `create_refund_idempotent` / `create_ticket_idempotent` с этим
   ключом; `reject` → `status="rejected"`, запись не создаётся.
5. Владение `thread_id` проверяется по `(tenant_id, user_id)` на `/agent` и
   `/resume`; чужой → `403`.
6. `recursion_limit = 8`; `GraphRecursionError` → `recursion_limit_reached`.

## Последствия

- До approve в `refunds`/`support_tickets` нет строк — это проверяется тестом.
- Повторный approve возвращает `already_exists` и тот же `refund_id`.
- Ключ зависит от аргументов: если человек подтвердил другую сумму, это другая
  операция.
- Аудит фиксирует `HITL_INTERRUPT`/`HITL_APPROVED`/`HITL_REJECTED`.
- Отклонение не оставляет «висящих» записей.
