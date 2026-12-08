# ADR-0002: RLS с `FORCE` и отдельная роль приложения

**Статус:** принято.

## Контекст

Мультитенантность нельзя обеспечивать только фильтром в коде: один забытый
`WHERE tenant_id = ...` открывает чужие данные. PostgreSQL Row-Level Security
(RLS) — второй замок. Но владелец таблицы и суперпользователь по умолчанию
обходят RLS.

## Решение

1. Две роли:
   - `rag_owner` — владелец таблиц, выполняет Alembic (DDL).
   - `rag_app` — runtime-роль приложения, **не** владелец, без `BYPASSRLS`.
2. На всех мультитенантных таблицах:
   ```sql
   ALTER TABLE ... ENABLE ROW LEVEL SECURITY;
   ALTER TABLE ... FORCE ROW LEVEL SECURITY;
   ```
3. Политика:
   ```sql
   USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
   WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
   ```
4. Контекст ставится внутри транзакции:
   ```sql
   SELECT set_config('app.current_tenant_id', :tid, true);
   ```
   Прямой `SET LOCAL ... = :tid` не принимает bind-параметры.
5. В коде всё равно дублируется явный `WHERE tenant_id = ...` — defense in depth.

## Последствия

- Запрос без tenant-контекста видит **ноль** строк, а не все.
- Вставка строки чужого тенанта падает на `WITH CHECK`.
- Если забыть `set_config`, приложение «сломается безопасно»: данных нет, а не
  «данные всех».
- Для существующего volume роль `rag_app` нужно создать вручную: init-скрипт
  выполняется только на пустом каталоге данных.
