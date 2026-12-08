# Architecture Decision Records

Короткие записи о решениях, которые дорого менять позже. Формат: контекст →
решение → последствия. Один ADR — одно решение.

| ADR | Решение |
|-----|---------|
| [0001](0001-stack-and-layers.md) | Стек, слои и единый контракт DTO |
| [0002](0002-rls-force-and-app-role.md) | RLS с `FORCE` и отдельная роль приложения |
| [0003](0003-blue-green-activation.md) | Blue/Green активация чанков и `kb_version` после commit |
| [0004](0004-idempotent-money.md) | Деньги в `Decimal`, возвраты идемпотентны |
| [0005](0005-jwt-tenant-context.md) | Tenant-контекст только из подписанного JWT |
| [0006](0006-hybrid-search-rrf.md) | Гибридный поиск: ACL до ранжирования, RRF k=60 |
