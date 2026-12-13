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
| [0007](0007-s3-compatible-storage.md) | S3-совместимое хранилище без привязки к MinIO |
| [0008](0008-ingestion-retry-dlq.md) | XACK после успеха, DLQ после 3 попыток |
| [0009](0009-semantic-cache-isolation.md) | Semantic Cache: tenant + ACL + kb_version |
| [0010](0010-reranker-probability-threshold.md) | Порог 0.35 по вероятности, не по логиту |
| [0011](0011-hitl-deterministic-idempotency.md) | HITL: пауза до мутации, детерминированный ключ |
| [0012](0012-pii-map-encrypted-redis.md) | Карта PII шифруется и живёт в Redis |
| [0013](0013-rate-limit-vs-daily-quota.md) | Rate limit и дневная квота — разные механизмы |
| [0014](0014-resilient-llm.md) | Retry, fallback и circuit breaker |
| [0015](0015-checkpointer-least-privilege.md) | Чекпоинтер под least-privilege ролью |
| [0016](0016-chunks-hash-partitioning.md) | `chunks` партиционирован по тенанту, у партиции свой HNSW |
