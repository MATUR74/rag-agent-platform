"""Two different limits: token-bucket rate limit and daily token budget.

- Rate limit answers "too often" (``rl:{tenant}:{user}``).
- Daily quota answers "too much per day" (``quota:tokens:{tenant}:{date}``) and uses
  reserve -> call -> settle to avoid the check-then-spend race.

Both are fail-closed: if Redis is unavailable the request is rejected rather than
allowing unbounded spending.
"""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.errors import QuotaExceededError, RateLimitedError, UpstreamUnavailableError
from app.core.logging import get_logger
from app.schemas.contracts import TenantTokenQuotaStatus

logger = get_logger(__name__)

_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1])
local timestamp = tonumber(data[2])
if tokens == nil then
  tokens = capacity
  timestamp = now
end
local elapsed = math.max(0, now - timestamp)
tokens = math.min(capacity, tokens + elapsed * refill)
local allowed = 0
if tokens >= 1 then
  tokens = tokens - 1
  allowed = 1
end
redis.call('HMSET', key, 'tokens', tokens, 'ts', now)
local ttl = math.ceil(capacity / refill) + 1
redis.call('EXPIRE', key, ttl)
return {allowed, math.floor(tokens)}
"""

_QUOTA_RESERVE_LUA = """
local key = KEYS[1]
local limit = tonumber(ARGV[1])
local expected = tonumber(ARGV[2])
local ttl = tonumber(ARGV[3])
local used = tonumber(redis.call('GET', key) or '0')
if used + expected > limit then
  return {0, used}
end
local new_value = redis.call('INCRBY', key, expected)
if new_value == expected then
  redis.call('EXPIRE', key, ttl)
end
return {1, new_value}
"""

_QUOTA_SETTLE_LUA = """
local key = KEYS[1]
local delta = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
if delta == 0 then
  return tonumber(redis.call('GET', key) or '0')
end
local value = redis.call('INCRBY', key, delta)
if value < 0 then
  redis.call('SET', key, 0)
  value = 0
end
if delta > 0 and redis.call('TTL', key) < 0 then
  redis.call('EXPIRE', key, ttl)
end
return value
"""


class RateLimiter:
    """Token bucket per (tenant, user)."""

    def __init__(
        self,
        redis: Redis,
        *,
        capacity: int = 30,
        refill_per_second: float = 0.5,
    ) -> None:
        self._redis = redis
        self._capacity = capacity
        self._refill = refill_per_second

    @staticmethod
    def _key(tenant_id: UUID, user_id: UUID) -> str:
        return f"rl:{tenant_id}:{user_id}"

    async def consume(self, *, tenant_id: UUID, user_id: UUID) -> float:
        """Consume one token or raise ``429 RATE_LIMITED``."""
        try:
            allowed, remaining = await self._redis.eval(  # type: ignore[misc]
                _TOKEN_BUCKET_LUA,
                1,
                self._key(tenant_id, user_id),
                self._capacity,
                self._refill,
                time.time(),
            )
        except RedisError as exc:
            raise UpstreamUnavailableError("Rate limiter is unavailable") from exc
        if not int(allowed):
            raise RateLimitedError()
        return float(remaining)


class DailyQuota:
    """Tenant-wide daily token budget with reserve/settle."""

    def __init__(self, redis: Redis, *, daily_limit: int) -> None:
        self._redis = redis
        self._limit = daily_limit

    @staticmethod
    def _key(tenant_id: UUID) -> str:
        day = datetime.now(UTC).date().isoformat()
        return f"quota:tokens:{tenant_id}:{day}"

    async def _used(self, tenant_id: UUID) -> int:
        try:
            raw = await self._redis.get(self._key(tenant_id))
        except RedisError as exc:
            raise UpstreamUnavailableError("Quota service is unavailable") from exc
        try:
            return int(raw) if raw is not None else 0
        except (TypeError, ValueError):
            return 0

    async def status(self, tenant_id: UUID) -> TenantTokenQuotaStatus:
        used = await self._used(tenant_id)
        return TenantTokenQuotaStatus(
            tenant_id=tenant_id,
            daily_limit=self._limit,
            tokens_used=used,
            remaining_tokens=max(0, self._limit - used),
            is_exceeded=used >= self._limit,
        )

    async def reserve(self, tenant_id: UUID, expected_tokens: int) -> TenantTokenQuotaStatus:
        """Atomically reserve tokens before the LLM call."""
        expected = max(1, int(expected_tokens))
        try:
            allowed, used = await self._redis.eval(  # type: ignore[misc]
                _QUOTA_RESERVE_LUA,
                1,
                self._key(tenant_id),
                self._limit,
                expected,
                2 * 24 * 3600,
            )
        except RedisError as exc:
            raise UpstreamUnavailableError("Quota service is unavailable") from exc
        if not int(allowed):
            logger.warning(
                "quota_exceeded",
                extra={"tenant_id": str(tenant_id), "used": int(used)},
            )
            raise QuotaExceededError()
        return TenantTokenQuotaStatus(
            tenant_id=tenant_id,
            daily_limit=self._limit,
            tokens_used=int(used),
            remaining_tokens=max(0, self._limit - int(used)),
            is_exceeded=False,
        )

    async def settle(
        self, tenant_id: UUID, *, reserved: int, actual: int
    ) -> TenantTokenQuotaStatus:
        """Adjust the reservation to the actual usage (may be negative)."""
        delta = int(actual) - int(reserved)
        try:
            used = await self._redis.eval(  # type: ignore[misc]
                _QUOTA_SETTLE_LUA,
                1,
                self._key(tenant_id),
                delta,
                2 * 24 * 3600,
            )
        except RedisError as exc:
            logger.warning("quota_settle_failed", extra={"error": type(exc).__name__})
            return await self.status(tenant_id)
        used = int(used)
        return TenantTokenQuotaStatus(
            tenant_id=tenant_id,
            daily_limit=self._limit,
            tokens_used=used,
            remaining_tokens=max(0, self._limit - used),
            is_exceeded=used >= self._limit,
        )


def estimate_tokens_from_chars(chars: int, chars_per_token: float = 3.2) -> int:
    if chars <= 0:
        return 0
    return math.ceil(chars / max(chars_per_token, 0.1))
