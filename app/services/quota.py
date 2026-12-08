"""Daily token quota per user, backed by Redis."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.errors import QuotaExceededError, UpstreamUnavailableError
from app.core.logging import get_logger

logger = get_logger(__name__)


class QuotaService:
    """Counts approximate tokens per user per UTC day.

    The check is fail-closed: if Redis is unavailable the request is rejected
    instead of silently allowing unbounded LLM spending.
    """

    def __init__(self, redis: Redis, *, daily_limit: int) -> None:
        self._redis = redis
        self._limit = daily_limit

    @staticmethod
    def _key(user_id: UUID) -> str:
        day = datetime.now(UTC).date().isoformat()
        return f"quota:tokens:{user_id}:{day}"

    async def used_today(self, user_id: UUID) -> int:
        try:
            raw = await self._redis.get(self._key(user_id))
        except RedisError as exc:
            raise UpstreamUnavailableError("Quota service is unavailable") from exc
        try:
            return int(raw) if raw is not None else 0
        except (TypeError, ValueError):
            return 0

    async def assert_within_limit(self, user_id: UUID) -> None:
        used = await self.used_today(user_id)
        if used >= self._limit:
            raise QuotaExceededError()

    async def add_tokens(self, user_id: UUID, tokens: int) -> None:
        if tokens <= 0:
            return
        key = self._key(user_id)
        try:
            await self._redis.incrby(key, tokens)
            await self._redis.expire(key, 2 * 24 * 3600)
        except RedisError as exc:
            logger.warning("quota_write_failed", extra={"error": type(exc).__name__})
