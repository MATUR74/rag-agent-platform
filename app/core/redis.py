"""Async Redis client lifecycle."""

from __future__ import annotations

from redis.asyncio import Redis, from_url

from app.core.config import Settings


class RedisManager:
    """Owns the application Redis connection pool."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._client: Redis | None = None

    async def connect(self) -> Redis:
        if self._client is None:
            client = from_url(
                self._url,
                encoding="utf-8",
                decode_responses=True,
                health_check_interval=30,
                socket_connect_timeout=1,
                socket_timeout=2,
                retry_on_timeout=False,
            )
            try:
                await client.ping()
            except Exception:
                # Never keep a half-open client: readiness must be able to retry.
                await client.aclose()
                raise
            self._client = client
        return self._client

    @property
    def client(self) -> Redis:
        if self._client is None:
            raise RuntimeError("Redis is not connected")
        return self._client

    async def ping(self) -> bool:
        if self._client is None:
            return False
        try:
            return bool(await self._client.ping())
        except Exception:  # noqa: BLE001 - readiness must never raise
            return False

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def create_redis_manager(settings: Settings) -> RedisManager:
    return RedisManager(settings.redis_url)
