"""Semantic cache keyed by tenant, ACL, knowledge-base version and query vector."""

from __future__ import annotations

import hashlib
import json
import struct
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.logging import get_logger
from app.schemas.contracts import AskResponse

logger = get_logger(__name__)

CACHE_PREFIX = "rag_cache"
KB_VERSION_PREFIX = "kb_version"


def acl_hash(roles: list[str]) -> str:
    """Stable hash of the effective role set (order independent)."""
    joined = ",".join(sorted(set(roles)))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def query_embedding_hash(embedding: list[float]) -> str:
    """Hash a lightly quantized query vector so equal questions hit the cache."""
    quantized = [round(float(value), 4) for value in embedding]
    packed = struct.pack(f"<{len(quantized)}f", *quantized)
    return hashlib.sha256(packed).hexdigest()


class SemanticCache:
    """Cache of complete ``AskResponse`` values with an explicit version check."""

    def __init__(self, redis: Redis | None, *, ttl_seconds: int = 3600) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    @property
    def enabled(self) -> bool:
        return self._redis is not None

    async def kb_version(self, tenant_id: UUID) -> int:
        if self._redis is None:
            return 0
        try:
            raw = await self._redis.get(f"{KB_VERSION_PREFIX}:{tenant_id}")
        except RedisError as exc:
            logger.warning("kb_version_read_failed", extra={"error": type(exc).__name__})
            return 0
        try:
            return int(raw) if raw is not None else 0
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def key(
        *,
        tenant_id: UUID,
        roles: list[str],
        kb_version: int,
        embedding: list[float],
    ) -> str:
        return (
            f"{CACHE_PREFIX}:{tenant_id}:{acl_hash(roles)}:"
            f"{kb_version}:{query_embedding_hash(embedding)}"
        )

    async def get(
        self,
        *,
        tenant_id: UUID,
        roles: list[str],
        kb_version: int,
        embedding: list[float],
    ) -> AskResponse | None:
        if self._redis is None:
            return None
        key = self.key(
            tenant_id=tenant_id,
            roles=roles,
            kb_version=kb_version,
            embedding=embedding,
        )
        try:
            raw = await self._redis.get(key)
        except RedisError as exc:
            logger.warning("cache_read_failed", extra={"error": type(exc).__name__})
            return None
        if raw is None:
            return None
        try:
            envelope = json.loads(raw)
            stored_version = int(envelope["kb_version"])
            if stored_version != kb_version:
                return None
            response = AskResponse.model_validate(envelope["response"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            logger.warning("cache_value_invalid")
            return None
        return response.model_copy(update={"cached": True})

    async def set(
        self,
        *,
        tenant_id: UUID,
        roles: list[str],
        kb_version: int,
        embedding: list[float],
        response: AskResponse,
    ) -> None:
        if self._redis is None:
            return
        key = self.key(
            tenant_id=tenant_id,
            roles=roles,
            kb_version=kb_version,
            embedding=embedding,
        )
        envelope = {
            "kb_version": kb_version,
            "response": response.model_dump(mode="json"),
        }
        try:
            await self._redis.set(
                key,
                json.dumps(envelope, ensure_ascii=False),
                ex=self._ttl,
            )
        except RedisError as exc:
            logger.warning("cache_write_failed", extra={"error": type(exc).__name__})
