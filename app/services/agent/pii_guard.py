"""Agent PII guard: masking plus an encrypted, Redis-backed reverse map.

The map must survive a worker restart and be visible to another worker handling
``/agent/resume``, so it is stored in Redis (encrypted with a key derived from
``JWT_SECRET``), not only in process memory.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re

from cryptography.fernet import Fernet, InvalidToken
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.logging import get_logger
from app.schemas.contracts import PIIMaskingResult
from app.services.pii_guard import mask_text

logger = get_logger(__name__)

PERSON_RE = re.compile(r"\b[А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+){1,2}\b")
_MAP_PREFIX = "pii_map:agent:"


def _merge_placeholders(
    existing: dict[str, str],
    local: dict[str, str],
    text: str,
) -> str:
    """Renumber placeholders from a fresh ``mask_text`` call into the global map."""
    for local_placeholder, original in local.items():
        replacement = next((key for key, value in existing.items() if value == original), None)
        if replacement is None:
            label = local_placeholder.strip("[]").split("_", 1)[0]
            used = [
                int(key.strip("[]").rsplit("_", 1)[1])
                for key in existing
                if key.startswith(f"[{label}_")
            ]
            replacement = f"[{label}_{max(used, default=0) + 1}]"
            existing[replacement] = original
        text = text.replace(local_placeholder, replacement)
    return text


class AgentPiiGuard:
    def __init__(
        self,
        redis: Redis | None,
        *,
        secret: str,
        ttl_seconds: int = 3600,
    ) -> None:
        self._redis = redis
        self._ttl = ttl_seconds
        key = base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest())
        self._fernet = Fernet(key)

    @staticmethod
    def _key(thread_id: str) -> str:
        return f"{_MAP_PREFIX}{thread_id}"

    async def _load_map(self, thread_id: str) -> dict[str, str]:
        if self._redis is None:
            return {}
        try:
            raw = await self._redis.get(self._key(thread_id))
        except RedisError as exc:
            logger.warning("pii_map_read_failed", extra={"error": type(exc).__name__})
            return {}
        if raw is None:
            return {}
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        try:
            decrypted = self._fernet.decrypt(raw.encode())
            data = json.loads(decrypted)
        except (InvalidToken, ValueError, json.JSONDecodeError):
            logger.warning("pii_map_corrupted")
            return {}
        return {str(key): str(value) for key, value in data.items()}

    async def _save_map(self, thread_id: str, mapping: dict[str, str]) -> None:
        if self._redis is None or not mapping:
            return
        token = self._fernet.encrypt(
            json.dumps(mapping, ensure_ascii=False).encode("utf-8")
        ).decode("ascii")
        try:
            await self._redis.set(self._key(thread_id), token, ex=self._ttl)
        except RedisError as exc:
            logger.warning("pii_map_write_failed", extra={"error": type(exc).__name__})

    async def mask(self, text: str, *, thread_id: str) -> PIIMaskingResult:
        existing = await self._load_map(thread_id)
        base = mask_text(text)
        merged_text = _merge_placeholders(existing, base.mapping, base.text)

        detected = len(base.mapping)

        def _person(match: re.Match[str]) -> str:
            nonlocal detected
            original = match.group(0)
            replacement = next((key for key, value in existing.items() if value == original), None)
            if replacement is None:
                used = [
                    int(key.strip("[]").rsplit("_", 1)[1])
                    for key in existing
                    if key.startswith("[PERSON_")
                ]
                replacement = f"[PERSON_{max(used, default=0) + 1}]"
                existing[replacement] = original
                detected += 1
            return replacement

        merged_text = PERSON_RE.sub(_person, merged_text)
        await self._save_map(thread_id, existing)
        return PIIMaskingResult(
            masked_text=merged_text,
            placeholders_map=dict(existing),
            detected_entities_count=detected,
        )

    async def load_map(self, thread_id: str) -> dict[str, str]:
        return await self._load_map(thread_id)

    async def unmask(self, text: str, *, thread_id: str) -> str:
        mapping = await self._load_map(thread_id)
        for placeholder, original in mapping.items():
            text = text.replace(placeholder, original)
        return text

    async def clear(self, thread_id: str) -> None:
        if self._redis is None:
            return
        try:
            await self._redis.delete(self._key(thread_id))
        except RedisError as exc:
            logger.warning("pii_map_delete_failed", extra={"error": type(exc).__name__})
