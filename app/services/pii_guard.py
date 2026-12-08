"""PII masking for outbound LLM context.

Masking happens after data is read from the database and before any chunk is
sent to an external model. The placeholder map is stored in Redis (not only in
process memory) so it survives a process restart and can be dropped explicitly,
and it is encrypted with a key derived from ``JWT_SECRET`` so the Redis dataset
never holds raw phones, cards or e-mails.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.crypto import build_fernet
from app.core.logging import get_logger

logger = get_logger(__name__)

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
PLACEHOLDER_RE = re.compile(r"\[[A-Z]+_\d+\]")
_PARTIAL_PLACEHOLDER_RE = re.compile(r"\[[A-Z0-9_]*$")


@dataclass
class MaskedText:
    text: str
    mapping: dict[str, str] = field(default_factory=dict)

    @property
    def masked(self) -> bool:
        return bool(self.mapping)


def mask_text(text: str) -> MaskedText:
    """Replace phones, cards and emails with stable placeholders."""
    mapping: dict[str, str] = {}

    def _replace(pattern: re.Pattern[str], label: str, source: str) -> str:
        def _sub(match: re.Match[str]) -> str:
            original = match.group(0)
            for placeholder, value in mapping.items():
                if value == original:
                    return placeholder
            index = sum(1 for key in mapping if key.startswith(f"[{label}_")) + 1
            placeholder = f"[{label}_{index}]"
            mapping[placeholder] = original
            return placeholder

        return pattern.sub(_sub, source)

    masked = _replace(EMAIL_RE, "EMAIL", text)
    masked = _replace(PHONE_RE, "PHONE", masked)
    masked = _replace(CARD_RE, "CARD", masked)
    return MaskedText(text=masked, mapping=mapping)


class PiiMasker:
    """Mask context and persist the encrypted reverse map in Redis with a TTL.

    The stored copy is a backup for post-mortems and worker hand-off, never the
    primary source: the current request keeps the plaintext mapping in memory.
    It is encrypted with a key derived from ``JWT_SECRET`` so the Redis dataset
    (including the append-only file) never contains raw phones, cards or e-mails.
    """

    def __init__(
        self,
        redis: Redis | None,
        *,
        ttl_seconds: int = 3600,
        secret: str | None = None,
    ) -> None:
        if redis is not None and not secret:
            raise ValueError("secret is required when a Redis client is configured")
        self._redis = redis
        self._ttl = ttl_seconds
        self._fernet = build_fernet(secret) if secret else None

    async def mask(self, text: str, *, trace_id: UUID) -> MaskedText:
        result = mask_text(text)
        if result.mapping:
            await self._store(trace_id, result.mapping)
        return result

    async def _store(self, trace_id: UUID, mapping: dict[str, str]) -> None:
        client = self._redis
        if client is None:
            return
        payload = json.dumps(mapping, ensure_ascii=False).encode("utf-8")
        value = (
            self._fernet.encrypt(payload).decode("ascii")
            if self._fernet is not None
            else payload.decode("utf-8")
        )
        try:
            await client.set(f"pii_map:{trace_id}", value, ex=self._ttl)
        except RedisError as exc:
            # The map is a backup copy: losing it must not fail the answer.
            logger.warning("pii_map_write_failed", extra={"error": type(exc).__name__})

    async def drop(self, trace_id: UUID) -> None:
        client = self._redis
        if client is None:
            return
        try:
            await client.delete(f"pii_map:{trace_id}")
        except RedisError as exc:
            logger.warning("pii_map_delete_failed", extra={"error": type(exc).__name__})


class StreamUnmasker:
    """Restore placeholders in a token stream without splitting them."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = mapping
        self._buffer = ""

    def feed(self, token: str) -> str:
        self._buffer += token
        output: list[str] = []
        while self._buffer:
            match = PLACEHOLDER_RE.search(self._buffer)
            if match is not None:
                output.append(self._buffer[: match.start()])
                output.append(self._mapping.get(match.group(0), match.group(0)))
                self._buffer = self._buffer[match.end() :]
                continue
            partial = _PARTIAL_PLACEHOLDER_RE.search(self._buffer)
            if partial is not None:
                if partial.start() > 0:
                    output.append(self._buffer[: partial.start()])
                    self._buffer = self._buffer[partial.start() :]
                break
            output.append(self._buffer)
            self._buffer = ""
        return "".join(output)

    def flush(self) -> str:
        rest = self._buffer
        self._buffer = ""
        return PLACEHOLDER_RE.sub(
            lambda match: self._mapping.get(match.group(0), match.group(0)), rest
        )
