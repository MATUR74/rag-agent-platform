"""PII masking for outbound LLM context.

Masking happens after data is read from the database and before any chunk is
sent to an external model. The placeholder map is stored in Redis (not only in
process memory) so it survives a process restart and can be dropped explicitly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from uuid import UUID

from redis.asyncio import Redis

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
    """Mask context and persist the reverse map in Redis with a TTL."""

    def __init__(self, redis: Redis | None, *, ttl_seconds: int = 3600) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    async def mask(self, text: str, *, trace_id: UUID) -> MaskedText:
        result = mask_text(text)
        if result.mapping and self._redis is not None:
            await self._redis.set(
                f"pii_map:{trace_id}",
                json.dumps(result.mapping, ensure_ascii=False),
                ex=self._ttl,
            )
        return result

    async def drop(self, trace_id: UUID) -> None:
        if self._redis is not None:
            await self._redis.delete(f"pii_map:{trace_id}")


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
