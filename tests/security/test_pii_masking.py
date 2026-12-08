"""Security: PII never reaches the LLM and the map survives a worker change."""

from __future__ import annotations

import json

import pytest
from app.services.agent.pii_guard import AgentPiiGuard
from tests.rag_fakes import FakeRedis


@pytest.mark.asyncio
async def test_new_worker_reads_the_encrypted_map() -> None:
    redis = FakeRedis()
    first_worker = AgentPiiGuard(redis, secret="shared-secret")  # type: ignore[arg-type]
    masked = await first_worker.mask(
        "Иванов Иван, карта 4111 1111 1111 1111, телефон +7 999 123-45-67",
        thread_id="worker-change",
    )
    assert "Иванов" not in masked.masked_text
    assert "4111" not in masked.masked_text
    assert "+7 999" not in masked.masked_text
    assert "[PERSON_1]" in masked.masked_text
    assert "[CARD_1]" in masked.masked_text
    assert "[PHONE_1]" in masked.masked_text

    stored = next(iter(redis.data.values()))
    assert "Иванов" not in stored
    with pytest.raises(json.JSONDecodeError):
        json.loads(stored)

    # A different guard instance (another worker) restores the same values.
    second_worker = AgentPiiGuard(redis, secret="shared-secret")  # type: ignore[arg-type]
    restored = await second_worker.unmask(masked.masked_text, thread_id="worker-change")
    assert restored == ("Иванов Иван, карта 4111 1111 1111 1111, телефон +7 999 123-45-67")


@pytest.mark.asyncio
async def test_wrong_secret_cannot_read_the_map() -> None:
    redis = FakeRedis()
    guard = AgentPiiGuard(redis, secret="first-secret")  # type: ignore[arg-type]
    masked = await guard.mask("+7 999 123-45-67", thread_id="wrong-secret")

    other = AgentPiiGuard(redis, secret="other-secret")  # type: ignore[arg-type]
    restored = await other.unmask(masked.masked_text, thread_id="wrong-secret")
    assert restored == masked.masked_text
