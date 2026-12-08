"""Agent PII guard: masking, encrypted map and restoration."""

from __future__ import annotations

import json

import pytest
from app.services.agent.pii_guard import AgentPiiGuard

from tests.rag_fakes import FakeRedis


@pytest.mark.asyncio
async def test_phone_and_person_are_masked_and_restored() -> None:
    redis = FakeRedis()
    guard = AgentPiiGuard(redis, secret="unit-secret", ttl_seconds=60)  # type: ignore[arg-type]
    text = "Иванов Иван Иванович, телефон +7 999 123-45-67"
    result = await guard.mask(text, thread_id="thread-1")

    assert "Иванов" not in result.masked_text
    assert "+7 999" not in result.masked_text
    assert "[PERSON_1]" in result.masked_text
    assert "[PHONE_1]" in result.masked_text
    assert result.detected_entities_count == 2

    restored = await guard.unmask(result.masked_text, thread_id="thread-1")
    assert restored == text


@pytest.mark.asyncio
async def test_map_is_encrypted_in_redis() -> None:
    redis = FakeRedis()
    guard = AgentPiiGuard(redis, secret="unit-secret")  # type: ignore[arg-type]
    await guard.mask("звони +7 999 123-45-67", thread_id="thread-2")

    stored = next(iter(redis.data.values()))
    assert "+7 999" not in stored
    assert "PHONE_1" not in stored
    with pytest.raises(json.JSONDecodeError):
        json.loads(stored)


@pytest.mark.asyncio
async def test_placeholders_continue_across_calls() -> None:
    redis = FakeRedis()
    guard = AgentPiiGuard(redis, secret="unit-secret")  # type: ignore[arg-type]
    first = await guard.mask("+7 999 111-11-11", thread_id="thread-3")
    second = await guard.mask("+7 999 222-22-22", thread_id="thread-3")
    assert "[PHONE_1]" in first.masked_text
    assert "[PHONE_2]" in second.masked_text
    assert len(second.placeholders_map) == 2

    restored = await guard.unmask(second.masked_text, thread_id="thread-3")
    assert restored == "+7 999 222-22-22"


@pytest.mark.asyncio
async def test_same_value_reuses_placeholder() -> None:
    redis = FakeRedis()
    guard = AgentPiiGuard(redis, secret="unit-secret")  # type: ignore[arg-type]
    first = await guard.mask("+7 999 123-45-67", thread_id="thread-4")
    second = await guard.mask("снова +7 999 123-45-67", thread_id="thread-4")
    assert first.masked_text.count("[PHONE_1]") == 1
    assert second.masked_text.count("[PHONE_1]") == 1
    assert len(second.placeholders_map) == 1


@pytest.mark.asyncio
async def test_clear_removes_the_map() -> None:
    redis = FakeRedis()
    guard = AgentPiiGuard(redis, secret="unit-secret")  # type: ignore[arg-type]
    await guard.mask("+7 999 123-45-67", thread_id="thread-5")
    assert redis.data
    await guard.clear("thread-5")
    assert redis.data == {}
