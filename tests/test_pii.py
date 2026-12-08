"""PII masking and streaming unmasking."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest
from app.services.pii_guard import (
    PiiMasker,
    StreamUnmasker,
    mask_text,
)

from tests.rag_fakes import FakeRedis


def test_phone_card_and_email_are_masked() -> None:
    result = mask_text(
        "Телефон +7 999 123-45-67, карта 4111 1111 1111 1111, почта ivan@example.com"
    )
    assert "+7 999" not in result.text
    assert "4111 1111" not in result.text
    assert "ivan@example.com" not in result.text
    assert "[PHONE_1]" in result.text
    assert "[CARD_1]" in result.text
    assert "[EMAIL_1]" in result.text
    assert len(result.mapping) == 3


def test_same_value_reuses_the_placeholder() -> None:
    result = mask_text("+7 999 123-45-67 и снова +7 999 123-45-67")
    assert result.text.count("[PHONE_1]") == 2
    assert len(result.mapping) == 1


def test_stream_unmasker_handles_split_placeholders() -> None:
    mapping = {"[PHONE_1]": "+7 999 123-45-67"}
    unmasker = StreamUnmasker(mapping)
    pieces = ["Звони ", "[PH", "ONE", "_1", "] сейчас"]
    restored = "".join(unmasker.feed(piece) for piece in pieces)
    restored += unmasker.flush()
    assert restored == "Звони +7 999 123-45-67 сейчас"


def test_stream_unmasker_flushes_unfinished_bracket_text() -> None:
    unmasker = StreamUnmasker({})
    assert unmasker.feed("обычный [PH") == "обычный "
    assert unmasker.flush() == "[PH"


@pytest.mark.asyncio
async def test_mapping_is_persisted_in_redis_and_dropped() -> None:
    redis = FakeRedis()
    masker = PiiMasker(redis, ttl_seconds=60, secret="test-secret")  # type: ignore[arg-type]
    trace_id = uuid4()
    result = await masker.mask("звони +7 999 123-45-67", trace_id=trace_id)
    assert result.masked is True
    key = f"pii_map:{trace_id}"
    assert key in redis.data
    assert redis.ttls[key] == 60
    await masker.drop(trace_id)
    assert key not in redis.data


@pytest.mark.asyncio
async def test_persisted_mapping_is_encrypted() -> None:
    redis = FakeRedis()
    masker = PiiMasker(redis, ttl_seconds=60, secret="shared-secret")  # type: ignore[arg-type]
    trace_id = uuid4()
    await masker.mask("звони +7 999 123-45-67, карта 4111 1111 1111 1111", trace_id=trace_id)
    stored = redis.data[f"pii_map:{trace_id}"]
    if isinstance(stored, bytes):
        stored = stored.decode("utf-8")
    assert "+7 999" not in stored
    assert "4111" not in stored
    assert "[PHONE_1]" not in stored
    with pytest.raises(json.JSONDecodeError):
        json.loads(stored)


def test_redis_without_secret_is_rejected() -> None:
    with pytest.raises(ValueError):
        PiiMasker(FakeRedis(), secret=None)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_masking_without_redis_still_works() -> None:
    masker = PiiMasker(None)
    result = await masker.mask("звони +7 999 123-45-67", trace_id=uuid4())
    assert "[PHONE_1]" in result.text
    await masker.drop(uuid4())
