"""Security: below the 0.35 probability threshold the LLM is never called."""

from __future__ import annotations

from uuid import uuid4

import pytest
from app.services.rag.generator import REFUSAL_TEXT
from tests.rag_fakes import (
    FakeGenerator,
    FakeReranker,
    FakeRetriever,
    make_chunk,
    make_service,
)


@pytest.mark.asyncio
async def test_low_score_refuses_without_generation() -> None:
    generator = FakeGenerator()
    service = make_service(
        retriever=FakeRetriever([make_chunk()]),
        reranker=FakeReranker(0.34),
        generator=generator,
    )
    events = [
        event
        async for event in service.ask_stream(
            tenant_id=uuid4(),
            user_id=uuid4(),
            user_roles=["all"],
            query="как сварить борщ",
            trace_id=uuid4(),
        )
    ]
    assert generator.calls == 0
    assert [event.data for event in events if event.event == "token"] == [REFUSAL_TEXT]


@pytest.mark.asyncio
async def test_confident_match_calls_generation() -> None:
    generator = FakeGenerator("Ответ [1]")
    service = make_service(
        retriever=FakeRetriever([make_chunk()]),
        reranker=FakeReranker(0.35),
        generator=generator,
    )
    events = [
        event
        async for event in service.ask_stream(
            tenant_id=uuid4(),
            user_id=uuid4(),
            user_roles=["all"],
            query="возврат",
            trace_id=uuid4(),
        )
    ]
    assert generator.calls == 1
    assert any(event.event == "citations" for event in events)
