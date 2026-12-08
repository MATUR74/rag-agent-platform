"""Reranker probability scale and the 0.35 honesty threshold."""

from __future__ import annotations

from uuid import uuid4

import pytest
from app.services.rag.generator import REFUSAL_TEXT
from app.services.rag.reranker import sigmoid

from tests.rag_fakes import (
    FakeGenerator,
    FakeReranker,
    FakeRetriever,
    make_chunk,
    make_service,
)


def test_sigmoid_is_a_probability() -> None:
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert 0.0 < sigmoid(-10.0) < 0.001
    assert 0.999 < sigmoid(10.0) < 1.0


@pytest.mark.asyncio
async def test_confident_result_keeps_top_chunks() -> None:
    service = make_service(
        retriever=FakeRetriever([make_chunk("a"), make_chunk("b"), make_chunk("c")]),
        reranker=FakeReranker(0.9),
    )
    result = await service.retrieve_and_rerank(
        tenant_id=uuid4(),
        user_roles=["all"],
        query="возврат",
        trace_id=uuid4(),
    )
    assert result.is_confident is True
    assert result.max_score == pytest.approx(0.9)
    assert len(result.chunks) == 3
    assert all(0.0 <= chunk.rerank_score <= 1.0 for chunk in result.chunks)


@pytest.mark.asyncio
async def test_low_score_returns_empty_chunks() -> None:
    service = make_service(
        retriever=FakeRetriever([make_chunk()]),
        reranker=FakeReranker(0.2),
    )
    result = await service.retrieve_and_rerank(
        tenant_id=uuid4(),
        user_roles=["all"],
        query="как сварить борщ",
        trace_id=uuid4(),
    )
    assert result.is_confident is False
    assert result.chunks == []
    assert result.max_score == pytest.approx(0.2)


@pytest.mark.asyncio
async def test_refusal_does_not_call_the_llm() -> None:
    generator = FakeGenerator()
    service = make_service(
        retriever=FakeRetriever([make_chunk()]),
        reranker=FakeReranker(0.1),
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
    tokens = [event.data for event in events if event.event == "token"]
    assert tokens == [REFUSAL_TEXT]
    assert events[-1].event == "done"


@pytest.mark.asyncio
async def test_confident_answer_streams_tokens_and_citations() -> None:
    chunk = make_chunk("Возврат за 14 дней")
    generator = FakeGenerator("Возврат за 14 дней [1]")
    service = make_service(
        retriever=FakeRetriever([chunk]),
        reranker=FakeReranker(0.95),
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
    events_by_type = {}
    for event in events:
        events_by_type.setdefault(event.event, []).append(event.data)
    assert generator.calls == 1
    assert "".join(events_by_type["token"]) == "Возврат за 14 дней [1]"
    citations = events_by_type["citations"][0]
    assert len(citations) == 1
    assert citations[0].document_id == chunk.document_id
    assert events[-1].event == "done"
