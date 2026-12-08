"""Embedder: hashing, deduplication, batching and dimension checks."""

from __future__ import annotations

from uuid import uuid4

import pytest
from app.core.config import Settings
from app.schemas.contracts import ChunkDraft
from app.services.ingestion.embedder import (
    EmbeddingError,
    content_hash,
    embed_chunks,
)


class FakeProvider:
    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(len(text))] + [0.0] * (self.dim - 1) for text in texts]


def _settings(*, batch_size: int = 32) -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        gemini_api_key="test",
        embedding_model="test-embed",
        embedding_batch_size=batch_size,
    )


def _draft(text: str) -> ChunkDraft:
    return ChunkDraft(content=text, page_number=1, section_title="s", acl=["all"])


def test_content_hash_is_sha256_hex() -> None:
    digest = content_hash("текст")
    assert len(digest) == 64
    assert int(digest, 16) >= 0


@pytest.mark.asyncio
async def test_duplicate_texts_are_embedded_once() -> None:
    provider = FakeProvider()
    drafts = [_draft("одинаковый текст"), _draft("одинаковый текст")]
    payloads = await embed_chunks(
        tenant_id=uuid4(),
        document_id=uuid4(),
        version=1,
        drafts=drafts,
        provider=provider,
        settings=_settings(),
    )
    assert len(payloads) == 2
    assert len(provider.calls) == 1
    assert provider.calls[0] == ["одинаковый текст"]
    assert payloads[0].embedding == payloads[1].embedding
    assert payloads[0].content_hash == payloads[1].content_hash
    assert payloads[0].is_active is False


@pytest.mark.asyncio
async def test_cached_vectors_do_not_call_the_provider() -> None:
    provider = FakeProvider()
    text = "текст уже посчитан"
    cached = {content_hash(text): [0.5] * 768}
    payloads = await embed_chunks(
        tenant_id=uuid4(),
        document_id=uuid4(),
        version=1,
        drafts=[_draft(text)],
        provider=provider,
        settings=_settings(),
        cached=cached,
    )
    assert provider.calls == []
    assert payloads[0].embedding == [0.5] * 768


@pytest.mark.asyncio
async def test_batches_respect_embedding_batch_size() -> None:
    provider = FakeProvider()
    drafts = [_draft(f"уникальный текст {index}") for index in range(5)]
    await embed_chunks(
        tenant_id=uuid4(),
        document_id=uuid4(),
        version=1,
        drafts=drafts,
        provider=provider,
        settings=_settings(batch_size=2),
    )
    assert [len(call) for call in provider.calls] == [2, 2, 1]


@pytest.mark.asyncio
async def test_wrong_dimension_is_rejected() -> None:
    provider = FakeProvider(dim=3)
    with pytest.raises(EmbeddingError):
        await embed_chunks(
            tenant_id=uuid4(),
            document_id=uuid4(),
            version=1,
            drafts=[_draft("текст")],
            provider=provider,
            settings=_settings(),
        )
