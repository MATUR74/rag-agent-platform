"""Shared fakes for RAG unit tests (no external services)."""

from __future__ import annotations

import fnmatch
from uuid import uuid4

from app.core.config import get_settings
from app.schemas.contracts import RetrievedChunk
from app.services.pii_guard import PiiMasker
from app.services.rag.cache import SemanticCache
from app.services.rag.service import RAGService


class FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.ttls: dict[str, int | None] = {}

    async def get(self, key: str) -> str | None:
        return self.data.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.data[key] = value
        self.ttls[key] = ex

    async def delete(self, key: str) -> None:
        self.data.pop(key, None)
        self.ttls.pop(key, None)

    async def keys(self, pattern: str = "*") -> list[str]:
        return [key for key in self.data if fnmatch.fnmatch(key, pattern)]


class FakeEmbedder:
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 767 for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * 767


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls = 0

    async def search(self, **kwargs) -> list[RetrievedChunk]:
        self.calls += 1
        return list(self.chunks)


class FakeReranker:
    def __init__(self, value: float = 0.9) -> None:
        self.value = value
        self.calls = 0

    async def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls += 1
        return [self.value for _ in texts]


class FakeGenerator:
    def __init__(self, answer: str = "Ответ [1]") -> None:
        self.answer = answer
        self.calls = 0
        self.last_context = ""
        self.last_question = ""

    async def stream(self, *, question: str, context: str):
        self.calls += 1
        self.last_question = question
        self.last_context = context
        for index in range(0, len(self.answer), 5):
            yield self.answer[index : index + 5]


def make_chunk(content: str = "Возврат за 14 дней") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_group_id=uuid4(),
        document_title="Политика",
        content=content,
        page_number=1,
        section_title="Возвраты",
        rrf_score=0.5,
        rerank_score=0.0,
    )


def make_service(
    *,
    retriever: FakeRetriever,
    reranker: FakeReranker | None = None,
    generator: FakeGenerator | None = None,
    redis: FakeRedis | None = None,
) -> RAGService:
    settings = get_settings().model_copy(
        update={
            "embedding_model": "test-embed",
            "reranker_threshold": 0.35,
            "rerank_top_k": 5,
            "retrieval_top_k": 10,
            "max_context_tokens": 1000,
            "cache_ttl_seconds": 60,
        }
    )
    return RAGService(
        retriever=retriever,  # type: ignore[arg-type]
        reranker=reranker or FakeReranker(),
        generator=generator or FakeGenerator(),
        cache=SemanticCache(redis),  # type: ignore[arg-type]
        embedder=FakeEmbedder(),
        masker=PiiMasker(redis, secret="test-secret"),  # type: ignore[arg-type]
        settings=settings,
        session_factory=None,  # type: ignore[arg-type]
    )
