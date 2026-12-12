"""RAG service: retrieval, reranking, semantic cache and streamed answers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.logging import get_logger
from app.core.telemetry import Telemetry
from app.db.repositories.audit_repo import log_action
from app.schemas.contracts import (
    AskResponse,
    AuditActionType,
    RetrievalResult,
    SSEStreamEvent,
)
from app.services.ingestion.embedder import EmbeddingProvider
from app.services.pii_guard import PiiMasker, StreamUnmasker
from app.services.rag.cache import SemanticCache
from app.services.rag.generator import (
    REFUSAL_TEXT,
    AnswerGenerator,
    build_citations,
    build_context,
)
from app.services.rag.reranker import Reranker
from app.services.rag.retriever import RAGRetriever

logger = get_logger(__name__)


@dataclass
class RAGService:
    retriever: RAGRetriever
    reranker: Reranker
    generator: AnswerGenerator
    cache: SemanticCache
    embedder: EmbeddingProvider
    masker: PiiMasker
    settings: Settings
    session_factory: async_sessionmaker[AsyncSession]
    telemetry: Telemetry | None = None

    @asynccontextmanager
    async def _span(self, name: str, trace_id: UUID, **metadata: object):
        if self.telemetry is None:
            yield None
            return
        async with self.telemetry.span(name, trace_id=trace_id, metadata=dict(metadata)) as span:
            yield span

    @staticmethod
    def _update_span(span: Any, **metadata: object) -> None:
        """Attach outcome metadata to the root span; never fail the request."""
        if span is None:
            return
        try:
            span.update(metadata=metadata)
        except Exception as exc:  # noqa: BLE001 - tracing is optional
            logger.debug("span_update_failed", extra={"error": type(exc).__name__})

    async def retrieve_and_rerank(
        self,
        *,
        tenant_id: UUID,
        user_roles: list[str],
        query: str,
        trace_id: UUID,
    ) -> RetrievalResult:
        async with self._span("rag.embed", trace_id, tenant_id=str(tenant_id)):
            embedding = await self.embedder.embed_query(query)
        return await self._retrieve_with_embedding(
            tenant_id=tenant_id,
            user_roles=user_roles,
            query=query,
            embedding=embedding,
            trace_id=trace_id,
        )

    async def _retrieve_with_embedding(
        self,
        *,
        tenant_id: UUID,
        user_roles: list[str],
        query: str,
        embedding: list[float],
        trace_id: UUID,
    ) -> RetrievalResult:
        async with self._span(
            "rag.search",
            trace_id,
            tenant_id=str(tenant_id),
            top_k=self.settings.retrieval_top_k,
        ):
            candidates = await self.retriever.search(
                tenant_id=tenant_id,
                user_roles=user_roles,
                query_text=query,
                query_embedding=embedding,
                top_k=self.settings.retrieval_top_k,
            )
        if not candidates:
            return RetrievalResult(chunks=[], max_score=0.0, is_confident=False)

        async with self._span("rag.rerank", trace_id, candidates=len(candidates)):
            probabilities = await self.reranker.score(
                query, [chunk.content for chunk in candidates]
            )
        if len(probabilities) != len(candidates):
            logger.error("reranker_size_mismatch")
            return RetrievalResult(chunks=[], max_score=0.0, is_confident=False)

        scored = [
            chunk.model_copy(update={"rerank_score": probability})
            for chunk, probability in zip(candidates, probabilities, strict=True)
        ]
        scored.sort(key=lambda chunk: chunk.rerank_score, reverse=True)
        top = scored[: self.settings.rerank_top_k]
        max_score = max(chunk.rerank_score for chunk in top)
        if max_score < self.settings.reranker_threshold:
            # Honesty threshold: the LLM must not be called for weak matches.
            return RetrievalResult(chunks=[], max_score=max_score, is_confident=False)
        return RetrievalResult(chunks=top, max_score=max_score, is_confident=True)

    async def ask_stream(
        self,
        *,
        tenant_id: UUID,
        user_id: UUID,
        user_roles: list[str],
        query: str,
        trace_id: UUID,
        use_cache: bool = True,
    ) -> AsyncIterator[SSEStreamEvent]:
        """Stream an answer inside one root span so the trace reads as a tree."""
        async with self._span(
            "rag.answer",
            trace_id,
            tenant_id=str(tenant_id),
            cache_enabled=bool(use_cache),
        ) as span:
            async for event in self._ask_stream_inner(
                tenant_id=tenant_id,
                user_id=user_id,
                user_roles=user_roles,
                query=query,
                trace_id=trace_id,
                use_cache=use_cache,
                span=span,
            ):
                yield event

    async def _ask_stream_inner(
        self,
        *,
        tenant_id: UUID,
        user_id: UUID,
        user_roles: list[str],
        query: str,
        trace_id: UUID,
        use_cache: bool,
        span: Any,
    ) -> AsyncIterator[SSEStreamEvent]:
        kb_version = await self.cache.kb_version(tenant_id)
        async with self._span("rag.embed", trace_id, tenant_id=str(tenant_id)):
            embedding = await self.embedder.embed_query(query)

        if use_cache and self.cache.enabled:
            cached = await self.cache.get(
                tenant_id=tenant_id,
                roles=user_roles,
                kb_version=kb_version,
                embedding=embedding,
            )
            if cached is not None:
                self._update_span(
                    span,
                    cached=True,
                    grounded=cached.grounded,
                    chunks=len(cached.citations),
                )
                for piece in _split_for_stream(cached.answer):
                    yield SSEStreamEvent(event="token", data=piece)
                yield SSEStreamEvent(event="citations", data=cached.citations)
                yield SSEStreamEvent(event="done", data=None)
                await self._audit(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    trace_id=trace_id,
                    grounded=cached.grounded,
                    cached=True,
                    chunks=len(cached.citations),
                    max_score=None,
                )
                return

        retrieval = await self._retrieve_with_embedding(
            tenant_id=tenant_id,
            user_roles=user_roles,
            query=query,
            embedding=embedding,
            trace_id=trace_id,
        )
        if not retrieval.is_confident:
            self._update_span(
                span,
                refused=True,
                reason="below_threshold",
                max_score=retrieval.max_score,
            )
            response = AskResponse(
                answer=REFUSAL_TEXT,
                citations=[],
                grounded=False,
                cached=False,
                trace_id=trace_id,
            )
            await self.cache.set(
                tenant_id=tenant_id,
                roles=user_roles,
                kb_version=kb_version,
                embedding=embedding,
                response=response,
            )
            await self._audit(
                tenant_id=tenant_id,
                user_id=user_id,
                trace_id=trace_id,
                grounded=False,
                cached=False,
                chunks=0,
                max_score=retrieval.max_score,
            )
            yield SSEStreamEvent(event="token", data=REFUSAL_TEXT)
            yield SSEStreamEvent(event="done", data=None)
            return

        bundle = await build_context(
            retrieval.chunks,
            masker=self.masker,
            trace_id=trace_id,
            max_tokens=self.settings.max_context_tokens,
            chars_per_token=self.settings.chunk_chars_per_token,
        )
        if not bundle.chunks:
            # Nothing survived the context budget: treat as "no information".
            self._update_span(span, refused=True, reason="empty_context")
            yield SSEStreamEvent(event="token", data=REFUSAL_TEXT)
            yield SSEStreamEvent(event="done", data=None)
            return

        unmasker = StreamUnmasker(bundle.mapping)
        parts: list[str] = []
        async with self._span(
            "rag.generate",
            trace_id,
            chunks=len(bundle.chunks),
            pii_masked=bundle.pii_masked,
        ):
            try:
                async for token in self.generator.stream(question=query, context=bundle.text):
                    restored = unmasker.feed(token)
                    if restored:
                        parts.append(restored)
                        yield SSEStreamEvent(event="token", data=restored)
                tail = unmasker.flush()
                if tail:
                    parts.append(tail)
                    yield SSEStreamEvent(event="token", data=tail)
            finally:
                if bundle.pii_masked:
                    await self.masker.drop(trace_id)

        answer = "".join(parts).strip()
        citations = build_citations(answer, bundle.chunks)
        self._update_span(
            span,
            refused=False,
            grounded=True,
            chunks=len(bundle.chunks),
            cited=len(citations),
            max_score=retrieval.max_score,
            pii_masked=bundle.pii_masked,
        )
        response = AskResponse(
            answer=answer,
            citations=citations,
            grounded=True,
            cached=False,
            trace_id=trace_id,
        )
        if not bundle.pii_masked:
            await self.cache.set(
                tenant_id=tenant_id,
                roles=user_roles,
                kb_version=kb_version,
                embedding=embedding,
                response=response,
            )
        await self._audit(
            tenant_id=tenant_id,
            user_id=user_id,
            trace_id=trace_id,
            grounded=True,
            cached=False,
            chunks=len(bundle.chunks),
            max_score=retrieval.max_score,
        )
        yield SSEStreamEvent(event="citations", data=citations)
        yield SSEStreamEvent(event="done", data=None)

    async def _audit(
        self,
        *,
        tenant_id: UUID,
        user_id: UUID,
        trace_id: UUID,
        grounded: bool,
        cached: bool,
        chunks: int,
        max_score: float | None,
    ) -> None:
        details: dict[str, object] = {
            "grounded": grounded,
            "cached": cached,
            "chunks": chunks,
        }
        if max_score is not None:
            details["max_score"] = round(float(max_score), 4)
        try:
            async with self.session_factory() as session:
                async with session.begin():
                    await session.execute(
                        text("SELECT set_config('app.current_tenant_id', :tid, true)"),
                        {"tid": str(tenant_id)},
                    )
                    await log_action(
                        session,
                        tenant_id=tenant_id,
                        user_id=user_id,
                        trace_id=trace_id,
                        action=AuditActionType.ASK_QUERY,
                        details=details,
                    )
        except Exception as exc:  # noqa: BLE001 - audit must not break answers
            logger.error("audit_write_failed", extra={"error": type(exc).__name__})


def _split_for_stream(text: str, size: int = 80) -> list[str]:
    if not text:
        return [""]
    return [text[index : index + size] for index in range(0, len(text), size)]
