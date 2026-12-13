"""Hybrid retrieval with tenant/ACL filtering performed inside SQL."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.logging import get_logger
from app.db.repositories.chunk_repo import hybrid_search_with_stats
from app.schemas.contracts import RetrievedChunk

logger = get_logger(__name__)


class RAGRetriever:
    """Runs the hybrid search under a tenant-scoped transaction."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings

    async def search(
        self,
        *,
        tenant_id: UUID,
        user_roles: list[str],
        query_text: str,
        query_embedding: list[float],
        top_k: int = 20,
    ) -> list[RetrievedChunk]:
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(
                    text("SELECT set_config('app.current_tenant_id', :tid, true)"),
                    {"tid": str(tenant_id)},
                )
                # The HNSW knobs belong to the transaction: ``set_config`` is
                # used because ``SET`` does not accept bind parameters. Without
                # these lines the values come from pgvector's defaults, which
                # were measured to return empty pages on a filtered graph.
                await session.execute(
                    text("SELECT set_config('hnsw.ef_search', :ef, true)"),
                    {"ef": str(self._settings.hnsw_ef_search)},
                )
                if self._settings.hnsw_iterative_scan:
                    await session.execute(
                        text("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
                    )
                    await session.execute(
                        text("SELECT set_config('hnsw.max_scan_tuples', :tuples, true)"),
                        {"tuples": str(self._settings.hnsw_max_scan_tuples)},
                    )
                chunks, stats = await hybrid_search_with_stats(
                    session,
                    tenant_id=tenant_id,
                    user_roles=user_roles,
                    query_embedding=query_embedding,
                    query_text=query_text,
                    rrf_top_k=top_k,
                )

        if stats.vector_short:
            # The fused answer may look complete because full-text results fill
            # the page; the missing vector candidates show up here and nowhere
            # else. Treat it as an event, not as normal operation.
            logger.warning(
                "retrieval_vector_branch_short",
                extra={
                    "tenant_id": str(tenant_id),
                    "vector_hits": stats.vector_hits,
                    "vector_top_k": stats.vector_top_k,
                    "fts_hits": stats.fts_hits,
                    "rrf_top_k": stats.rrf_top_k,
                    "returned": stats.returned,
                    "ef_search": self._settings.hnsw_ef_search,
                    "iterative_scan": self._settings.hnsw_iterative_scan,
                },
            )
        return chunks
