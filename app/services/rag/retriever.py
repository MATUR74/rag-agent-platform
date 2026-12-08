"""Hybrid retrieval with tenant/ACL filtering performed inside SQL."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.repositories.chunk_repo import hybrid_search
from app.schemas.contracts import RetrievedChunk


class RAGRetriever:
    """Runs the Module 1 hybrid search under a tenant-scoped transaction."""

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
                # HNSW ef_search must be set inside the transaction; a larger
                # value trades latency for recall on the partial index.
                await session.execute(text("SET LOCAL hnsw.ef_search = 40"))
                return await hybrid_search(
                    session,
                    tenant_id=tenant_id,
                    user_roles=user_roles,
                    query_embedding=query_embedding,
                    query_text=query_text,
                    rrf_top_k=top_k,
                )
