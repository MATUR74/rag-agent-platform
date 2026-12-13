"""Chunk repository: hybrid retrieval and Blue/Green activation."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.chunk import Chunk
from app.db.models.document import Document
from app.schemas.contracts import ChunkPayload, RetrievedChunk


def _vector_literal(embedding: list[float]) -> str:
    """Render a Python vector as pgvector's text representation."""
    return "[" + ",".join(f"{value:.8f}" for value in embedding) + "]"


@dataclass(frozen=True, slots=True)
class SearchStats:
    """How many rows each branch of the hybrid query produced.

    ``vector_hits`` below the fused page size means HNSW stopped before the
    tenant/ACL filter produced enough candidates to fill a page. The fused
    result may still look healthy because the full-text branch fills the page,
    so this is the only place where the shortfall is visible.
    """

    vector_hits: int
    vector_top_k: int
    fts_hits: int
    rrf_top_k: int
    returned: int

    @property
    def vector_short(self) -> bool:
        """Whether fewer vector candidates arrived than a full page can use.

        Comparing with ``vector_top_k`` alone would fire on any corpus smaller
        than the candidate list; a page needs ``rrf_top_k`` candidates, not
        ``vector_top_k``.
        """
        return self.vector_hits < min(self.vector_top_k, self.rrf_top_k)


# ``MATERIALIZED`` is not decoration: the final SELECT reads each branch twice
# (once for the fusion, once for the row count), and without it the planner is
# free to run the ANN scan a second time just to count its own output.
_HYBRID_SEARCH_SQL = text(
    """
    WITH vec AS MATERIALIZED (
      SELECT id, 1 - (embedding <=> CAST(:emb AS vector)) AS sim
      FROM chunks
      WHERE tenant_id = :tid
        AND acl && CAST(:roles AS text[])
        AND is_active = TRUE
      ORDER BY embedding <=> CAST(:emb AS vector)
      LIMIT :vtop
    ),
    fts AS MATERIALIZED (
      SELECT id, ts_rank_cd(tsv, websearch_to_tsquery('russian', :q)) AS rank
      FROM chunks
      WHERE tenant_id = :tid
        AND acl && CAST(:roles AS text[])
        AND is_active = TRUE
        AND tsv @@ websearch_to_tsquery('russian', :q)
      ORDER BY rank DESC
      LIMIT :ftop
    ),
    merged AS (
      SELECT COALESCE(v.id, f.id) AS id,
             COALESCE(1.0 / (60 + v.rank), 0)
             + COALESCE(1.0 / (60 + f.rank), 0) AS rrf_score,
             (SELECT count(*) FROM vec) AS vector_hits,
             (SELECT count(*) FROM fts) AS fts_hits
      FROM (
        SELECT id, row_number() OVER (ORDER BY sim DESC) AS rank FROM vec
      ) v
      FULL OUTER JOIN (
        SELECT id, row_number() OVER (ORDER BY rank DESC) AS rank FROM fts
      ) f ON v.id = f.id
    )
    SELECT c.id, c.document_id, d.document_group_id, d.title, c.content,
           c.page_number, c.section_title, m.rrf_score,
           m.vector_hits, m.fts_hits
    FROM merged m
    JOIN chunks c    ON c.id = m.id AND c.tenant_id = :tid
    JOIN documents d ON d.id = c.document_id AND d.tenant_id = :tid
    ORDER BY m.rrf_score DESC
    LIMIT :rrf_top
    """
)


async def hybrid_search(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    user_roles: list[str],
    query_embedding: list[float],
    query_text: str,
    vector_top_k: int = 30,
    fts_top_k: int = 30,
    rrf_top_k: int = 20,
) -> list[RetrievedChunk]:
    """Vector + full-text search fused with Reciprocal Rank Fusion.

    Tenant, ACL and ``is_active`` filters are applied *before* the distance
    operator and before ``ts_rank_cd``. RLS remains the second lock.
    """
    chunks, _ = await hybrid_search_with_stats(
        session,
        tenant_id=tenant_id,
        user_roles=user_roles,
        query_embedding=query_embedding,
        query_text=query_text,
        vector_top_k=vector_top_k,
        fts_top_k=fts_top_k,
        rrf_top_k=rrf_top_k,
    )
    return chunks


async def hybrid_search_with_stats(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    user_roles: list[str],
    query_embedding: list[float],
    query_text: str,
    vector_top_k: int = 30,
    fts_top_k: int = 30,
    rrf_top_k: int = 20,
) -> tuple[list[RetrievedChunk], SearchStats]:
    """The same search as :func:`hybrid_search`, plus per-branch row counts."""
    rows = (
        (
            await session.execute(
                _HYBRID_SEARCH_SQL,
                {
                    "emb": _vector_literal(query_embedding),
                    "tid": str(tenant_id),
                    "roles": list(user_roles),
                    "q": query_text,
                    "vtop": vector_top_k,
                    "ftop": fts_top_k,
                    "rrf_top": rrf_top_k,
                },
            )
        )
        .mappings()
        .all()
    )

    if rows:
        stats = SearchStats(
            vector_hits=int(rows[0]["vector_hits"]),
            vector_top_k=vector_top_k,
            fts_hits=int(rows[0]["fts_hits"]),
            rrf_top_k=rrf_top_k,
            returned=len(rows),
        )
    else:
        # Nothing survived the join, so both branches were empty.
        stats = SearchStats(
            vector_hits=0,
            vector_top_k=vector_top_k,
            fts_hits=0,
            rrf_top_k=rrf_top_k,
            returned=0,
        )

    chunks = [
        RetrievedChunk(
            chunk_id=row["id"],
            document_id=row["document_id"],
            document_group_id=row["document_group_id"],
            document_title=row["title"],
            content=row["content"],
            page_number=row["page_number"],
            section_title=row["section_title"],
            rrf_score=float(row["rrf_score"]),
            # The reranker recomputes this value during retrieval.
            rerank_score=0.0,
        )
        for row in rows
    ]
    return chunks, stats


async def get_chunks_by_hashes(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    hashes: list[str],
    embed_model: str,
) -> dict[str, list[float]]:
    """Return ``content_hash -> embedding`` for reuse when re-indexing.

    An embedding depends only on the text and the model, so reuse is
    intentionally ACL-independent. Inactive chunks are included on purpose:
    that is where the vectors of previous document versions live.
    """
    if not hashes:
        return {}
    stmt = select(Chunk.content_hash, Chunk.embedding).where(
        Chunk.tenant_id == tenant_id,
        Chunk.embed_model == embed_model,
        Chunk.content_hash.in_(hashes),
    )
    rows = (await session.execute(stmt)).all()
    return {row.content_hash: [float(value) for value in row.embedding] for row in rows}


async def upsert_chunks_blue_green(
    session: AsyncSession,
    *,
    document_id: UUID,
    tenant_id: UUID,
    new_version: int,
    chunks: list[ChunkPayload],
) -> None:
    """Insert new chunks inactive, then switch the whole logical document.

    All statements run in the caller's transaction. ``kb_version`` is bumped
    by the worker only *after* this transaction commits.
    """
    if not chunks:
        raise ValueError("Refusing to activate a document with zero chunks")
    for chunk in chunks:
        if (
            chunk.document_id != document_id
            or chunk.tenant_id != tenant_id
            or chunk.version != new_version
        ):
            raise ValueError(
                "Chunk payload document_id/tenant_id/version does not match the target"
            )
        if chunk.embed_dim != 768:
            raise ValueError("Chunk embed_dim must be 768")

    document = (
        await session.execute(
            select(Document.document_group_id, Document.version).where(
                Document.id == document_id,
                Document.tenant_id == tenant_id,
            )
        )
    ).one_or_none()
    if document is None:
        raise ValueError("Document not found for the current tenant")
    if document.version != new_version:
        raise ValueError("Document version does not match the version of the chunk payload")
    group_id = document.document_group_id

    payload = [
        {
            "document_id": document_id,
            "tenant_id": tenant_id,
            "version": new_version,
            "is_active": False,
            "content": chunk.content,
            "page_number": chunk.page_number,
            "section_title": chunk.section_title,
            "acl": chunk.acl,
            "embed_model": chunk.embed_model,
            "embed_dim": chunk.embed_dim,
            "content_hash": chunk.content_hash,
            "embedding": chunk.embedding,
        }
        for chunk in chunks
    ]
    # Re-delivery must not duplicate chunks of the same document version. The
    # unique index includes ``tenant_id`` because the table is partitioned by
    # it; within a tenant the key is still (document, content hash).
    await session.execute(
        pg_insert(Chunk)
        .values(payload)
        .on_conflict_do_nothing(index_elements=["tenant_id", "document_id", "content_hash"])
    )

    previous_versions = select(Document.id).where(
        Document.tenant_id == tenant_id,
        Document.document_group_id == group_id,
        Document.id != document_id,
    )
    await session.execute(
        update(Chunk)
        .where(
            Chunk.tenant_id == tenant_id,
            Chunk.document_id.in_(previous_versions),
            Chunk.is_active.is_(True),
        )
        .values(is_active=False)
    )
    await session.execute(
        update(Chunk)
        .where(
            Chunk.tenant_id == tenant_id,
            Chunk.document_id == document_id,
        )
        .values(is_active=True)
    )
