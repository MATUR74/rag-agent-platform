"""Chunks: searchable pieces of a document version."""

from __future__ import annotations

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    PrimaryKeyConstraint,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, TSVECTOR
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

VECTOR_DIM = 768


class Chunk(Base):
    """A chunk row lives in the hash partition of its tenant.

    The table is partitioned by ``tenant_id`` (migration 0002), so every unique
    constraint includes the partition key and the primary key is
    ``(tenant_id, id)``. ``id`` is still globally unique in practice; the
    database only needs to enforce it inside a tenant.
    """

    __tablename__ = "chunks"
    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id", name="pk_chunks"),
        CheckConstraint("cardinality(acl) > 0", name="acl_not_empty"),
        Index(
            "idx_chunks_emb",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_where=text("is_active = TRUE"),
        ),
        Index(
            "idx_chunks_tsv",
            "tsv",
            postgresql_using="gin",
            postgresql_where=text("is_active = TRUE"),
        ),
        Index(
            "idx_chunks_acl",
            "tenant_id",
            postgresql_include=["acl"],
            postgresql_where=text("is_active = TRUE"),
        ),
        Index(
            "uq_chunks_document_content_hash",
            "tenant_id",
            "document_id",
            "content_hash",
            unique=True,
        ),
        Index("idx_chunks_doc_active", "document_id", "is_active"),
        # Kept last: SQLAlchemy requires the dialect options mapping to be the
        # final positional argument.
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        nullable=False,
        server_default=text("gen_random_uuid()"),
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("FALSE"))
    content: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section_title: Mapped[str | None] = mapped_column(Text, nullable=True)
    acl: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False)
    embed_model: Mapped[str] = mapped_column(Text, nullable=False)
    embed_dim: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("768"))
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(VECTOR_DIM), nullable=False)
    tsv: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('russian', content)", persisted=True),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
