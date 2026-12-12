"""Document repository."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import delete, func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.document import Document
from app.schemas.contracts import DocumentStatus


async def group_exists(
    session: AsyncSession,
    *,
    document_group_id: UUID,
    tenant_id: UUID,
) -> bool:
    """Return True when the logical document already exists in the tenant."""
    stmt = (
        select(Document.id)
        .where(
            Document.document_group_id == document_group_id,
            Document.tenant_id == tenant_id,
        )
        .limit(1)
    )
    return await session.scalar(stmt) is not None


async def create_document(
    session: AsyncSession,
    *,
    document_id: UUID,
    document_group_id: UUID,
    tenant_id: UUID,
    title: str,
    s3_path: str,
    version: int,
    status: DocumentStatus,
    acl: list[str],
) -> Document:
    """Insert one document version (status ``queued`` on upload)."""
    document = Document(
        id=document_id,
        document_group_id=document_group_id,
        tenant_id=tenant_id,
        title=title,
        s3_path=s3_path,
        version=version,
        status=status.value,
        acl=acl,
    )
    session.add(document)
    await session.flush()
    return document


async def delete_document(
    session: AsyncSession,
    *,
    document_id: UUID,
    tenant_id: UUID,
) -> None:
    """Remove a document version (upload compensation path)."""
    await session.execute(
        delete(Document).where(
            Document.id == document_id,
            Document.tenant_id == tenant_id,
        )
    )


async def next_version(
    session: AsyncSession,
    *,
    document_group_id: UUID,
    tenant_id: UUID | None = None,
) -> int:
    """Return the next version number for a logical document.

    ``tenant_id`` is optional for compatibility with the ingestion contract; when
    provided it adds an explicit tenant filter on top of RLS.

    A transaction-scoped advisory lock serializes concurrent uploads of the same
    logical document, so two workers cannot compute the same next version.
    """
    await session.execute(
        text("SELECT pg_advisory_xact_lock(hashtext(:key)::bigint)"),
        {"key": str(document_group_id)},
    )
    stmt = select(func.coalesce(func.max(Document.version), 0) + 1).where(
        Document.document_group_id == document_group_id
    )
    if tenant_id is not None:
        stmt = stmt.where(Document.tenant_id == tenant_id)
    value = await session.scalar(stmt)
    return int(value or 1)


async def get_document(
    session: AsyncSession,
    *,
    document_id: UUID,
    tenant_id: UUID,
) -> Document | None:
    """Fetch one document version inside the tenant."""
    stmt = select(Document).where(
        Document.id == document_id,
        Document.tenant_id == tenant_id,
    )
    return await session.scalar(stmt)


async def set_status(
    session: AsyncSession,
    *,
    document_id: UUID,
    status: DocumentStatus,
    error_reason: str | None = None,
    tenant_id: UUID | None = None,
) -> None:
    """Update ingestion status for one document version."""
    stmt = (
        update(Document)
        .where(Document.id == document_id)
        .values(status=status.value, error_reason=error_reason)
    )
    if tenant_id is not None:
        stmt = stmt.where(Document.tenant_id == tenant_id)
    await session.execute(stmt)
