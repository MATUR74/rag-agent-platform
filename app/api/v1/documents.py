"""Document upload endpoint.

The request returns ``202`` as soon as the file is stored and queued; parsing and
embedding happen in the background worker. Validation happens before anything is
written, and the object key is built only from UUIDs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db, get_redis, get_storage, get_tenant_context
from app.core.config import Settings, get_settings
from app.core.errors import (
    NotFoundError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    UpstreamUnavailableError,
    ValidationFailedError,
)
from app.core.logging import get_logger
from app.core.redis import RedisManager
from app.db.repositories.audit_repo import log_action
from app.db.repositories.document_repo import (
    create_document,
    delete_document,
    group_exists,
    next_version,
)
from app.schemas.contracts import (
    AuditActionType,
    DocumentStatus,
    DocumentUploadResponse,
    IngestionStreamEvent,
    TenantContext,
)
from app.services.ingestion.storage import (
    CONTENT_TYPES,
    ObjectStorage,
    StorageError,
    build_object_key,
    sanitize_filename,
)
from app.workers.streams import publish_event

logger = get_logger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

ALLOWED_SUFFIXES = {".pdf", ".docx", ".txt"}
_READ_CHUNK = 1024 * 1024


async def _read_limited(file: UploadFile, max_bytes: int) -> bytes:
    data = bytearray()
    while True:
        chunk = await file.read(_READ_CHUNK)
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > max_bytes:
            raise PayloadTooLargeError(f"File exceeds MAX_UPLOAD_MB={max_bytes // (1024 * 1024)}")
    if not data:
        raise ValidationFailedError("Uploaded file is empty")
    return bytes(data)


def _validate_signature(suffix: str, data: bytes) -> None:
    if suffix == ".pdf" and not data.startswith(b"%PDF-"):
        raise UnsupportedMediaTypeError("File content is not a PDF")
    if suffix == ".docx" and not data.startswith(b"PK\x03\x04"):
        raise UnsupportedMediaTypeError("File content is not a DOCX archive")
    if suffix == ".txt" and b"\x00" in data[:1024]:
        raise UnsupportedMediaTypeError("File content is not plain text")


def _normalize_acl(acl: list[str], settings: Settings) -> list[str]:
    roles = sorted({role.strip() for role in acl if role.strip()})
    if not roles:
        raise ValidationFailedError("acl must contain at least one role")
    unknown = sorted(set(roles) - settings.allowed_acl_role_set)
    if unknown:
        raise ValidationFailedError(
            "acl contains roles that are not allowed",
            details={"unknown_roles": unknown},
        )
    return roles


def _normalize_title(title: str | None, filename: str) -> str:
    candidate = (title or Path(filename).stem).strip()
    candidate = " ".join(candidate.split())
    return candidate[:300] or "document"


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=DocumentUploadResponse,
)
async def upload_document(
    file: Annotated[UploadFile, File()],
    acl: Annotated[list[str], Form()],
    ctx: Annotated[TenantContext, Depends(get_tenant_context)],
    session: Annotated[AsyncSession, Depends(get_db)],
    redis_manager: Annotated[RedisManager, Depends(get_redis)],
    storage: Annotated[ObjectStorage, Depends(get_storage)],
    settings: Annotated[Settings, Depends(get_settings)],
    title: Annotated[str | None, Form()] = None,
    document_group_id: Annotated[UUID | None, Form()] = None,
) -> DocumentUploadResponse:
    filename = sanitize_filename(file.filename or "document")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise UnsupportedMediaTypeError("Only PDF, DOCX and TXT files are supported")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = await _read_limited(file, max_bytes)
    _validate_signature(suffix, data)
    roles = _normalize_acl(acl, settings)
    document_title = _normalize_title(title, filename)

    if document_group_id is not None:
        if not await group_exists(
            session,
            document_group_id=document_group_id,
            tenant_id=ctx.tenant_id,
        ):
            raise NotFoundError("Document group not found")
        version = await next_version(
            session,
            document_group_id=document_group_id,
            tenant_id=ctx.tenant_id,
        )
    else:
        document_group_id = uuid4()
        version = 1

    document_id = uuid4()
    object_key = build_object_key(
        tenant_id=ctx.tenant_id,
        document_group_id=document_group_id,
        version=version,
        filename=filename,
    )

    try:
        await storage.put_object(
            object_key,
            data,
            content_type=CONTENT_TYPES.get(suffix, "application/octet-stream"),
        )
    except StorageError as exc:
        logger.warning("s3_upload_failed", extra={"error": type(exc).__name__})
        raise UpstreamUnavailableError("Object storage is unavailable") from exc

    await create_document(
        session,
        document_id=document_id,
        document_group_id=document_group_id,
        tenant_id=ctx.tenant_id,
        title=document_title,
        s3_path=object_key,
        version=version,
        status=DocumentStatus.QUEUED,
        acl=roles,
    )
    await log_action(
        session,
        tenant_id=ctx.tenant_id,
        user_id=ctx.user_id,
        trace_id=ctx.trace_id,
        action=AuditActionType.DOCUMENT_UPLOAD,
        details={
            "document_id": str(document_id),
            "version": version,
            "acl": roles,
        },
    )

    event = IngestionStreamEvent(
        trace_id=ctx.trace_id,
        document_id=document_id,
        document_group_id=document_group_id,
        tenant_id=ctx.tenant_id,
        user_id=ctx.user_id,
        s3_path=object_key,
        version=version,
        acl=roles,
    )
    # ``202`` must mean "the row is committed and the event is queued". Committing
    # after the response would let the worker read an event for an invisible row.
    await session.commit()
    try:
        await publish_event(redis_manager.client, settings.ingestion_stream, event)
    except Exception as exc:  # noqa: BLE001 - queue is an external system
        # Compensation runs in a new transaction; re-establish the tenant GUC.
        await session.execute(
            text("SELECT set_config('app.current_tenant_id', :tid, true)"),
            {"tid": str(ctx.tenant_id)},
        )
        await delete_document(
            session,
            document_id=document_id,
            tenant_id=ctx.tenant_id,
        )
        await session.commit()
        try:
            await storage.delete_object(object_key)
        except StorageError:
            logger.warning("s3_compensation_failed", extra={"key": object_key})
        logger.warning("queue_publish_failed", extra={"error": type(exc).__name__})
        raise UpstreamUnavailableError("Ingestion queue is unavailable") from exc

    return DocumentUploadResponse(
        document_id=document_id,
        document_group_id=document_group_id,
        tenant_id=ctx.tenant_id,
        title=document_title,
        version=version,
        status=DocumentStatus.QUEUED,
        s3_path=object_key,
        trace_id=ctx.trace_id,
    )
