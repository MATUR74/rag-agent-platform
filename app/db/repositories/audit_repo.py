"""Audit repository: append-only writes."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.audit import AuditLog
from app.schemas.contracts import AuditActionType


async def log_action(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    user_id: UUID,
    trace_id: UUID,
    action: AuditActionType,
    details: dict[str, Any],
) -> None:
    """Insert one immutable audit record. Never call update/delete here."""
    await session.execute(
        insert(AuditLog).values(
            tenant_id=tenant_id,
            user_id=user_id,
            trace_id=trace_id,
            action=action.value,
            details=details,
        )
    )
