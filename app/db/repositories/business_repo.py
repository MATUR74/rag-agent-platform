"""Business repositories for agent tools."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.business import (
    Payment,
    Refund,
    Subscription,
    SupportTicket,
    ThreadOwner,
)
from app.schemas.contracts import (
    PaymentRecord,
    RefundToolArgs,
    SubscriptionInfo,
    SupportTicketToolArgs,
)


async def get_subscription(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    user_id: UUID,
) -> SubscriptionInfo | None:
    """Return the current subscription for a user, if any."""
    stmt = select(Subscription).where(
        Subscription.tenant_id == tenant_id,
        Subscription.user_id == user_id,
    )
    row = await session.scalar(stmt)
    if row is None:
        return None
    return SubscriptionInfo.model_validate(
        {
            "tenant_id": row.tenant_id,
            "user_id": row.user_id,
            "plan": row.plan,
            "status": row.status,
            "renews_at": row.renews_at,
            "seats": row.seats,
        }
    )


async def get_payments(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    user_id: UUID,
    limit: int = 20,
) -> list[PaymentRecord]:
    """Return the latest payments for a user."""
    stmt = (
        select(Payment)
        .where(Payment.tenant_id == tenant_id, Payment.user_id == user_id)
        .order_by(Payment.created_at.desc())
        .limit(limit)
    )
    rows = (await session.scalars(stmt)).all()
    return [
        PaymentRecord.model_validate(
            {
                "payment_id": row.payment_id,
                "tenant_id": row.tenant_id,
                "user_id": row.user_id,
                "amount": row.amount,
                "currency": row.currency,
                "status": row.status,
                "created_at": row.created_at,
            }
        )
        for row in rows
    ]


async def create_refund_idempotent(
    session: AsyncSession,
    *,
    args: RefundToolArgs,
    tenant_id: UUID,
    user_id: UUID,
) -> dict[str, Any]:
    """Create a refund at most once per ``idempotency_key``."""
    stmt = (
        pg_insert(Refund)
        .values(
            idempotency_key=args.idempotency_key,
            tenant_id=tenant_id,
            user_id=user_id,
            payment_id=args.payment_id,
            amount=args.amount,
            currency=args.currency.upper(),
            reason=args.reason,
            status="approved",
        )
        .on_conflict_do_nothing(index_elements=["idempotency_key"])
        .returning(Refund.id)
    )
    inserted = (await session.execute(stmt)).scalar_one_or_none()
    if inserted is not None:
        return {
            "status": "created",
            "refund_id": str(inserted),
            "idempotency_key": str(args.idempotency_key),
        }

    existing = await session.scalar(
        select(Refund).where(Refund.idempotency_key == args.idempotency_key)
    )
    if existing is None:
        raise RuntimeError("Idempotency key conflict outside the current tenant")
    if (
        existing.payment_id != args.payment_id
        or existing.amount != args.amount
        or existing.currency != args.currency.upper()
    ):
        return {
            "status": "conflict",
            "refund_id": str(existing.id),
            "idempotency_key": str(args.idempotency_key),
            "message": "Idempotency key is already bound to different arguments",
        }
    return {
        "status": "already_exists",
        "refund_id": str(existing.id),
        "idempotency_key": str(args.idempotency_key),
    }


async def create_ticket_idempotent(
    session: AsyncSession,
    *,
    args: SupportTicketToolArgs,
    tenant_id: UUID,
    user_id: UUID,
) -> dict[str, Any]:
    """Create a support ticket at most once per ``idempotency_key``."""
    stmt = (
        pg_insert(SupportTicket)
        .values(
            idempotency_key=args.idempotency_key,
            tenant_id=tenant_id,
            user_id=user_id,
            subject=args.subject,
            description=args.description,
            status="open",
        )
        .on_conflict_do_nothing(index_elements=["idempotency_key"])
        .returning(SupportTicket.id)
    )
    inserted = (await session.execute(stmt)).scalar_one_or_none()
    if inserted is not None:
        return {
            "status": "created",
            "ticket_id": str(inserted),
            "idempotency_key": str(args.idempotency_key),
        }

    existing = await session.scalar(
        select(SupportTicket).where(SupportTicket.idempotency_key == args.idempotency_key)
    )
    if existing is None:
        raise RuntimeError("Idempotency key conflict outside the current tenant")
    return {
        "status": "already_exists",
        "ticket_id": str(existing.id),
        "idempotency_key": str(args.idempotency_key),
    }


async def claim_thread(
    session: AsyncSession,
    *,
    thread_id: str,
    tenant_id: UUID,
    user_id: UUID,
) -> bool:
    """Bind a LangGraph thread to its owner.

    Returns True when the thread is new or already owned by the same user;
    False when it belongs to another user/tenant (invisible through RLS).
    """
    stmt = (
        pg_insert(ThreadOwner)
        .values(thread_id=thread_id, tenant_id=tenant_id, user_id=user_id)
        .on_conflict_do_nothing(index_elements=["thread_id"])
        .returning(ThreadOwner.thread_id)
    )
    inserted = (await session.execute(stmt)).scalar_one_or_none()
    if inserted is not None:
        return True

    owner = await session.scalar(select(ThreadOwner).where(ThreadOwner.thread_id == thread_id))
    if owner is None:
        return False
    return owner.tenant_id == tenant_id and owner.user_id == user_id
