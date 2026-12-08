"""Agent endpoints: run, pause for HITL, resume."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_agent_runtime, get_db, get_tenant_context
from app.core.errors import ForbiddenError
from app.core.logging import get_logger
from app.db.repositories.audit_repo import log_action
from app.db.repositories.business_repo import claim_thread
from app.schemas.contracts import (
    AgentResumeRequest,
    AgentRunRequest,
    AgentRunResponse,
    AuditActionType,
    TenantContext,
)
from app.services.agent.graph import AgentRuntime

logger = get_logger(__name__)

router = APIRouter(prefix="/agent", tags=["agent"])


async def _ensure_owner(
    session: AsyncSession,
    *,
    thread_id: str,
    ctx: TenantContext,
) -> None:
    owned = await claim_thread(
        session,
        thread_id=thread_id,
        tenant_id=ctx.tenant_id,
        user_id=ctx.user_id,
    )
    if not owned:
        raise ForbiddenError("Thread belongs to another user")


@router.post("", response_model=AgentRunResponse)
async def run_agent(
    payload: AgentRunRequest,
    ctx: TenantContext = Depends(get_tenant_context),
    session: AsyncSession = Depends(get_db),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AgentRunResponse:
    """Start or continue a conversation; pause on mutating tools."""
    await _ensure_owner(session, thread_id=payload.thread_id, ctx=ctx)
    response = await runtime.run(
        thread_id=payload.thread_id,
        message=payload.message,
        tenant_id=ctx.tenant_id,
        user_id=ctx.user_id,
        user_roles=ctx.effective_roles,
        trace_id=ctx.trace_id,
    )
    if response.status == "interrupted" and response.interrupt_payload is not None:
        await log_action(
            session,
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            trace_id=ctx.trace_id,
            action=AuditActionType.HITL_INTERRUPT,
            details={
                "thread_id": payload.thread_id,
                "action": response.interrupt_payload.action_name,
            },
        )
    return response


@router.post("/resume", response_model=AgentRunResponse)
async def resume_agent(
    payload: AgentResumeRequest,
    ctx: TenantContext = Depends(get_tenant_context),
    session: AsyncSession = Depends(get_db),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> AgentRunResponse:
    """Approve or reject the pending mutating action."""
    await _ensure_owner(session, thread_id=payload.thread_id, ctx=ctx)
    action = (
        AuditActionType.HITL_APPROVED
        if payload.decision == "approve"
        else AuditActionType.HITL_REJECTED
    )
    await log_action(
        session,
        tenant_id=ctx.tenant_id,
        user_id=ctx.user_id,
        trace_id=ctx.trace_id,
        action=action,
        details={
            "thread_id": payload.thread_id,
            "decision": payload.decision,
        },
    )
    return await runtime.resume(
        thread_id=payload.thread_id,
        decision=payload.decision,
        comment=payload.comment,
        trace_id=ctx.trace_id,
    )
