"""Security: HITL never mutates before approve and is idempotent on repeat."""

from __future__ import annotations

from uuid import uuid4

import pytest
from app.services.agent.graph import AgentDecision
from app.services.agent.pii_guard import AgentPiiGuard
from tests.integration.test_hitl_flow import (
    ScriptedBrain,
    _count_refunds,
    _refund_args,
    _runtime,
    _seed,
)
from tests.rag_fakes import FakeRedis

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_no_refund_before_approve_and_one_after(owner_engine, app_engine) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    payment_id = await _seed(owner_engine, tenant_id=tenant_id, user_id=user_id)
    pii = AgentPiiGuard(FakeRedis(), secret="security")  # type: ignore[arg-type]
    brain = ScriptedBrain(
        [
            AgentDecision(
                action="tool",
                tool="initiate_refund",
                args=_refund_args(payment_id),
            )
        ]
    )
    runtime = _runtime(app_engine, brain, pii)
    thread_id = f"sec-{uuid4()}"

    started = await runtime.run(
        thread_id=thread_id,
        message="Верните деньги",
        tenant_id=tenant_id,
        user_id=user_id,
        user_roles=["support"],
        trace_id=uuid4(),
    )
    assert started.status == "interrupted"
    assert await _count_refunds(owner_engine, tenant_id) == 0

    await runtime.resume(thread_id=thread_id, decision="approve", comment=None, trace_id=uuid4())
    assert await _count_refunds(owner_engine, tenant_id) == 1

    await runtime.resume(thread_id=thread_id, decision="approve", comment=None, trace_id=uuid4())
    assert await _count_refunds(owner_engine, tenant_id) == 1


@pytest.mark.asyncio
async def test_reject_never_mutates(owner_engine, app_engine) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    payment_id = await _seed(owner_engine, tenant_id=tenant_id, user_id=user_id)
    pii = AgentPiiGuard(FakeRedis(), secret="security")  # type: ignore[arg-type]
    brain = ScriptedBrain(
        [
            AgentDecision(
                action="tool",
                tool="initiate_refund",
                args=_refund_args(payment_id),
            )
        ]
    )
    runtime = _runtime(app_engine, brain, pii)
    thread_id = f"sec-reject-{uuid4()}"
    await runtime.run(
        thread_id=thread_id,
        message="Верните деньги",
        tenant_id=tenant_id,
        user_id=user_id,
        user_roles=["support"],
        trace_id=uuid4(),
    )
    rejected = await runtime.resume(
        thread_id=thread_id, decision="reject", comment="no", trace_id=uuid4()
    )
    assert rejected.status == "rejected"
    assert await _count_refunds(owner_engine, tenant_id) == 0
