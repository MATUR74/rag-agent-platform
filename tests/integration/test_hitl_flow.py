"""HITL end-to-end: pause before mutation, approve/reject, ownership, audit."""

from __future__ import annotations

from uuid import UUID, uuid4

import httpx
import pytest
from app.api.deps import get_agent_runtime, get_db, get_tenant_context
from app.core.config import get_settings
from app.main import create_app
from app.schemas.contracts import RetrievalResult, TenantTokenQuotaStatus
from app.services.agent.graph import AgentDecision, AgentRuntime, build_agent_graph
from app.services.agent.pii_guard import AgentPiiGuard
from app.services.agent.tools import AgentTools, ToolContext
from fastapi import Depends
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from tests.rag_fakes import FakeRedis

pytestmark = pytest.mark.integration


class ScriptedBrain:
    def __init__(self, decisions: list[AgentDecision]) -> None:
        self.decisions = list(decisions)

    async def decide(self, *, messages, tools) -> AgentDecision:
        return self.decisions.pop(0)


class FakeRagService:
    async def retrieve_and_rerank(self, **kwargs) -> RetrievalResult:
        return RetrievalResult(chunks=[], max_score=0.0, is_confident=False)


class AllowQuota:
    async def reserve(self, tenant_id: UUID, expected: int) -> TenantTokenQuotaStatus:
        return TenantTokenQuotaStatus(
            tenant_id=tenant_id,
            daily_limit=1_000_000,
            tokens_used=expected,
            remaining_tokens=1_000_000 - expected,
            is_exceeded=False,
        )

    async def settle(
        self, tenant_id: UUID, *, reserved: int, actual: int
    ) -> TenantTokenQuotaStatus:
        return TenantTokenQuotaStatus(
            tenant_id=tenant_id,
            daily_limit=1_000_000,
            tokens_used=actual,
            remaining_tokens=1_000_000 - actual,
            is_exceeded=False,
        )


class AllowLimiter:
    async def consume(self, *, tenant_id: UUID, user_id: UUID) -> float:
        return 1.0


@pytest.fixture
def pii() -> AgentPiiGuard:
    return AgentPiiGuard(FakeRedis(), secret="hitl-secret")  # type: ignore[arg-type]


def _runtime(
    app_engine: AsyncEngine,
    brain: ScriptedBrain,
    pii: AgentPiiGuard,
) -> AgentRuntime:
    factory = async_sessionmaker(app_engine, expire_on_commit=False)
    graph = build_agent_graph(
        brain=brain,
        session_factory=factory,
        rag_service=FakeRagService(),  # type: ignore[arg-type]
        pii=pii,
        checkpointer=MemorySaver(),
    )
    settings = get_settings().model_copy(update={"recursion_limit": 8})
    return AgentRuntime(graph=graph, settings=settings, pii=pii)


async def _seed(
    owner_engine: AsyncEngine,
    *,
    tenant_id: UUID,
    user_id: UUID,
) -> str:
    payment_id = f"pay_{uuid4().hex[:12]}"
    async with owner_engine.begin() as conn:
        await conn.execute(
            text("INSERT INTO tenants (id, name) VALUES (:id, :name)"),
            {"id": tenant_id, "name": f"hitl-{tenant_id}"},
        )
        await conn.execute(
            text("INSERT INTO users (id, tenant_id, email) VALUES (:id, :tid, :email)"),
            {"id": user_id, "tid": tenant_id, "email": f"{user_id}@example.com"},
        )
        await conn.execute(
            text(
                "INSERT INTO payments "
                "(payment_id, tenant_id, user_id, amount, currency, status) "
                "VALUES (:pid, :tid, :uid, 100.00, 'RUB', 'succeeded')"
            ),
            {"pid": payment_id, "tid": tenant_id, "uid": user_id},
        )
    return payment_id


def _refund_args(payment_id: str) -> dict[str, str]:
    return {
        "payment_id": payment_id,
        "amount": "100.00",
        "currency": "RUB",
        "reason": "customer request",
    }


async def _count_refunds(owner_engine: AsyncEngine, tenant_id: UUID) -> int:
    async with owner_engine.connect() as conn:
        return int(
            await conn.scalar(
                text("SELECT count(*) FROM refunds WHERE tenant_id = :tid"),
                {"tid": tenant_id},
            )
        )


async def test_refund_pauses_then_approve_creates_exactly_one(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    pii: AgentPiiGuard,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    payment_id = await _seed(owner_engine, tenant_id=tenant_id, user_id=user_id)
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
    thread_id = f"refund-{uuid4()}"

    started = await runtime.run(
        thread_id=thread_id,
        message="Верните деньги",
        tenant_id=tenant_id,
        user_id=user_id,
        user_roles=["support", "all"],
        trace_id=uuid4(),
    )
    assert started.status == "interrupted"
    assert started.interrupt_payload is not None
    assert started.interrupt_payload.action_name == "initiate_refund"
    assert "Возврат" in started.interrupt_payload.human_readable_summary
    assert await _count_refunds(owner_engine, tenant_id) == 0

    approved = await runtime.resume(
        thread_id=thread_id,
        decision="approve",
        comment="ok",
        trace_id=uuid4(),
    )
    assert approved.status == "completed"
    assert await _count_refunds(owner_engine, tenant_id) == 1

    again = await runtime.resume(
        thread_id=thread_id,
        decision="approve",
        comment=None,
        trace_id=uuid4(),
    )
    assert again.status == "completed"
    assert await _count_refunds(owner_engine, tenant_id) == 1


async def test_reject_does_not_touch_money(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    pii: AgentPiiGuard,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    payment_id = await _seed(owner_engine, tenant_id=tenant_id, user_id=user_id)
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
    thread_id = f"reject-{uuid4()}"

    started = await runtime.run(
        thread_id=thread_id,
        message="Верните деньги",
        tenant_id=tenant_id,
        user_id=user_id,
        user_roles=["support"],
        trace_id=uuid4(),
    )
    assert started.status == "interrupted"
    rejected = await runtime.resume(
        thread_id=thread_id,
        decision="reject",
        comment="no",
        trace_id=uuid4(),
    )
    assert rejected.status == "rejected"
    assert await _count_refunds(owner_engine, tenant_id) == 0


async def test_subscription_tool_is_scoped_to_current_user(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    pii: AgentPiiGuard,
) -> None:
    tenant_id, user_a, user_b = uuid4(), uuid4(), uuid4()
    await _seed(owner_engine, tenant_id=tenant_id, user_id=user_a)
    async with owner_engine.begin() as conn:
        await conn.execute(
            text("INSERT INTO users (id, tenant_id, email) VALUES (:id, :tid, :email)"),
            {"id": user_b, "tid": tenant_id, "email": "b@example.com"},
        )
        await conn.execute(
            text(
                "INSERT INTO subscriptions (tenant_id, user_id, plan, status, seats) "
                "VALUES (:tid, :uid, 'pro', 'active', 1)"
            ),
            {"tid": tenant_id, "uid": user_a},
        )
        await conn.execute(
            text(
                "INSERT INTO subscriptions (tenant_id, user_id, plan, status, seats) "
                "VALUES (:tid, :uid, 'basic', 'active', 1)"
            ),
            {"tid": tenant_id, "uid": user_b},
        )

    tools = AgentTools(
        ToolContext(
            tenant_id=tenant_id,
            user_id=user_a,
            user_roles=["all"],
            trace_id=uuid4(),
            thread_id="sub-thread",
            session_factory=async_sessionmaker(app_engine, expire_on_commit=False),
            rag_service=FakeRagService(),  # type: ignore[arg-type]
            pii=pii,
        )
    )
    result = await tools.execute("check_subscription", {})
    assert result["status"] == "ok"
    assert result["subscription"]["plan"] == "pro"


async def _api_client(app_engine: AsyncEngine, runtime: AgentRuntime):
    application = create_app()
    application.state.agent_runtime = runtime
    application.state.quota = AllowQuota()
    application.state.rate_limiter = AllowLimiter()
    factory = async_sessionmaker(app_engine, expire_on_commit=False)

    async def _get_db(ctx=Depends(get_tenant_context)):
        async with factory() as session:
            async with session.begin():
                await session.execute(
                    text("SELECT set_config('app.current_tenant_id', :tid, true)"),
                    {"tid": str(ctx.tenant_id)},
                )
                yield session

    application.dependency_overrides[get_db] = _get_db
    application.dependency_overrides[get_agent_runtime] = lambda: runtime
    transport = httpx.ASGITransport(app=application)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


async def test_http_hitl_audit_and_foreign_thread(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    pii: AgentPiiGuard,
    auth_headers,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    payment_id = await _seed(owner_engine, tenant_id=tenant_id, user_id=user_id)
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
    thread_id = f"http-{uuid4()}"

    async with await _api_client(app_engine, runtime) as client:
        started = await client.post(
            "/api/v1/agent",
            headers=auth_headers(tenant_id=tenant_id, user_id=user_id),
            json={"thread_id": thread_id, "message": "Верните деньги"},
        )
        assert started.status_code == 200
        body = started.json()
        assert body["status"] == "interrupted"
        assert body["interrupt_payload"]["action_name"] == "initiate_refund"

        approved = await client.post(
            "/api/v1/agent/resume",
            headers=auth_headers(tenant_id=tenant_id, user_id=user_id),
            json={"thread_id": thread_id, "decision": "approve"},
        )
        assert approved.status_code == 200
        assert approved.json()["status"] == "completed"

        # A different user cannot touch the same thread.
        foreign = await client.post(
            "/api/v1/agent",
            headers=auth_headers(tenant_id=tenant_id, user_id=uuid4()),
            json={"thread_id": thread_id, "message": "продолжи"},
        )
        assert foreign.status_code == 403

    assert await _count_refunds(owner_engine, tenant_id) == 1

    async with owner_engine.connect() as conn:
        actions = (
            await conn.execute(
                text(
                    "SELECT action FROM audit_logs "
                    "WHERE tenant_id = :tid AND action LIKE 'hitl%' ORDER BY created_at"
                ),
                {"tid": tenant_id},
            )
        ).scalars()
    recorded = list(actions)
    assert "hitl_interrupt" in recorded
    assert "hitl_approved" in recorded
