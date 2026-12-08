"""HITL state must survive a worker restart (Postgres checkpointer)."""

from __future__ import annotations

from uuid import uuid4

import pytest
from app.core.config import get_settings
from app.schemas.contracts import RetrievalResult
from app.services.agent.checkpointer import open_checkpointer
from app.services.agent.graph import AgentDecision, AgentRuntime, build_agent_graph
from app.services.agent.pii_guard import AgentPiiGuard
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from tests.rag_fakes import FakeRedis

pytestmark = pytest.mark.integration


class RefundBrain:
    def __init__(self, payment_id: str) -> None:
        self.payment_id = payment_id

    async def decide(self, *, messages, tools) -> AgentDecision:
        return AgentDecision(
            action="tool",
            tool="initiate_refund",
            args={
                "payment_id": self.payment_id,
                "amount": "100.00",
                "currency": "RUB",
                "reason": "customer request",
            },
        )


class EmptyBrain:
    async def decide(self, *, messages, tools) -> AgentDecision:
        return AgentDecision(action="final", answer="ok")


class FakeRagService:
    async def retrieve_and_rerank(self, **kwargs) -> RetrievalResult:
        return RetrievalResult(chunks=[], max_score=0.0, is_confident=False)


def _graph(app_engine: AsyncEngine, brain, pii, checkpointer):
    return build_agent_graph(
        brain=brain,
        session_factory=async_sessionmaker(app_engine, expire_on_commit=False),
        rag_service=FakeRagService(),  # type: ignore[arg-type]
        pii=pii,
        checkpointer=checkpointer,
    )


async def _refund_count(owner_engine: AsyncEngine, tenant_id) -> int:
    async with owner_engine.connect() as conn:
        return int(
            await conn.scalar(
                text("SELECT count(*) FROM refunds WHERE tenant_id = :tid"),
                {"tid": tenant_id},
            )
        )


async def test_checkpoint_survives_new_worker(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    pg_server,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    payment_id = f"pay_{uuid4().hex[:12]}"
    async with owner_engine.begin() as conn:
        await conn.execute(
            text("INSERT INTO tenants (id, name) VALUES (:id, :name)"),
            {"id": tenant_id, "name": "checkpoint"},
        )
        await conn.execute(
            text("INSERT INTO users (id, tenant_id, email) VALUES (:id, :tid, :email)"),
            {"id": user_id, "tid": tenant_id, "email": "cp@example.com"},
        )
        await conn.execute(
            text(
                "INSERT INTO payments "
                "(payment_id, tenant_id, user_id, amount, currency, status) "
                "VALUES (:pid, :tid, :uid, 100.00, 'RUB', 'succeeded')"
            ),
            {"pid": payment_id, "tid": tenant_id, "uid": user_id},
        )

    pii = AgentPiiGuard(FakeRedis(), secret="checkpoint-secret")  # type: ignore[arg-type]
    settings = get_settings().model_copy(
        update={
            "recursion_limit": 8,
            "database_url": pg_server.app_url,
            "migration_database_url": pg_server.owner_url,
        }
    )
    thread_id = f"persist-{uuid4()}"

    # Worker A: starts the graph and stops at the HITL interrupt.
    async with open_checkpointer(settings) as checkpointer_a:
        runtime_a = AgentRuntime(
            graph=_graph(app_engine, RefundBrain(payment_id), pii, checkpointer_a),
            settings=settings,
            pii=pii,
        )
        started = await runtime_a.run(
            thread_id=thread_id,
            message="Верните деньги",
            tenant_id=tenant_id,
            user_id=user_id,
            user_roles=["support"],
            trace_id=uuid4(),
        )
    assert started.status == "interrupted"
    assert await _refund_count(owner_engine, tenant_id) == 0

    # Worker B: a fresh connection resumes the checkpointed thread.
    async with open_checkpointer(settings) as checkpointer_b:
        runtime_b = AgentRuntime(
            graph=_graph(app_engine, EmptyBrain(), pii, checkpointer_b),
            settings=settings,
            pii=pii,
        )
        finished = await runtime_b.resume(
            thread_id=thread_id,
            decision="approve",
            comment=None,
            trace_id=uuid4(),
        )
    assert finished.status == "completed"
    assert await _refund_count(owner_engine, tenant_id) == 1
