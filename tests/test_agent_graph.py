"""Agent graph: decision parsing, recursion guard and PII roundtrip."""

from __future__ import annotations

from uuid import uuid4

import pytest
from app.core.config import get_settings
from app.schemas.contracts import RetrievalResult
from app.services.agent.graph import (
    AgentDecision,
    AgentRuntime,
    build_agent_graph,
    parse_decision,
)
from app.services.agent.pii_guard import AgentPiiGuard
from app.services.agent.tools import TOOL_SPECS
from langgraph.checkpoint.memory import MemorySaver

from tests.rag_fakes import FakeRedis, make_chunk


class ScriptedBrain:
    def __init__(self, decisions: list[AgentDecision]) -> None:
        self.decisions = list(decisions)
        self.messages_seen: list[list[str]] = []

    async def decide(self, *, messages, tools) -> AgentDecision:
        self.messages_seen.append([str(message.content) for message in messages])
        return self.decisions.pop(0)


class LoopBrain:
    def __init__(self) -> None:
        self.calls = 0

    async def decide(self, *, messages, tools) -> AgentDecision:
        self.calls += 1
        return AgentDecision(
            action="tool",
            tool="search_knowledge_base",
            args={"query": "возврат"},
        )


class FakeRagService:
    def __init__(self, result: RetrievalResult) -> None:
        self.result = result

    async def retrieve_and_rerank(self, **kwargs) -> RetrievalResult:
        return self.result


def _settings():
    return get_settings().model_copy(update={"recursion_limit": 8})


def test_parse_decision_accepts_tool_and_final() -> None:
    tool = parse_decision(
        '{"action":"tool","tool":"search_knowledge_base","args":{"query":"x"}}',
        TOOL_SPECS,
    )
    assert tool.action == "tool"
    assert tool.tool == "search_knowledge_base"
    assert tool.args == {"query": "x"}

    final = parse_decision('```json\n{"action":"final","answer":"ok"}\n```', TOOL_SPECS)
    assert final.action == "final"
    assert final.answer == "ok"


def test_unknown_tool_becomes_a_safe_answer() -> None:
    decision = parse_decision('{"action":"tool","tool":"drop_database","args":{}}', TOOL_SPECS)
    assert decision.action == "final"
    assert "недоступен" in (decision.answer or "")


def test_non_json_decision_raises() -> None:
    from app.services.agent.graph import AgentBrainError

    with pytest.raises(AgentBrainError):
        parse_decision("просто текст", TOOL_SPECS)


@pytest.mark.asyncio
async def test_recursion_limit_stops_the_loop() -> None:
    brain = LoopBrain()
    graph = build_agent_graph(
        brain=brain,
        session_factory=None,  # type: ignore[arg-type]
        rag_service=FakeRagService(  # type: ignore[arg-type]
            RetrievalResult(chunks=[], max_score=0.0, is_confident=False)
        ),
        pii=AgentPiiGuard(None, secret="test-secret"),
        checkpointer=MemorySaver(),
    )
    runtime = AgentRuntime(
        graph=graph, settings=_settings(), pii=AgentPiiGuard(None, secret="test-secret")
    )
    response = await runtime.run(
        thread_id=f"loop-{uuid4()}",
        message="ищи",
        tenant_id=uuid4(),
        user_id=uuid4(),
        user_roles=["all"],
        trace_id=uuid4(),
    )
    assert response.status == "recursion_limit_reached"
    assert brain.calls >= 2


@pytest.mark.asyncio
async def test_tool_output_is_masked_and_answer_is_restored() -> None:
    redis = FakeRedis()
    guard = AgentPiiGuard(redis, secret="test-secret")  # type: ignore[arg-type]
    brain = ScriptedBrain(
        [
            AgentDecision(
                action="tool",
                tool="search_knowledge_base",
                args={"query": "возврат"},
            ),
            AgentDecision(action="final", answer="Звони [PHONE_1]"),
        ]
    )
    graph = build_agent_graph(
        brain=brain,
        session_factory=None,  # type: ignore[arg-type]
        rag_service=FakeRagService(  # type: ignore[arg-type]
            RetrievalResult(
                chunks=[make_chunk("Звони +7 999 123-45-67")],
                max_score=0.9,
                is_confident=True,
            )
        ),
        pii=guard,
        checkpointer=MemorySaver(),
    )
    runtime = AgentRuntime(graph=graph, settings=_settings(), pii=guard)
    response = await runtime.run(
        thread_id=f"pii-{uuid4()}",
        message="как вернуть деньги",
        tenant_id=uuid4(),
        user_id=uuid4(),
        user_roles=["all"],
        trace_id=uuid4(),
    )
    assert response.status == "completed"
    assert response.answer == "Звони +7 999 123-45-67"
    assert brain.messages_seen
    last_messages = "\n".join(brain.messages_seen[-1])
    assert "+7 999" not in last_messages
    assert "[PHONE_1]" in last_messages
