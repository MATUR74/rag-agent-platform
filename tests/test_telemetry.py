"""Langfuse tracing: fail-open, identifiers only, no request breakage."""

from __future__ import annotations

from contextlib import contextmanager
from uuid import uuid4

import pytest
from app.core.config import Settings
from app.core.telemetry import Telemetry


class FakeObservation:
    def __init__(self) -> None:
        self.updates: list[dict] = []

    def update(self, **kwargs) -> None:
        self.updates.append(kwargs)


class FakeLangfuse:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.spans: list[dict] = []
        self.flushed = False
        self.current_trace_id: str | None = None

    def create_trace_id(self, *, seed: str | None = None) -> str:
        return f"lf-{seed}"

    def get_current_trace_id(self) -> str | None:
        return self.current_trace_id

    def flush(self) -> None:
        self.flushed = True

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        if self.fail:
            raise RuntimeError("langfuse down")
        self.spans.append(kwargs)
        previous = self.current_trace_id
        incoming = kwargs.get("trace_context") or {}
        self.current_trace_id = incoming.get("trace_id", previous)
        try:
            yield FakeObservation()
        finally:
            self.current_trace_id = previous


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, app_env="test", gemini_api_key="test", **overrides)


@pytest.mark.asyncio
async def test_spans_use_the_request_trace_id() -> None:
    client = FakeLangfuse()
    telemetry = Telemetry(_settings(), client=client)  # type: ignore[arg-type]
    trace_id = uuid4()
    async with telemetry.span("rag.search", trace_id=trace_id, metadata={"tenant_id": "t"}):
        pass
    assert client.spans
    span = client.spans[0]
    assert span["name"] == "rag.search"
    assert span["trace_context"]["trace_id"] == f"lf-{trace_id}"
    assert span["metadata"] == {"tenant_id": "t"}


@pytest.mark.asyncio
async def test_nested_spans_reuse_the_active_trace_context() -> None:
    client = FakeLangfuse()
    telemetry = Telemetry(_settings(), client=client)  # type: ignore[arg-type]
    trace_id = uuid4()
    async with telemetry.span("rag.answer", trace_id=trace_id):
        async with telemetry.span("rag.search", trace_id=trace_id):
            pass
        async with telemetry.span("rag.generate", trace_id=trace_id):
            pass
    root, search, generate = client.spans
    assert root["trace_context"]["trace_id"] == f"lf-{trace_id}"
    assert "trace_context" not in search
    assert "trace_context" not in generate


@pytest.mark.asyncio
async def test_failing_langfuse_does_not_break_the_request() -> None:
    telemetry = Telemetry(_settings(), client=FakeLangfuse(fail=True))  # type: ignore[arg-type]
    async with telemetry.span("rag.embed", trace_id=uuid4()):
        value = 42
    assert value == 42


@pytest.mark.asyncio
async def test_disabled_telemetry_is_a_noop() -> None:
    telemetry = Telemetry(_settings())
    assert telemetry.enabled is False
    async with telemetry.span("agent.run", trace_id=uuid4()):
        value = "ok"
    assert value == "ok"
    telemetry.shutdown()
