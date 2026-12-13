"""OpenAI-compatible transport: SSE parsing, error mapping and retry policy.

No network is involved: ``httpx.MockTransport`` plays the provider, so the test
proves the adapter contract and the retry/fallback behaviour together.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace

import httpx
import pytest
from app.core.config import Settings
from app.core.llm import (
    GeminiTransport,
    LLMError,
    OpenAICompatTransport,
    ProviderError,
    ResilientLLM,
    build_llm_transport,
    gemini_usage,
)

Handler = Callable[[httpx.Request], httpx.Response]


def settings_for(**overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="openai_compatible",
        llm_base_url="http://llm.internal/v1",
        llm_api_key="test-key",
        llm_primary="model-a",
        llm_fallback="model-b",
        **overrides,
    )


def sse_body(*chunks: str) -> bytes:
    payloads = [json.dumps({"choices": [{"delta": {"content": chunk}}]}) for chunk in chunks]
    lines = [f"data: {payload}" for payload in payloads] + ["data: [DONE]"]
    return ("\n\n".join(lines) + "\n\n").encode()


def sse_body_with_usage(*chunks: str, usage: dict[str, object] | None = None) -> bytes:
    payloads = [json.dumps({"choices": [{"delta": {"content": chunk}}]}) for chunk in chunks]
    lines = [f"data: {payload}" for payload in payloads]
    if usage is not None:
        lines.append(f"data: {json.dumps({'choices': [], 'usage': usage})}")
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode()


def make_client(handler: Handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://llm.internal/v1/",
    )


async def collect(
    transport: OpenAICompatTransport | ResilientLLM, *, model: str = "model-a"
) -> list[str]:
    if isinstance(transport, ResilientLLM):
        stream = transport.stream(prompt="вопрос", system="система", temperature=0.2)
    else:
        stream = transport.stream(
            model=model, prompt="вопрос", system="система", temperature=0.2
        )
    return [token async for token in stream]


async def test_streams_deltas_and_stops_on_done() -> None:
    client = make_client(lambda request: httpx.Response(200, content=sse_body("Привет", ", мир")))
    transport = OpenAICompatTransport(settings_for(), client=client)
    try:
        assert await collect(transport) == ["Привет", ", мир"]
    finally:
        await client.aclose()


async def test_request_carries_system_prompt_auth_and_stream_flag() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        captured["auth"] = request.headers.get("authorization")
        captured["url"] = str(request.url)
        return httpx.Response(200, content=sse_body("ok"))

    client = make_client(handler)
    transport = OpenAICompatTransport(settings_for(), client=client)
    try:
        await collect(transport)
    finally:
        await client.aclose()

    body = captured["body"]
    assert isinstance(body, dict)
    assert body["stream"] is True
    assert body["model"] == "model-a"
    assert body["messages"] == [
        {"role": "system", "content": "система"},
        {"role": "user", "content": "вопрос"},
    ]
    assert "response_format" not in body
    assert captured["auth"] == "Bearer test-key"
    assert captured["url"] == "http://llm.internal/v1/chat/completions"


async def test_complete_json_requests_json_object() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, content=sse_body('{"ok": true}'))

    client = make_client(handler)
    llm = ResilientLLM(OpenAICompatTransport(settings_for(), client=client), models=["model-a"])
    try:
        assert await llm.complete_json(prompt="p", system="s") == '{"ok": true}'
    finally:
        await client.aclose()

    body = captured["body"]
    assert isinstance(body, dict)
    assert body["response_format"] == {"type": "json_object"}


async def test_http_error_keeps_status_code() -> None:
    client = make_client(lambda request: httpx.Response(429, text="rate limited"))
    transport = OpenAICompatTransport(settings_for(), client=client)
    try:
        with pytest.raises(ProviderError) as exc:
            await collect(transport)
    finally:
        await client.aclose()
    assert exc.value.status_code == 429


async def test_rate_limit_is_retried_and_succeeds() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(json.loads(request.content)["model"]))
        if len(calls) < 3:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, content=sse_body("ok"))

    client = make_client(handler)
    llm = ResilientLLM(
        OpenAICompatTransport(settings_for(), client=client),
        models=["model-a"],
        max_retries=3,
        base_delay=0.0,
    )
    try:
        assert await collect(llm) == ["ok"]
    finally:
        await client.aclose()
    assert len(calls) == 3


async def test_client_error_is_not_retried_but_next_model_is_tried() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = str(json.loads(request.content)["model"])
        calls.append(model)
        if model == "model-a":
            return httpx.Response(400, text="bad request")
        return httpx.Response(200, content=sse_body("fallback"))

    client = make_client(handler)
    llm = ResilientLLM(
        OpenAICompatTransport(settings_for(), client=client),
        models=["model-a", "model-b"],
        max_retries=3,
        base_delay=0.0,
    )
    try:
        assert await collect(llm) == ["fallback"]
    finally:
        await client.aclose()
    assert calls == ["model-a", "model-b"]


async def test_all_models_failing_raises_llm_error() -> None:
    client = make_client(lambda request: httpx.Response(400, text="bad request"))
    llm = ResilientLLM(
        OpenAICompatTransport(settings_for(), client=client),
        models=["model-a"],
        base_delay=0.0,
    )
    try:
        with pytest.raises(LLMError):
            await collect(llm)
    finally:
        await client.aclose()


async def test_sse_noise_is_ignored() -> None:
    body = (
        b": keep-alive\n\n"
        b"event: message\n\n"
        b"data: not-json\n\n"
        b'data: {"choices": []}\n\n'
        b"data: [DONE]\n\n"
    )
    client = make_client(lambda request: httpx.Response(200, content=body))
    transport = OpenAICompatTransport(settings_for(), client=client)
    try:
        assert await collect(transport) == []
    finally:
        await client.aclose()


async def test_error_payload_inside_stream_raises() -> None:
    body = b'data: {"error": {"message": "quota exceeded"}}\n\n'
    client = make_client(lambda request: httpx.Response(200, content=body))
    transport = OpenAICompatTransport(settings_for(), client=client)
    try:
        with pytest.raises(LLMError):
            await collect(transport)
    finally:
        await client.aclose()


async def test_empty_stream_yields_nothing() -> None:
    client = make_client(lambda request: httpx.Response(200, content=b"data: [DONE]\n\n"))
    transport = OpenAICompatTransport(settings_for(), client=client)
    try:
        assert [token async for token in _empty_iter(transport)] == []
    finally:
        await client.aclose()


async def _empty_iter(transport: OpenAICompatTransport) -> AsyncIterator[str]:
    async for token in transport.stream(
        model="model-a", prompt="p", system="s", temperature=0.0
    ):
        yield token


def test_transport_is_selected_by_settings() -> None:
    assert isinstance(build_llm_transport(settings_for()), OpenAICompatTransport)
    assert isinstance(build_llm_transport(Settings(_env_file=None)), GeminiTransport)


async def test_stream_asks_for_provider_usage() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, content=sse_body("ok"))

    client = make_client(handler)
    transport = OpenAICompatTransport(settings_for(), client=client)
    try:
        await collect(transport)
    finally:
        await client.aclose()

    body = captured["body"]
    assert isinstance(body, dict)
    assert body["stream_options"] == {"include_usage": True}


async def test_stream_usage_can_be_disabled_for_strict_servers() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, content=sse_body("ok"))

    client = make_client(handler)
    transport = OpenAICompatTransport(settings_for(llm_stream_usage=False), client=client)
    try:
        await collect(transport)
    finally:
        await client.aclose()

    body = captured["body"]
    assert isinstance(body, dict)
    assert "stream_options" not in body


async def test_provider_usage_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    body = sse_body_with_usage(
        "ok",
        usage={
            "prompt_tokens": 613,
            "completion_tokens": 220,
            "total_tokens": 833,
            "prompt_tokens_details": {"cached_tokens": 100},
        },
    )
    client = make_client(lambda request: httpx.Response(200, content=body))
    transport = OpenAICompatTransport(settings_for(), client=client)
    try:
        with caplog.at_level(logging.INFO):
            assert await collect(transport) == ["ok"]
    finally:
        await client.aclose()

    records = [record for record in caplog.records if record.message == "llm_usage"]
    assert len(records) == 1
    assert records[0].model == "model-a"
    assert records[0].input_tokens == 613
    assert records[0].output_tokens == 220
    assert records[0].cached_input_tokens == 100


async def test_deepseek_cache_hit_field_is_understood(caplog: pytest.LogCaptureFixture) -> None:
    body = sse_body_with_usage(
        "ok",
        usage={
            "prompt_tokens": 613,
            "completion_tokens": 220,
            "prompt_cache_hit_tokens": 500,
            "prompt_cache_miss_tokens": 113,
        },
    )
    client = make_client(lambda request: httpx.Response(200, content=body))
    transport = OpenAICompatTransport(settings_for(), client=client)
    try:
        with caplog.at_level(logging.INFO):
            await collect(transport)
    finally:
        await client.aclose()

    record = next(record for record in caplog.records if record.message == "llm_usage")
    assert record.cached_input_tokens == 500


async def test_missing_usage_is_not_invented(caplog: pytest.LogCaptureFixture) -> None:
    client = make_client(lambda request: httpx.Response(200, content=sse_body("ok")))
    transport = OpenAICompatTransport(settings_for(), client=client)
    try:
        with caplog.at_level(logging.INFO):
            await collect(transport)
    finally:
        await client.aclose()

    assert not [record for record in caplog.records if record.message == "llm_usage"]


class _GeminiChunk:
    def __init__(self, text: str | None = None, usage: object | None = None) -> None:
        self.text = text
        self.usage_metadata = usage


class _GeminiUsage:
    prompt_token_count = 613
    candidates_token_count = 180
    thoughts_token_count = 40
    cached_content_token_count = 100


class _GeminiModels:
    def __init__(self, chunks: list[_GeminiChunk]) -> None:
        self._chunks = chunks

    def generate_content_stream(self, **kwargs: object) -> AsyncIterator[_GeminiChunk]:
        async def _stream() -> AsyncIterator[_GeminiChunk]:
            for chunk in self._chunks:
                yield chunk

        return _stream()


class _GeminiClient:
    def __init__(self, chunks: list[_GeminiChunk]) -> None:
        self.aio = SimpleNamespace(models=_GeminiModels(chunks))


def test_gemini_usage_counts_thinking_as_output() -> None:
    usage = gemini_usage(
        SimpleNamespace(
            prompt_token_count=613,
            candidates_token_count=180,
            thoughts_token_count=40,
            cached_content_token_count=100,
        )
    )
    assert usage.input_tokens == 613
    # Thinking tokens are billed as output.
    assert usage.output_tokens == 220
    assert usage.cached_input_tokens == 100


def test_gemini_usage_keeps_missing_counts_missing() -> None:
    usage = gemini_usage(SimpleNamespace())
    assert usage.input_tokens is None
    assert usage.output_tokens is None


async def test_gemini_usage_metadata_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    pytest.importorskip("google.genai", reason="google-genai is an optional extra")
    transport = GeminiTransport(Settings(_env_file=None))
    transport._client = _GeminiClient(  # type: ignore[assignment]
        [
            _GeminiChunk("Привет"),
            _GeminiChunk("!", usage=_GeminiUsage()),
        ]
    )
    with caplog.at_level(logging.INFO):
        tokens = [
            token
            async for token in transport.stream(
                model="gemini-2.5-pro", prompt="q", system="s", temperature=0.2
            )
        ]

    assert tokens == ["Привет", "!"]
    record = next(record for record in caplog.records if record.message == "llm_usage")
    assert record.model == "gemini-2.5-pro"
    assert record.input_tokens == 613
    # Thinking tokens are billed as output: 180 candidates + 40 thoughts.
    assert record.output_tokens == 220
    assert record.cached_input_tokens == 100
