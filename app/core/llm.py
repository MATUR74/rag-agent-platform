"""Resilient LLM access: retry with jitter, fallback model and circuit breaker.

Every retry and every fallback is logged with the trace id from contextvars; the
system never degrades silently.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import random
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.core.config import Settings
from app.core.logging import get_logger, trace_id_ctx

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Provider-reported token counts for one streamed answer.

    ``None`` means the provider did not report the number: it is kept
    distinguishable from a reported zero, so an absent value is never mistaken
    for a free call.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None


def _as_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def log_llm_usage(*, model: str, usage: TokenUsage) -> None:
    """Record what the provider says it billed, not what the prompt shape predicts."""
    if usage.input_tokens is None and usage.output_tokens is None:
        return
    logger.info(
        "llm_usage",
        extra={
            "model": model,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cached_input_tokens": usage.cached_input_tokens or 0,
        },
    )


def openai_usage(usage: dict[str, Any]) -> TokenUsage:
    """Normalise an OpenAI-style ``usage`` object (DeepSeek adds cache fields)."""
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if cached is None:
        cached = usage.get("prompt_cache_hit_tokens")
    return TokenUsage(
        input_tokens=_as_int(usage.get("prompt_tokens")),
        output_tokens=_as_int(usage.get("completion_tokens")),
        cached_input_tokens=_as_int(cached),
    )


def gemini_usage(metadata: object) -> TokenUsage:
    """Normalise Gemini's ``usage_metadata``.

    Thinking tokens are billed as output, so ``candidates_token_count`` alone
    would under-report the bill.
    """
    candidates = _as_int(getattr(metadata, "candidates_token_count", None))
    thoughts = _as_int(getattr(metadata, "thoughts_token_count", None))
    output: int | None = None
    if candidates is not None or thoughts is not None:
        output = (candidates or 0) + (thoughts or 0)
    return TokenUsage(
        input_tokens=_as_int(getattr(metadata, "prompt_token_count", None)),
        output_tokens=output,
        cached_input_tokens=_as_int(getattr(metadata, "cached_content_token_count", None)),
    )


class LLMError(Exception):
    """All models failed or the provider returned an unrecoverable error."""


class ProviderError(LLMError):
    """The provider answered with an HTTP error status.

    The status code is kept as an attribute so the retry policy can tell a
    rate limit from a malformed request without parsing the message.
    """

    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"provider returned {status_code}: {body[:300]}")
        self.status_code = status_code


class LLMTransport(Protocol):
    def stream(
        self,
        *,
        model: str,
        prompt: str,
        system: str,
        temperature: float,
        response_mime_type: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield text chunks from the provider."""
        raise RuntimeError("LLMTransport is a protocol")


class GeminiTransport:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: object | None = None

    def _ensure_client(self) -> object:
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise LLMError("google-genai is not installed") from exc
            self._client = genai.Client(api_key=self._settings.gemini_api_key)
        return self._client

    async def stream(
        self,
        *,
        model: str,
        prompt: str,
        system: str,
        temperature: float,
        response_mime_type: str | None = None,
    ) -> AsyncIterator[str]:
        from google.genai import types

        client = self._ensure_client()
        stream = client.aio.models.generate_content_stream(  # type: ignore[attr-defined]
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                response_mime_type=response_mime_type,
            ),
        )
        if inspect.isawaitable(stream):
            stream = await stream
        usage_metadata: object | None = None
        async for chunk in stream:
            text = getattr(chunk, "text", None)
            if text:
                yield str(text)
            # Every Gemini chunk carries cumulative counts; the last one wins.
            metadata = getattr(chunk, "usage_metadata", None)
            if metadata is not None:
                usage_metadata = metadata
        if usage_metadata is not None:
            log_llm_usage(model=model, usage=gemini_usage(usage_metadata))


async def _iter_sse_text(
    response: httpx.Response,
    *,
    on_usage: Callable[[dict[str, Any]], None] | None = None,
) -> AsyncIterator[str]:
    """Yield text deltas from an OpenAI-style ``text/event-stream`` body.

    The final chunk of a stream opened with ``stream_options.include_usage``
    carries the token counts and an empty ``choices`` list, so usage is
    reported before the skip below.
    """
    async for line in response.aiter_lines():
        line = line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            return
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError:
            logger.warning("llm_sse_chunk_skipped")
            continue
        if isinstance(parsed.get("error"), dict):
            message = str(parsed["error"].get("message", "provider error"))
            raise LLMError(message)
        usage = parsed.get("usage")
        if isinstance(usage, dict) and on_usage is not None:
            on_usage(usage)
        choices = parsed.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        delta = choice.get("delta") or {}
        text = delta.get("content") or (choice.get("message") or {}).get("content")
        if text:
            yield str(text)


_shared_client: httpx.AsyncClient | None = None
_shared_base_url: str | None = None


def _shared_http_client(settings: Settings) -> httpx.AsyncClient:
    """One connection pool per process: TLS handshakes are not free on TTFT."""
    global _shared_client, _shared_base_url
    base_url = settings.llm_base_url.strip().rstrip("/")
    if _shared_client is None or _shared_base_url != base_url:
        if not base_url:
            raise LLMError("LLM_BASE_URL is empty")
        _shared_client = httpx.AsyncClient(
            base_url=f"{base_url}/",
            timeout=httpx.Timeout(
                connect=settings.llm_connect_timeout_seconds,
                read=settings.llm_read_timeout_seconds,
                write=30.0,
                pool=10.0,
            ),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=16),
        )
        _shared_base_url = base_url
    return _shared_client


async def close_shared_http_client() -> None:
    """Release the shared pool on shutdown."""
    global _shared_client, _shared_base_url
    if _shared_client is not None:
        await _shared_client.aclose()
    _shared_client = None
    _shared_base_url = None


class OpenAICompatTransport:
    """Streaming transport for OpenAI-compatible ``/chat/completions`` APIs.

    Works with hosted gateways as well as self-hosted inference servers: the
    endpoint and model are configuration, not code.
    """

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._client = client

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is not None:
            return self._client
        return _shared_http_client(self._settings)

    async def stream(
        self,
        *,
        model: str,
        prompt: str,
        system: str,
        temperature: float,
        response_mime_type: str | None = None,
    ) -> AsyncIterator[str]:
        payload: dict[str, object] = {
            "model": model,
            "stream": True,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        if response_mime_type:
            payload["response_format"] = {"type": "json_object"}
        if self._settings.llm_stream_usage:
            # OpenAI-compatible: the counts arrive in the last SSE chunk.
            payload["stream_options"] = {"include_usage": True}
        client = self._ensure_client()
        headers = {
            "Authorization": f"Bearer {self._settings.llm_api_key}",
            "Accept": "text/event-stream",
        }
        reported: dict[str, Any] = {}

        def _capture(usage: dict[str, Any]) -> None:
            reported.update(usage)

        async with client.stream(
            "POST", "chat/completions", json=payload, headers=headers
        ) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode("utf-8", "replace")
                raise ProviderError(response.status_code, body)
            async for text in _iter_sse_text(response, on_usage=_capture):
                yield text
        if reported:
            log_llm_usage(model=model, usage=openai_usage(reported))


class CircuitBreaker:
    """In-process breaker per model. State is intentionally per worker."""

    def __init__(self, *, threshold: int, reset_seconds: int) -> None:
        self._threshold = threshold
        self._reset_seconds = reset_seconds
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}

    def allow(self, model: str) -> bool:
        opened_at = self._opened_at.get(model)
        if opened_at is None:
            return True
        if time.monotonic() - opened_at >= self._reset_seconds:
            self._opened_at.pop(model, None)
            self._failures[model] = 0
            return True
        return False

    def record_failure(self, model: str) -> None:
        failures = self._failures.get(model, 0) + 1
        self._failures[model] = failures
        if failures >= self._threshold:
            self._opened_at[model] = time.monotonic()
            logger.error(
                "llm_circuit_opened",
                extra={"model": model, "failures": failures},
            )

    def record_success(self, model: str) -> None:
        self._failures[model] = 0
        self._opened_at.pop(model, None)


def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status, int) and (status == 429 or status >= 500):
        return True
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("429", "500", "502", "503", "504", "rate", "unavailable", "timeout")
    )


class ResilientLLM:
    def __init__(
        self,
        transport: LLMTransport,
        *,
        models: list[str],
        max_retries: int = 3,
        base_delay: float = 0.5,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        if not models:
            raise ValueError("At least one model is required")
        self._transport = transport
        self._models = models
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._breaker = breaker or CircuitBreaker(threshold=3, reset_seconds=30)

    async def stream(
        self,
        *,
        prompt: str,
        system: str,
        temperature: float = 0.2,
        response_mime_type: str | None = None,
    ) -> AsyncIterator[str]:
        last_error: Exception | None = None
        for model in self._models:
            if not self._breaker.allow(model):
                logger.warning("llm_circuit_open", extra={"model": model})
                continue
            for attempt in range(1, self._max_retries + 1):
                produced = False
                try:
                    async for token in self._transport.stream(
                        model=model,
                        prompt=prompt,
                        system=system,
                        temperature=temperature,
                        response_mime_type=response_mime_type,
                    ):
                        produced = True
                        yield token
                    self._breaker.record_success(model)
                    return
                except Exception as exc:  # noqa: BLE001 - provider errors vary
                    last_error = exc
                    if produced:
                        raise LLMError("Generation failed mid-stream") from exc
                    self._breaker.record_failure(model)
                    logger.warning(
                        "llm_call_failed",
                        extra={
                            "model": model,
                            "attempt": attempt,
                            "error": type(exc).__name__,
                            "trace_id": str(trace_id_ctx.get() or ""),
                        },
                    )
                    if attempt >= self._max_retries or not _is_retryable(exc):
                        break
                    jitter = random.uniform(0, self._base_delay)
                    await asyncio.sleep(self._base_delay * 2 ** (attempt - 1) + jitter)
        raise LLMError("All models failed") from last_error

    async def complete_json(
        self,
        *,
        prompt: str,
        system: str,
        temperature: float = 0.1,
    ) -> str:
        chunks: list[str] = []
        async for token in self.stream(
            prompt=prompt,
            system=system,
            temperature=temperature,
            response_mime_type="application/json",
        ):
            chunks.append(token)
        return "".join(chunks)


def build_llm_transport(settings: Settings) -> LLMTransport:
    """Pick the transport from configuration; the rest of the stack is unaware."""
    if settings.llm_provider == "openai_compatible":
        return OpenAICompatTransport(settings)
    return GeminiTransport(settings)


def build_default_llm(settings: Settings) -> ResilientLLM:
    models = [settings.llm_primary]
    if settings.llm_fallback != settings.llm_primary:
        models.append(settings.llm_fallback)
    return ResilientLLM(
        build_llm_transport(settings),
        models=models,
        max_retries=settings.llm_max_retries,
        base_delay=settings.llm_retry_base_seconds,
        breaker=CircuitBreaker(
            threshold=settings.circuit_breaker_threshold,
            reset_seconds=settings.circuit_breaker_seconds,
        ),
    )


_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def strip_json_fence(text: str) -> str:
    return _JSON_FENCE.sub("", text.strip())
