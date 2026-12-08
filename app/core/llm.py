"""Resilient LLM access: retry with jitter, fallback model and circuit breaker.

Every retry and every fallback is logged with the trace id from contextvars; the
system never degrades silently.
"""

from __future__ import annotations

import asyncio
import inspect
import random
import re
import time
from collections.abc import AsyncIterator
from typing import Protocol

from app.core.config import Settings
from app.core.logging import get_logger, trace_id_ctx

logger = get_logger(__name__)


class LLMError(Exception):
    """All models failed or the provider returned an unrecoverable error."""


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
        async for chunk in stream:
            text = getattr(chunk, "text", None)
            if text:
                yield str(text)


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


def build_default_llm(settings: Settings) -> ResilientLLM:
    models = [settings.llm_primary]
    if settings.llm_fallback != settings.llm_primary:
        models.append(settings.llm_fallback)
    return ResilientLLM(
        GeminiTransport(settings),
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
