"""Langfuse tracing with fail-open semantics.

Tracing must never break a request: if Langfuse is unavailable or not configured,
spans become no-ops and a warning is logged. Metadata contains identifiers and
counts only — never document contents or raw PII.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Any
from uuid import UUID

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Langfuse trace id of the span that is currently open in this task. Used to
# nest child spans without asking the SDK for the active context (which logs an
# error when no span is open).
_active_langfuse_trace: ContextVar[str | None] = ContextVar(
    "active_langfuse_trace", default=None
)


class _NoopSpan:
    def update(self, **_kwargs: Any) -> None:
        return None


class Telemetry:
    def __init__(self, settings: Settings, *, client: Any | None = None) -> None:
        self._settings = settings
        self._client: Any | None = client
        if self._client is None and settings.langfuse_public_key and settings.langfuse_secret_key:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                logger.info("langfuse_connected")
            except Exception as exc:  # noqa: BLE001 - tracing is optional
                logger.warning("langfuse_unavailable", extra={"error": type(exc).__name__})
                self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @asynccontextmanager
    async def span(
        self,
        name: str,
        *,
        trace_id: UUID | str,
        metadata: dict[str, Any] | None = None,
    ) -> AsyncIterator[Any]:
        started = time.perf_counter()
        context_manager = None
        langfuse_trace_id: str | None = None
        token = None
        if self._client is not None:
            try:
                langfuse_trace_id = self._client.create_trace_id(seed=str(trace_id))
                kwargs: dict[str, Any] = {
                    "name": name,
                    "as_type": "span",
                    "metadata": metadata or {},
                }
                # Reuse the active span as the parent when it belongs to this
                # trace. Passing trace_context again would attach a random
                # phantom parent and break the tree.
                if _active_langfuse_trace.get() != langfuse_trace_id:
                    kwargs["trace_context"] = {"trace_id": langfuse_trace_id}
                context_manager = self._client.start_as_current_observation(**kwargs)
            except Exception as exc:  # noqa: BLE001 - tracing is optional
                logger.warning("langfuse_span_failed", extra={"error": type(exc).__name__})
                context_manager = None

        span: Any = _NoopSpan()
        if context_manager is not None:
            try:
                span = context_manager.__enter__()
                if langfuse_trace_id is not None:
                    token = _active_langfuse_trace.set(langfuse_trace_id)
            except Exception as exc:  # noqa: BLE001 - tracing is optional
                logger.warning("langfuse_span_failed", extra={"error": type(exc).__name__})
                context_manager = None
                span = _NoopSpan()
        try:
            yield span
        finally:
            if context_manager is not None:
                try:
                    context_manager.__exit__(None, None, None)
                except Exception as exc:  # noqa: BLE001 - tracing is optional
                    logger.warning(
                        "langfuse_span_close_failed",
                        extra={"error": type(exc).__name__},
                    )
            if token is not None:
                _active_langfuse_trace.reset(token)
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.debug(
                "span_finished",
                extra={
                    "span": name,
                    "duration_ms": duration_ms,
                    "trace_id": str(trace_id),
                },
            )

    def shutdown(self) -> None:
        if self._client is None:
            return
        try:
            self._client.flush()
        except Exception as exc:  # noqa: BLE001 - shutdown must not fail
            logger.warning("langfuse_flush_failed", extra={"error": type(exc).__name__})
