"""FastAPI middleware: request tracing and access logging."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from uuid import UUID, uuid4

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.core.logging import (
    get_logger,
    tenant_id_ctx,
    trace_id_ctx,
    user_id_ctx,
)

logger = get_logger(__name__)

TRACE_HEADER = "X-Trace-ID"


def _parse_trace_id(raw: str | None) -> str:
    if raw:
        try:
            return str(UUID(raw))
        except ValueError:
            return str(uuid4())
    return str(uuid4())


class TraceMiddleware(BaseHTTPMiddleware):
    """Attach a trace id to every request, response and log record."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        trace_id = _parse_trace_id(request.headers.get(TRACE_HEADER))
        request.state.trace_id = trace_id
        token = trace_id_ctx.set(trace_id)
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers[TRACE_HEADER] = trace_id
            return response
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info(
                "http_request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                },
            )
            trace_id_ctx.reset(token)
            # Do not leak request-scoped identity into the next request.
            tenant_id_ctx.set(None)
            user_id_ctx.set(None)
