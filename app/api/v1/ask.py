"""POST /api/v1/ask: Server-Sent Events answer stream."""

from __future__ import annotations

import asyncio
import json
import math

from fastapi import APIRouter, Depends
from sse_starlette.sse import EventSourceResponse

from app.api.deps import get_quota_service, get_rag_service, get_tenant_context
from app.core.logging import get_logger
from app.schemas.contracts import AskRequest, TenantContext
from app.services.quota import QuotaService
from app.services.rag.service import RAGService

logger = get_logger(__name__)

router = APIRouter(prefix="/ask", tags=["ask"])


@router.post("")
async def ask(
    payload: AskRequest,
    ctx: TenantContext = Depends(get_tenant_context),
    service: RAGService = Depends(get_rag_service),
    quota: QuotaService = Depends(get_quota_service),
) -> EventSourceResponse:
    """Stream the answer as ``token`` / ``citations`` / ``done`` events."""
    await quota.assert_within_limit(ctx.user_id)

    async def event_stream():
        produced_chars = 0
        try:
            async for event in service.ask_stream(
                tenant_id=ctx.tenant_id,
                user_id=ctx.user_id,
                user_roles=ctx.effective_roles,
                query=payload.question,
                trace_id=ctx.trace_id,
                use_cache=payload.use_cache,
            ):
                data = event.data
                if isinstance(data, list):
                    rendered = json.dumps(
                        [item.model_dump(mode="json") for item in data],
                        ensure_ascii=False,
                    )
                elif data is None:
                    rendered = ""
                else:
                    rendered = str(data)
                    produced_chars += len(rendered)
                yield {"event": event.event, "data": rendered}
            await quota.add_tokens(ctx.user_id, max(1, math.ceil(produced_chars / 3.2)))
        except asyncio.CancelledError:
            logger.info("ask_cancelled")
            raise
        except Exception:  # noqa: BLE001 - SSE must end with an error event
            logger.exception("ask_stream_failed")
            yield {
                "event": "error",
                "data": json.dumps(
                    {"code": "INTERNAL_ERROR", "message": "Ask failed"},
                    ensure_ascii=False,
                ),
            }

    return EventSourceResponse(
        event_stream(),
        ping=15,
        headers={"X-Trace-ID": str(ctx.trace_id)},
    )
