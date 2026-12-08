"""Liveness and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.core.errors import UpstreamUnavailableError
from app.core.redis import RedisManager
from app.db.session import database_ping

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe: the process is running."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request) -> dict[str, object]:
    """Readiness probe: critical dependencies are reachable.

    The response never exposes connection strings, stack traces or driver
    details — only a boolean health summary.
    """
    manager: RedisManager = request.app.state.redis
    redis_ok = await manager.ping()
    db_ok = await database_ping()
    if redis_ok and db_ok:
        return {
            "status": "ready",
            "dependencies": {"redis": "ok", "database": "ok"},
        }
    raise UpstreamUnavailableError("Service dependencies are not ready")
