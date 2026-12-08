"""FastAPI dependencies: authentication, tenant context, database session."""

from __future__ import annotations

from collections.abc import AsyncIterator
from uuid import UUID, uuid4

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.errors import (
    ForbiddenError,
    UnauthorizedError,
    UpstreamUnavailableError,
)
from app.core.logging import tenant_id_ctx, user_id_ctx
from app.core.rate_limiter import DailyQuota, RateLimiter
from app.core.redis import RedisManager
from app.core.security import InvalidTokenError, TokenClaims, decode_token
from app.db.session import get_session_factory
from app.schemas.contracts import TenantContext
from app.services.agent.graph import AgentRuntime
from app.services.ingestion.storage import ObjectStorage
from app.services.rag.service import RAGService

_bearer = HTTPBearer(auto_error=False)


async def get_token_claims(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    settings: Settings = Depends(get_settings),
) -> TokenClaims:
    """Validate the bearer token and return its claims."""
    if credentials is None or not credentials.credentials:
        raise UnauthorizedError()
    try:
        return decode_token(credentials.credentials, settings)
    except InvalidTokenError as exc:
        raise UnauthorizedError(str(exc)) from exc


async def get_tenant_context(
    request: Request,
    claims: TokenClaims = Depends(get_token_claims),
) -> TenantContext:
    """Build an immutable tenant context from the *verified* token only."""
    raw_trace_id = getattr(request.state, "trace_id", None)
    trace_id = UUID(str(raw_trace_id)) if raw_trace_id else uuid4()
    roles = sorted(set(claims.roles) | {"all"})
    tenant_id_ctx.set(str(claims.tenant_id))
    user_id_ctx.set(str(claims.user_id))
    return TenantContext(
        trace_id=trace_id,
        tenant_id=claims.tenant_id,
        user_id=claims.user_id,
        user_roles=roles,
    )


def require_roles(*required: str):
    """Dependency factory asserting that the user has all required roles."""

    async def _dependency(ctx: TenantContext = Depends(get_tenant_context)) -> TenantContext:
        missing = set(required) - set(ctx.effective_roles)
        if missing:
            raise ForbiddenError(f"Missing roles: {', '.join(sorted(missing))}")
        return ctx

    return _dependency


async def get_db(
    ctx: TenantContext = Depends(get_tenant_context),
) -> AsyncIterator[AsyncSession]:
    """Yield a session with the tenant bound for Row-Level Security."""
    factory = get_session_factory()
    async with factory() as session:
        async with session.begin():
            await session.execute(
                text("SELECT set_config('app.current_tenant_id', :tid, true)"),
                {"tid": str(ctx.tenant_id)},
            )
            yield session


def get_redis(request: Request) -> RedisManager:
    """Return the application Redis manager."""
    manager: RedisManager = request.app.state.redis
    return manager


def get_storage(request: Request) -> ObjectStorage:
    """Return the S3-compatible storage configured at startup."""
    storage: ObjectStorage | None = getattr(request.app.state, "storage", None)
    if storage is None:
        raise UpstreamUnavailableError("Object storage is not configured")
    return storage


def get_rag_service(request: Request) -> RAGService:
    """Return the process-wide RAG service (retriever, reranker, cache)."""
    service: RAGService | None = getattr(request.app.state, "rag_service", None)
    if service is None:
        raise UpstreamUnavailableError("RAG service is not configured")
    return service


def get_quota_service(request: Request) -> DailyQuota:
    """Return the daily tenant token budget."""
    quota: DailyQuota | None = getattr(request.app.state, "quota", None)
    if quota is None:
        raise UpstreamUnavailableError("Quota service is not configured")
    return quota


def get_rate_limiter(request: Request) -> RateLimiter:
    """Return the per-user token-bucket rate limiter."""
    limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        raise UpstreamUnavailableError("Rate limiter is not configured")
    return limiter


def get_agent_runtime(request: Request) -> AgentRuntime:
    """Return the compiled LangGraph runtime."""
    runtime: AgentRuntime | None = getattr(request.app.state, "agent_runtime", None)
    if runtime is None:
        raise UpstreamUnavailableError("Agent runtime is not configured")
    return runtime
