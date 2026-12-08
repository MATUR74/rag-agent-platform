"""Authentication endpoints.

Production tokens are issued by an external identity provider. The
``/auth/dev-token`` endpoint exists only for local development and tests and
requires ``APP_ENV`` in {dev,test} *and* a non-empty ``DEV_AUTH_KEY`` header.
"""

from __future__ import annotations

import secrets

from fastapi import APIRouter, Depends, Header, Request

from app.api.deps import get_tenant_context, require_roles
from app.core.config import get_settings
from app.core.errors import NotFoundError, UnauthorizedError
from app.core.security import create_access_token
from app.schemas.contracts import DevTokenRequest, DevTokenResponse, TenantContext

router = APIRouter(prefix="/auth", tags=["auth"])

DEV_AUTH_HEADER = "X-Dev-Auth-Key"


@router.post("/dev-token", response_model=DevTokenResponse)
async def issue_dev_token(
    payload: DevTokenRequest,
    x_dev_auth_key: str | None = Header(default=None, alias=DEV_AUTH_HEADER),
) -> DevTokenResponse:
    """Mint a signed token for local demos. Disabled outside dev/test."""
    settings = get_settings()
    if settings.app_env not in {"dev", "test"} or not settings.dev_auth_key:
        raise NotFoundError("Endpoint is disabled")
    if x_dev_auth_key is None or not secrets.compare_digest(x_dev_auth_key, settings.dev_auth_key):
        raise UnauthorizedError("Invalid development auth key")

    expires_minutes = payload.expires_minutes or settings.jwt_expire_minutes
    token = create_access_token(
        user_id=payload.user_id,
        tenant_id=payload.tenant_id,
        roles=payload.roles,
        settings=settings,
        expires_minutes=expires_minutes,
    )
    return DevTokenResponse(
        access_token=token,
        expires_in=expires_minutes * 60,
    )


@router.get("/me", response_model=TenantContext)
async def whoami(
    _request: Request,
    ctx: TenantContext = Depends(get_tenant_context),
) -> TenantContext:
    """Return the verified tenant context (handy for integration checks)."""
    return ctx


@router.get("/admin-only", response_model=TenantContext)
async def admin_only(
    ctx: TenantContext = Depends(require_roles("admin")),
) -> TenantContext:
    """Example role gate: returns 403 unless the token carries ``admin``."""
    return ctx
