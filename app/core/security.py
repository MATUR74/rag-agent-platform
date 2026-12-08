"""JWT creation and validation.

Security rules:
- ``tenant_id``, ``user_id`` and ``roles`` come ONLY from a signed token.
- Decoding fails closed: any error means unauthenticated.
- No default privileged roles.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from jose import JWTError, jwt
from pydantic import BaseModel, Field, field_validator

from app.core.config import Settings, get_settings


class InvalidTokenError(Exception):
    """Raised when a token is missing, malformed, expired or unsigned."""


class TokenClaims(BaseModel):
    """Validated JWT claims used to build :class:`TenantContext`."""

    user_id: UUID
    tenant_id: UUID
    roles: list[str] = Field(default_factory=list)
    issued_at: datetime
    expires_at: datetime
    token_id: str

    @field_validator("roles")
    @classmethod
    def _normalize_roles(cls, value: list[str]) -> list[str]:
        normalized = sorted({role.strip() for role in value if role.strip()})
        return normalized


def create_access_token(
    *,
    user_id: UUID,
    tenant_id: UUID,
    roles: list[str],
    settings: Settings | None = None,
    expires_minutes: int | None = None,
) -> str:
    """Create a signed access token for a user.

    Intended for tests and the development token endpoint. In production,
    tokens are issued by the identity provider.
    """
    cfg = settings or get_settings()
    now = datetime.now(UTC)
    expire_minutes = expires_minutes or cfg.jwt_expire_minutes
    payload = {
        "sub": str(user_id),
        "tid": str(tenant_id),
        "roles": list(roles),
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expire_minutes)).timestamp()),
        "jti": str(uuid4()),
    }
    return jwt.encode(payload, cfg.jwt_secret, algorithm=cfg.jwt_algorithm)


def decode_token(token: str, settings: Settings | None = None) -> TokenClaims:
    """Decode and validate a JWT. Raises :class:`InvalidTokenError` on any problem."""
    cfg = settings or get_settings()
    try:
        payload = jwt.decode(token, cfg.jwt_secret, algorithms=[cfg.jwt_algorithm])
    except JWTError as exc:  # signature, expiry, malformed
        raise InvalidTokenError("Invalid or expired token") from exc

    try:
        user_id = UUID(str(payload["sub"]))
        tenant_id = UUID(str(payload["tid"]))
        roles = payload["roles"]
        if not isinstance(roles, list) or not roles:
            raise InvalidTokenError("Token has no roles")
        normalized_roles = [str(role) for role in roles if str(role).strip()]
        if not normalized_roles:
            raise InvalidTokenError("Token has no roles")
        return TokenClaims(
            user_id=user_id,
            tenant_id=tenant_id,
            roles=normalized_roles,
            issued_at=datetime.fromtimestamp(int(payload["iat"]), tz=UTC),
            expires_at=datetime.fromtimestamp(int(payload["exp"]), tz=UTC),
            token_id=str(payload["jti"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidTokenError("Token payload is incomplete or invalid") from exc
