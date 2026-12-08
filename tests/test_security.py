"""JWT unit tests: fail closed on every malformed token."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from app.core.config import Settings
from app.core.security import InvalidTokenError, create_access_token, decode_token
from jose import jwt


def test_roundtrip_keeps_tenant_and_roles(settings: Settings) -> None:
    tenant_id = uuid4()
    user_id = uuid4()
    token = create_access_token(
        user_id=user_id,
        tenant_id=tenant_id,
        roles=["support", "support", "admin"],
        settings=settings,
    )
    claims = decode_token(token, settings)
    assert claims.tenant_id == tenant_id
    assert claims.user_id == user_id
    assert claims.roles == ["admin", "support"]
    assert claims.token_id


def test_wrong_secret_is_rejected(settings: Settings) -> None:
    token = create_access_token(
        user_id=uuid4(),
        tenant_id=uuid4(),
        roles=["support"],
        settings=settings.model_copy(update={"jwt_secret": "another-secret-0123456789"}),
    )
    with pytest.raises(InvalidTokenError):
        decode_token(token, settings)


def test_expired_token_is_rejected(settings: Settings) -> None:
    token = create_access_token(
        user_id=uuid4(),
        tenant_id=uuid4(),
        roles=["support"],
        settings=settings,
        expires_minutes=-1,
    )
    with pytest.raises(InvalidTokenError):
        decode_token(token, settings)


def test_empty_roles_are_rejected(settings: Settings) -> None:
    token = create_access_token(
        user_id=uuid4(),
        tenant_id=uuid4(),
        roles=[],
        settings=settings,
    )
    with pytest.raises(InvalidTokenError):
        decode_token(token, settings)


def test_tampered_token_is_rejected(settings: Settings) -> None:
    token = create_access_token(
        user_id=uuid4(),
        tenant_id=uuid4(),
        roles=["support"],
        settings=settings,
    )
    with pytest.raises(InvalidTokenError):
        decode_token(token + "tampered", settings)


def test_non_uuid_subject_is_rejected(settings: Settings) -> None:
    now = datetime.now(UTC)
    token = jwt.encode(
        {
            "sub": "not-a-uuid",
            "tid": str(uuid4()),
            "roles": ["all"],
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=5)).timestamp()),
            "jti": str(uuid4()),
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    with pytest.raises(InvalidTokenError):
        decode_token(token, settings)
