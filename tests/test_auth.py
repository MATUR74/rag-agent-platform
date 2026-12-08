"""Authentication and role-gate tests."""

from __future__ import annotations

from uuid import uuid4

from app.core.config import get_settings


async def test_me_returns_verified_context(client, auth_headers) -> None:
    tenant_id = uuid4()
    user_id = uuid4()
    response = await client.get(
        "/api/v1/auth/me",
        headers=auth_headers(tenant_id=tenant_id, user_id=user_id, roles=["support"]),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["tenant_id"] == str(tenant_id)
    assert body["user_id"] == str(user_id)
    assert body["user_roles"] == ["all", "support"]


async def test_tenant_id_cannot_come_from_body(client, auth_headers) -> None:
    tenant_id = uuid4()
    response = await client.get(
        "/api/v1/auth/me",
        headers=auth_headers(tenant_id=tenant_id),
        params={"tenant_id": str(uuid4())},
    )
    assert response.status_code == 200
    assert response.json()["tenant_id"] == str(tenant_id)


async def test_wrong_signature_is_rejected(client, auth_headers) -> None:
    response = await client.get(
        "/api/v1/auth/me", headers=auth_headers(secret="another-secret-0123456789")
    )
    assert response.status_code == 401


async def test_expired_token_is_rejected(client, auth_headers) -> None:
    response = await client.get("/api/v1/auth/me", headers=auth_headers(expires_minutes=-1))
    assert response.status_code == 401


async def test_token_without_roles_is_rejected(client, auth_headers) -> None:
    response = await client.get("/api/v1/auth/me", headers=auth_headers(roles=[]))
    assert response.status_code == 401


async def test_role_gate_allows_admin(client, auth_headers) -> None:
    response = await client.get("/api/v1/auth/admin-only", headers=auth_headers(roles=["admin"]))
    assert response.status_code == 200


async def test_role_gate_denies_support(client, auth_headers) -> None:
    response = await client.get("/api/v1/auth/admin-only", headers=auth_headers(roles=["support"]))
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "FORBIDDEN"


async def test_dev_token_requires_key(client) -> None:
    response = await client.post(
        "/api/v1/auth/dev-token",
        json={
            "tenant_id": str(uuid4()),
            "user_id": str(uuid4()),
            "roles": ["support"],
        },
    )
    assert response.status_code == 401


async def test_dev_token_can_be_used(client) -> None:
    tenant_id = uuid4()
    user_id = uuid4()
    issued = await client.post(
        "/api/v1/auth/dev-token",
        json={
            "tenant_id": str(tenant_id),
            "user_id": str(user_id),
            "roles": ["support"],
        },
        headers={"X-Dev-Auth-Key": "test-dev-key"},
    )
    assert issued.status_code == 200
    token = issued.json()["access_token"]
    me = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["tenant_id"] == str(tenant_id)
    assert me.json()["user_roles"] == ["all", "support"]


async def test_dev_token_endpoint_is_disabled_without_key(client, monkeypatch) -> None:
    settings = get_settings().model_copy(update={"dev_auth_key": ""})
    monkeypatch.setattr("app.api.v1.auth.get_settings", lambda: settings)
    response = await client.post(
        "/api/v1/auth/dev-token",
        json={
            "tenant_id": str(uuid4()),
            "user_id": str(uuid4()),
            "roles": ["support"],
        },
        headers={"X-Dev-Auth-Key": "anything"},
    )
    assert response.status_code == 404
