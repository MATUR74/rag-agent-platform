"""Health endpoints, tracing and the unified error envelope."""

from __future__ import annotations

from uuid import UUID

from tests.conftest import FakeRedis


async def test_healthz_is_alive(client) -> None:
    response = await client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_trace_header_is_returned_and_valid(client) -> None:
    response = await client.get("/healthz")
    trace_id = response.headers.get("X-Trace-ID")
    assert trace_id is not None
    assert str(UUID(trace_id)) == trace_id


async def test_incoming_trace_header_is_preserved(client) -> None:
    trace_id = "8c1f0f7e-3f0e-4d7a-9d0e-1f2a3b4c5d6e"
    response = await client.get("/healthz", headers={"X-Trace-ID": trace_id})
    assert response.headers["X-Trace-ID"] == trace_id


async def test_invalid_trace_header_is_replaced(client) -> None:
    response = await client.get("/healthz", headers={"X-Trace-ID": "not-a-uuid"})
    replacement = response.headers["X-Trace-ID"]
    assert replacement != "not-a-uuid"
    assert str(UUID(replacement)) == replacement


async def test_readyz_ok(client, monkeypatch) -> None:
    async def _db_ok() -> bool:
        return True

    monkeypatch.setattr("app.api.v1.health.database_ping", _db_ok)
    response = await client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


async def test_readyz_fails_when_redis_is_down(
    client, app, fake_redis: FakeRedis, monkeypatch
) -> None:
    async def _db_ok() -> bool:
        return True

    monkeypatch.setattr("app.api.v1.health.database_ping", _db_ok)
    fake_redis.alive = False
    response = await client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "UPSTREAM_UNAVAILABLE"


async def test_readyz_fails_when_database_is_down(client, monkeypatch) -> None:
    async def _db_down() -> bool:
        return False

    monkeypatch.setattr("app.api.v1.health.database_ping", _db_down)
    response = await client.get("/readyz")
    assert response.status_code == 503


async def test_401_uses_unified_envelope(client) -> None:
    response = await client.get("/api/v1/auth/me")
    assert response.status_code == 401
    body = response.json()
    assert body["error"]["code"] == "UNAUTHORIZED"
    assert body["error"]["trace_id"] == response.headers["X-Trace-ID"]


async def test_unknown_route_uses_unified_envelope(client) -> None:
    response = await client.get("/api/v1/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


async def test_validation_error_uses_unified_envelope(client) -> None:
    response = await client.post(
        "/api/v1/auth/dev-token",
        json={"tenant_id": "bad", "user_id": "bad", "roles": []},
        headers={"X-Dev-Auth-Key": "test-dev-key"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
