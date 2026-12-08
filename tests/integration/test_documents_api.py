"""HTTP upload contract: 202, validation, ACL and queueing."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from app.api.deps import get_db, get_redis, get_storage, get_tenant_context
from app.core.config import get_settings
from app.main import create_app
from fastapi import Depends
from redis.asyncio import Redis, from_url
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

pytestmark = pytest.mark.integration


class FakeStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.deleted: list[str] = []

    async def put_object(self, key: str, data: bytes, *, content_type: str) -> None:
        self.objects[key] = data

    async def delete_object(self, key: str) -> None:
        self.deleted.append(key)
        self.objects.pop(key, None)


@pytest.fixture
async def redis_client() -> Redis:
    client = from_url(get_settings().redis_url, decode_responses=True)
    try:
        await client.ping()
    except Exception:
        pytest.skip("Redis is not available (docker compose up redis)")
    await client.flushdb()
    try:
        yield client
    finally:
        await client.flushdb()
        await client.aclose()


@pytest.fixture
def storage() -> FakeStorage:
    return FakeStorage()


@pytest.fixture
def api_settings():
    suffix = uuid4().hex[:8]
    return get_settings().model_copy(update={"ingestion_stream": f"test:api:{suffix}"})


@pytest.fixture
async def api_client(
    app_engine: AsyncEngine,
    redis_client: Redis,
    storage: FakeStorage,
    api_settings,
):
    application = create_app()
    application.state.storage = storage
    application.state.redis = SimpleNamespace(client=redis_client)
    factory = async_sessionmaker(app_engine, expire_on_commit=False)

    async def _get_db(ctx=Depends(get_tenant_context)):
        async with factory() as session:
            async with session.begin():
                await session.execute(
                    text("SELECT set_config('app.current_tenant_id', :tid, true)"),
                    {"tid": str(ctx.tenant_id)},
                )
                yield session

    application.dependency_overrides[get_db] = _get_db
    application.dependency_overrides[get_storage] = lambda: storage
    application.dependency_overrides[get_redis] = lambda: SimpleNamespace(client=redis_client)
    application.dependency_overrides[get_settings] = lambda: api_settings
    transport = httpx.ASGITransport(app=application, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    application.dependency_overrides.clear()


async def _seed_tenant(owner_engine: AsyncEngine, tenant_id) -> None:
    user_id = uuid4()
    async with owner_engine.begin() as conn:
        await conn.execute(
            text("INSERT INTO tenants (id, name) VALUES (:id, :name)"),
            {"id": tenant_id, "name": f"api-{tenant_id}"},
        )
        await conn.execute(
            text("INSERT INTO users (id, tenant_id, email) VALUES (:id, :tid, :email)"),
            {"id": user_id, "tid": tenant_id, "email": f"{user_id}@example.com"},
        )


async def test_upload_returns_202_and_queues_event(
    owner_engine: AsyncEngine,
    api_client: httpx.AsyncClient,
    storage: FakeStorage,
    redis_client: Redis,
    api_settings,
    auth_headers,
) -> None:
    tenant_id = uuid4()
    await _seed_tenant(owner_engine, tenant_id)
    content = "РџРѕР»РёС‚РёРєР° РІРѕР·РІСЂР°С‚Р°: РґРµРЅСЊРіРё РїСЂРёС…РѕРґСЏС‚ Р·Р° 14 РґРЅРµР№."

    response = await api_client.post(
        "/api/v1/documents",
        headers=auth_headers(tenant_id=tenant_id, roles=["support"]),
        files={"file": ("policy.txt", content.encode(), "text/plain")},
        data={"acl": "support"},
    )

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["version"] == 1
    assert body["tenant_id"] == str(tenant_id)
    assert storage.objects[body["s3_path"]] == content.encode()
    assert await redis_client.xlen(api_settings.ingestion_stream) == 1

    async with owner_engine.connect() as conn:
        row = (
            await conn.execute(
                text("SELECT status, acl, title FROM documents WHERE id = :id"),
                {"id": body["document_id"]},
            )
        ).one()
    assert row.status == "queued"
    assert sorted(row.acl) == ["support"]
    assert row.title == "policy"


async def test_upload_rejects_unsupported_extension(
    owner_engine: AsyncEngine,
    api_client: httpx.AsyncClient,
    auth_headers,
) -> None:
    tenant_id = uuid4()
    await _seed_tenant(owner_engine, tenant_id)
    response = await api_client.post(
        "/api/v1/documents",
        headers=auth_headers(tenant_id=tenant_id),
        files={"file": ("virus.exe", b"MZ...", "application/octet-stream")},
        data={"acl": "all"},
    )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"


async def test_upload_rejects_wrong_signature(
    owner_engine: AsyncEngine,
    api_client: httpx.AsyncClient,
    auth_headers,
) -> None:
    tenant_id = uuid4()
    await _seed_tenant(owner_engine, tenant_id)
    response = await api_client.post(
        "/api/v1/documents",
        headers=auth_headers(tenant_id=tenant_id),
        files={"file": ("policy.pdf", b"not a pdf", "application/pdf")},
        data={"acl": "all"},
    )
    assert response.status_code == 415


async def test_upload_rejects_unknown_acl_role(
    owner_engine: AsyncEngine,
    api_client: httpx.AsyncClient,
    auth_headers,
) -> None:
    tenant_id = uuid4()
    await _seed_tenant(owner_engine, tenant_id)
    response = await api_client.post(
        "/api/v1/documents",
        headers=auth_headers(tenant_id=tenant_id),
        files={"file": ("policy.txt", b"text", "text/plain")},
        data={"acl": "root"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
