"""Shared fixtures.

Environment variables are set before any application module is imported so
that ``get_settings()`` never reads developer secrets from a local ``.env``.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator, Callable
from uuid import UUID, uuid4

import httpx
import pytest

# psycopg (LangGraph checkpointer) cannot run on Windows' ProactorEventLoop.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

os.environ.update(
    {
        "APP_ENV": "test",
        "JWT_SECRET": "test-secret-0123456789abcdef",
        "JWT_ALGORITHM": "HS256",
        "JWT_EXPIRE_MINUTES": "60",
        "DEV_AUTH_KEY": "test-dev-key",
        "DATABASE_URL": "postgresql+asyncpg://rag_app:test@127.0.0.1:5432/rag_test",
        "MIGRATION_DATABASE_URL": "postgresql+asyncpg://rag_owner:test@127.0.0.1:5432/rag_test",
        "REDIS_URL": "redis://127.0.0.1:6379/15",
        "EMBEDDING_DIM": "768",
        "RERANKER_THRESHOLD": "0.35",
        "RECURSION_LIMIT": "8",
    }
)

from app.core.config import Settings, get_settings  # noqa: E402
from app.core.security import create_access_token  # noqa: E402
from app.main import create_app  # noqa: E402


class FakeRedis:
    """Minimal Redis double for readiness tests."""

    def __init__(self, alive: bool = True) -> None:
        self.alive = alive

    async def ping(self) -> bool:
        return self.alive

    async def aclose(self) -> None:
        return None


@pytest.fixture(scope="session")
def settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()


@pytest.fixture
def fake_redis() -> FakeRedis:
    return FakeRedis(alive=True)


@pytest.fixture
def app(fake_redis: FakeRedis):
    application = create_app()
    application.state.redis = fake_redis
    application.state.settings = get_settings()
    return application


@pytest.fixture
async def client(app) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


@pytest.fixture
def auth_headers() -> Callable[..., dict[str, str]]:
    """Factory: ``auth_headers(tenant_id=..., user_id=..., roles=[...])``."""

    def _build(
        tenant_id: UUID | None = None,
        user_id: UUID | None = None,
        roles: list[str] | None = None,
        secret: str | None = None,
        expires_minutes: int | None = None,
    ) -> dict[str, str]:
        cfg = get_settings()
        if secret is not None:
            cfg = cfg.model_copy(update={"jwt_secret": secret})
        token = create_access_token(
            user_id=user_id or uuid4(),
            tenant_id=tenant_id or uuid4(),
            roles=roles if roles is not None else ["support"],
            settings=cfg,
            expires_minutes=expires_minutes,
        )
        return {"Authorization": f"Bearer {token}"}

    return _build
