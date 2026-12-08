"""Start an isolated PostgreSQL 16 + pgvector instance for integration tests.

Docker is not required: ``pgserver`` ships PostgreSQL binaries and the
``vector`` extension. Migrations run in a subprocess (Alembic uses
``asyncio.run`` internally, which cannot nest inside a running loop).
"""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PgInfo:
    host: str
    port: int
    database: str
    app_url: str
    owner_url: str
    server: object


@pytest.fixture(scope="session")
def pg_server(tmp_path_factory: pytest.TempPathFactory) -> PgInfo:
    pgserver = pytest.importorskip("pgserver")
    data_dir = tmp_path_factory.mktemp("pgdata")
    try:
        server = pgserver.get_server(data_dir, cleanup_mode="delete")
    except Exception as exc:  # pragma: no cover - environment specific
        pytest.skip(f"pgserver is unavailable: {exc}")

    parsed = urllib.parse.urlparse(server.get_uri())
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5432
    database = parsed.path.lstrip("/") or "postgres"

    server.psql(
        """
        DO $$
        BEGIN
          IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_app') THEN
            CREATE ROLE rag_app LOGIN PASSWORD 'testpass';
          END IF;
        END
        $$;
        """
    )

    owner_url = f"postgresql+asyncpg://postgres@{host}:{port}/{database}"
    app_url = f"postgresql+asyncpg://rag_app:testpass@{host}:{port}/{database}"

    env = os.environ.copy()
    env.update(
        {
            "APP_ENV": "test",
            "JWT_SECRET": "integration-secret-0123456789",
            "DEV_AUTH_KEY": "integration-dev-key",
            "MIGRATION_DATABASE_URL": owner_url,
            "DATABASE_URL": app_url,
        }
    )
    completed = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        server.cleanup()
        pytest.fail(
            f"alembic upgrade failed:\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )

    yield PgInfo(
        host=host,
        port=port,
        database=database,
        app_url=app_url,
        owner_url=owner_url,
        server=server,
    )
    server.cleanup()


@pytest.fixture
async def owner_engine(pg_server: PgInfo):
    engine: AsyncEngine = create_async_engine(pg_server.owner_url, poolclass=NullPool)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def app_engine(pg_server: PgInfo):
    engine: AsyncEngine = create_async_engine(pg_server.app_url, poolclass=NullPool)
    try:
        yield engine
    finally:
        await engine.dispose()
