"""LangGraph Postgres checkpointer lifecycle.

The checkpointer owns its own tables (``checkpoints``, ``checkpoint_writes``,
``checkpoint_blobs``, ``checkpoint_migrations``) created by ``setup()``. They are
intentionally not part of the Alembic migration of the business schema.

``setup()`` runs under the table-owner role exactly once per process start; the
application then connects with the least-privilege runtime role, which receives
explicit ``GRANT``s on those tables (ADR-0002, ADR-0015). The checkpointer never
runs as a superuser, so a SQL injection cannot reach other tenants' checkpoints
by escalating privileges.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import psycopg
from psycopg import sql

from app.core.config import Settings

CHECKPOINT_TABLES = ("checkpoints", "checkpoint_writes", "checkpoint_blobs")


@asynccontextmanager
async def open_checkpointer(settings: Settings) -> AsyncIterator[Any]:
    """Open ``AsyncPostgresSaver`` under the runtime role (owner only for DDL)."""
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    runtime_dsn = settings.resolved_checkpoint_dsn
    if not settings.checkpoint_uses_separate_roles:
        async with AsyncPostgresSaver.from_conn_string(runtime_dsn) as checkpointer:
            await checkpointer.setup()
            yield checkpointer
        return

    async with AsyncPostgresSaver.from_conn_string(
        settings.resolved_checkpoint_setup_dsn
    ) as owner_saver:
        await owner_saver.setup()
    await grant_checkpoint_tables(settings)
    async with AsyncPostgresSaver.from_conn_string(runtime_dsn) as checkpointer:
        yield checkpointer


async def grant_checkpoint_tables(settings: Settings) -> None:
    """Allow the runtime role to read and write checkpointer state.

    Idempotent: it runs on every start right after ``setup()``, so a newly
    created table can never stay reachable only to the owner.
    """
    role = settings.resolved_runtime_role
    tables = sql.SQL(", ").join(sql.Identifier("public", name) for name in CHECKPOINT_TABLES)
    async with await psycopg.AsyncConnection.connect(
        settings.resolved_checkpoint_setup_dsn, autocommit=True
    ) as conn:
        await conn.execute(
            sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON {} TO {}").format(
                tables, sql.Identifier(role)
            )
        )
        await conn.execute(
            sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(role))
        )
