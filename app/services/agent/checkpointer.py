"""LangGraph Postgres checkpointer lifecycle.

The checkpointer owns its own tables (``checkpoints``, ``checkpoint_writes``,
``checkpoint_blobs``) created by ``setup()``. They are intentionally not part of
the Alembic migration of the business schema.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from app.core.config import Settings


@asynccontextmanager
async def open_checkpointer(settings: Settings) -> AsyncIterator[Any]:
    """Open ``AsyncPostgresSaver`` with psycopg and create its tables."""
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    async with AsyncPostgresSaver.from_conn_string(
        settings.resolved_checkpoint_dsn
    ) as checkpointer:
        await checkpointer.setup()
        yield checkpointer
