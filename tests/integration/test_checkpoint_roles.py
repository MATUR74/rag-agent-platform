"""Security: the checkpointer never runs as the table owner (ADR-0015)."""

from __future__ import annotations

import pytest
from app.core.config import get_settings
from app.services.agent.checkpointer import open_checkpointer
from langgraph.checkpoint.base import empty_checkpoint

pytestmark = pytest.mark.integration


async def test_checkpointer_uses_least_privilege_role_and_can_write(pg_server) -> None:
    settings = get_settings().model_copy(
        update={
            "database_url": pg_server.app_url,
            "migration_database_url": pg_server.owner_url,
        }
    )
    assert settings.checkpoint_uses_separate_roles is True
    assert settings.resolved_checkpoint_dsn != settings.resolved_checkpoint_setup_dsn

    async with open_checkpointer(settings) as checkpointer:
        async with checkpointer.conn.cursor() as cursor:
            await cursor.execute("SELECT current_user AS role")
            row = await cursor.fetchone()
        role = row["role"] if isinstance(row, dict) else row[0]
        assert role == "rag_app"

        config = {"configurable": {"thread_id": "roles", "checkpoint_ns": ""}}
        saved = await checkpointer.aput(
            config,
            empty_checkpoint(),
            {"source": "input", "step": 0, "writes": {}, "parents": {}},
            {},
        )
        # Proves the GRANT covers checkpoint_writes as well as checkpoints.
        await checkpointer.aput_writes(saved, [("answer", "ready")], "task-1")
