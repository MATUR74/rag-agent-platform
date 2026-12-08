"""Database integration tests: migrations, RLS, ACL, Blue/Green, idempotency."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from app.db.repositories.business_repo import (
    claim_thread,
    create_refund_idempotent,
    create_ticket_idempotent,
)
from app.db.repositories.chunk_repo import (
    _vector_literal,
    hybrid_search,
    upsert_chunks_blue_green,
)
from app.db.repositories.document_repo import next_version
from app.schemas.contracts import (
    AuditActionType,
    ChunkPayload,
    RefundToolArgs,
    SupportTicketToolArgs,
)
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

pytestmark = pytest.mark.integration

TENANT_TABLES = [
    "tenants",
    "users",
    "documents",
    "chunks",
    "audit_logs",
    "subscriptions",
    "payments",
    "refunds",
    "support_tickets",
    "thread_owners",
]

BASE_VECTOR = [1.0] + [0.0] * 767
ROOT = Path(__file__).resolve().parents[2]


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


async def _set_tenant(session: AsyncSession, tenant_id: UUID) -> None:
    await session.execute(
        text("SELECT set_config('app.current_tenant_id', :tid, true)"),
        {"tid": str(tenant_id)},
    )


async def _insert_tenant(conn, tenant_id: UUID, name: str) -> None:
    await conn.execute(
        text("INSERT INTO tenants (id, name) VALUES (:id, :name)"),
        {"id": tenant_id, "name": name},
    )


async def _insert_user(conn, tenant_id: UUID, user_id: UUID, email: str) -> None:
    await conn.execute(
        text("INSERT INTO users (id, tenant_id, email) VALUES (:id, :tenant_id, :email)"),
        {"id": user_id, "tenant_id": tenant_id, "email": email},
    )


async def _insert_document(
    conn,
    *,
    document_id: UUID,
    group_id: UUID,
    tenant_id: UUID,
    title: str,
    version: int = 1,
    status: str = "ready",
    acl: list[str] | None = None,
) -> None:
    await conn.execute(
        text(
            """
            INSERT INTO documents
              (id, document_group_id, tenant_id, title, s3_path, version, status, acl)
            VALUES
              (:id, :group_id, :tenant_id, :title, :s3_path, :version, :status,
               CAST(:acl AS text[]))
            """
        ),
        {
            "id": document_id,
            "group_id": group_id,
            "tenant_id": tenant_id,
            "title": title,
            "s3_path": f"s3://rag-documents/{document_id}.pdf",
            "version": version,
            "status": status,
            "acl": acl or ["all"],
        },
    )


async def _insert_chunk(
    conn,
    *,
    chunk_id: UUID,
    document_id: UUID,
    tenant_id: UUID,
    content: str,
    acl: list[str] | None = None,
    active: bool = True,
    embedding: list[float] | None = None,
) -> None:
    await conn.execute(
        text(
            """
            INSERT INTO chunks
              (id, document_id, tenant_id, version, is_active, content, page_number,
               section_title, acl, embed_model, embed_dim, content_hash, embedding)
            VALUES
              (:id, :document_id, :tenant_id, 1, :active, :content, 1,
               'test', CAST(:acl AS text[]), 'test-embed', 768, :content_hash,
               CAST(:embedding AS vector))
            """
        ),
        {
            "id": chunk_id,
            "document_id": document_id,
            "tenant_id": tenant_id,
            "active": active,
            "content": content,
            "acl": acl or ["all"],
            "content_hash": _hash(content),
            "embedding": _vector_literal(embedding or BASE_VECTOR),
        },
    )


def test_alembic_downgrade_and_upgrade(pg_server) -> None:
    """Acceptance criterion: ``downgrade -1`` followed by ``upgrade head``."""
    database = f"migration_{uuid4().hex[:10]}"
    pg_server.server.psql(f'CREATE DATABASE "{database}"')
    owner_url = f"postgresql+asyncpg://postgres@{pg_server.host}:{pg_server.port}/{database}"
    env = os.environ.copy()
    env.update(
        {
            "APP_ENV": "test",
            "JWT_SECRET": "migration-secret-0123456789",
            "DEV_AUTH_KEY": "migration-dev-key",
            "MIGRATION_DATABASE_URL": owner_url,
            "DATABASE_URL": owner_url,
        }
    )

    def run_alembic(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "alembic", *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    try:
        upgrade = run_alembic("upgrade", "head")
        assert upgrade.returncode == 0, upgrade.stderr
        downgrade = run_alembic("downgrade", "-1")
        assert downgrade.returncode == 0, downgrade.stderr
        upgrade_again = run_alembic("upgrade", "head")
        assert upgrade_again.returncode == 0, upgrade_again.stderr
    finally:
        pg_server.server.psql(f'DROP DATABASE IF EXISTS "{database}" WITH (FORCE)')


async def test_migration_creates_vector_and_forced_rls(owner_engine: AsyncEngine) -> None:
    async with owner_engine.connect() as conn:
        version = await conn.scalar(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        )
        assert version is not None

        rows = (
            await conn.execute(
                text(
                    "SELECT relname, relrowsecurity, relforcerowsecurity "
                    "FROM pg_class WHERE relname = ANY(:names)"
                ),
                {"names": TENANT_TABLES},
            )
        ).all()
        assert len(rows) == len(TENANT_TABLES)
        assert all(row.relrowsecurity and row.relforcerowsecurity for row in rows)


async def test_partial_hnsw_and_gin_indexes_exist(owner_engine: AsyncEngine) -> None:
    async with owner_engine.connect() as conn:
        definitions = dict(
            (
                await conn.execute(
                    text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'chunks'")
                )
            ).all()
        )
    assert "USING hnsw" in definitions["idx_chunks_emb"]
    assert "WHERE (is_active = true)" in definitions["idx_chunks_emb"]
    assert "USING gin" in definitions["idx_chunks_tsv"]
    assert "WHERE (is_active = true)" in definitions["idx_chunks_tsv"]


async def test_app_role_cannot_see_other_tenant(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_a, tenant_b = uuid4(), uuid4()
    doc_a, doc_b = uuid4(), uuid4()
    group_a, group_b = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_a, "Tenant A")
        await _insert_tenant(conn, tenant_b, "Tenant B")
        await _insert_document(
            conn,
            document_id=doc_a,
            group_id=group_a,
            tenant_id=tenant_a,
            title="A",
        )
        await _insert_document(
            conn,
            document_id=doc_b,
            group_id=group_b,
            tenant_id=tenant_b,
            title="B",
        )

    async with app_engine.begin() as conn:
        await _set_tenant(conn, tenant_a)
        visible = set((await conn.execute(text("SELECT id FROM documents"))).scalars())
        assert visible == {doc_a}

    async with app_engine.begin() as conn:
        await _set_tenant(conn, tenant_b)
        visible = set((await conn.execute(text("SELECT id FROM documents"))).scalars())
        assert visible == {doc_b}

    async with app_engine.begin() as conn:
        visible = set((await conn.execute(text("SELECT id FROM documents"))).scalars())
        assert visible == set()


async def test_rls_blocks_cross_tenant_insert(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_a, tenant_b = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_a, "A")
        await _insert_tenant(conn, tenant_b, "B")

    with pytest.raises(DBAPIError):
        async with app_engine.begin() as conn:
            await _set_tenant(conn, tenant_a)
            await _insert_document(
                conn,
                document_id=uuid4(),
                group_id=uuid4(),
                tenant_id=tenant_b,
                title="forbidden",
            )


async def test_hybrid_search_filters_acl_before_ranking(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_id = uuid4()
    doc_id = uuid4()
    support_chunk, admin_chunk = uuid4(), uuid4()
    support_text = "Политика возврата средств: деньги возвращаются в течение 14 дней."
    admin_text = "Инструкция администратора по ручному возврату средств."
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "ACL tenant")
        await _insert_document(
            conn,
            document_id=doc_id,
            group_id=uuid4(),
            tenant_id=tenant_id,
            title="Refund policy",
        )
        await _insert_chunk(
            conn,
            chunk_id=support_chunk,
            document_id=doc_id,
            tenant_id=tenant_id,
            content=support_text,
            acl=["all", "support"],
        )
        await _insert_chunk(
            conn,
            chunk_id=admin_chunk,
            document_id=doc_id,
            tenant_id=tenant_id,
            content=admin_text,
            # Deliberately no "all": only users with the "admin" role may see it.
            acl=["admin"],
        )

    async with AsyncSession(app_engine, expire_on_commit=False) as session:
        async with session.begin():
            await _set_tenant(session, tenant_id)
            hits = await hybrid_search(
                session,
                tenant_id=tenant_id,
                user_roles=["all", "support"],
                query_embedding=BASE_VECTOR,
                query_text="возврат средств",
            )
    ids = {hit.chunk_id for hit in hits}
    assert support_chunk in ids
    assert admin_chunk not in ids
    assert all("администратора" not in hit.content for hit in hits)


async def test_blue_green_switches_active_version(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_id = uuid4()
    group_id = uuid4()
    old_doc, new_doc = uuid4(), uuid4()
    old_chunk = uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Blue/Green")
        await _insert_document(
            conn,
            document_id=old_doc,
            group_id=group_id,
            tenant_id=tenant_id,
            title="v1",
            version=1,
        )
        await _insert_chunk(
            conn,
            chunk_id=old_chunk,
            document_id=old_doc,
            tenant_id=tenant_id,
            content="старая версия",
        )
        await _insert_document(
            conn,
            document_id=new_doc,
            group_id=group_id,
            tenant_id=tenant_id,
            title="v2",
            version=2,
            status="embedding",
        )

    content = "новая версия документа"
    payload = ChunkPayload(
        document_id=new_doc,
        tenant_id=tenant_id,
        version=2,
        is_active=False,
        content=content,
        page_number=1,
        section_title="intro",
        acl=["all"],
        embed_model="test-embed",
        embed_dim=768,
        content_hash=_hash(content),
        embedding=BASE_VECTOR,
    )
    async with AsyncSession(app_engine, expire_on_commit=False) as session:
        async with session.begin():
            await _set_tenant(session, tenant_id)
            await upsert_chunks_blue_green(
                session,
                document_id=new_doc,
                tenant_id=tenant_id,
                new_version=2,
                chunks=[payload],
            )

    async with owner_engine.connect() as conn:
        rows = (
            await conn.execute(
                text("SELECT document_id, is_active FROM chunks WHERE tenant_id = :tid"),
                {"tid": tenant_id},
            )
        ).all()
    active = {row.document_id for row in rows if row.is_active}
    assert active == {new_doc}
    assert old_chunk not in active


async def test_refund_is_idempotent(owner_engine: AsyncEngine, app_engine: AsyncEngine) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Refunds")
        await _insert_user(conn, tenant_id, user_id, "refund@example.com")
        await conn.execute(
            text(
                "INSERT INTO payments "
                "(payment_id, tenant_id, user_id, amount, currency, status) "
                "VALUES ('pay_1', :tid, :uid, 100.00, 'RUB', 'succeeded')"
            ),
            {"tid": tenant_id, "uid": user_id},
        )

    key = uuid4()
    args = RefundToolArgs(
        payment_id="pay_1",
        amount=Decimal("100.00"),
        currency="RUB",
        reason="customer request",
        idempotency_key=key,
    )
    async with AsyncSession(app_engine, expire_on_commit=False) as session:
        async with session.begin():
            await _set_tenant(session, tenant_id)
            first = await create_refund_idempotent(
                session, args=args, tenant_id=tenant_id, user_id=user_id
            )
        async with session.begin():
            await _set_tenant(session, tenant_id)
            second = await create_refund_idempotent(
                session, args=args, tenant_id=tenant_id, user_id=user_id
            )

    assert first["status"] == "created"
    assert second["status"] == "already_exists"
    assert first["refund_id"] == second["refund_id"]

    async with owner_engine.connect() as conn:
        count = await conn.scalar(
            text("SELECT count(*) FROM refunds WHERE tenant_id = :tid"),
            {"tid": tenant_id},
        )
    assert count == 1


async def test_ticket_is_idempotent(owner_engine: AsyncEngine, app_engine: AsyncEngine) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Tickets")
        await _insert_user(conn, tenant_id, user_id, "ticket@example.com")

    key = uuid4()
    args = SupportTicketToolArgs(
        subject="Не приходит письмо",
        description="Письмо с подтверждением не пришло за 30 минут.",
        idempotency_key=key,
    )
    async with AsyncSession(app_engine, expire_on_commit=False) as session:
        async with session.begin():
            await _set_tenant(session, tenant_id)
            first = await create_ticket_idempotent(
                session, args=args, tenant_id=tenant_id, user_id=user_id
            )
        async with session.begin():
            await _set_tenant(session, tenant_id)
            second = await create_ticket_idempotent(
                session, args=args, tenant_id=tenant_id, user_id=user_id
            )
    assert first["status"] == "created"
    assert second["status"] == "already_exists"
    assert first["ticket_id"] == second["ticket_id"]


async def test_audit_log_is_append_only(owner_engine: AsyncEngine, app_engine: AsyncEngine) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    trace_id = uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Audit")
        await _insert_user(conn, tenant_id, user_id, "audit@example.com")

    async with AsyncSession(app_engine, expire_on_commit=False) as session:
        async with session.begin():
            await _set_tenant(session, tenant_id)
            await session.execute(
                text(
                    "INSERT INTO audit_logs (tenant_id, user_id, trace_id, action, details) "
                    "VALUES (:tid, :uid, :trace, :action, '{}'::jsonb)"
                ),
                {
                    "tid": tenant_id,
                    "uid": user_id,
                    "trace": trace_id,
                    "action": AuditActionType.ASK_QUERY.value,
                },
            )

    with pytest.raises(DBAPIError, match="append-only"):
        async with owner_engine.begin() as conn:
            await conn.execute(
                text("UPDATE audit_logs SET action = 'tampered' WHERE tenant_id = :tid"),
                {"tid": tenant_id},
            )
    with pytest.raises(DBAPIError, match="append-only"):
        async with owner_engine.begin() as conn:
            await conn.execute(
                text("DELETE FROM audit_logs WHERE tenant_id = :tid"),
                {"tid": tenant_id},
            )


async def test_next_version_and_thread_ownership(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_id, user_a, user_b = uuid4(), uuid4(), uuid4()
    group_id, doc_id = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Versions")
        await _insert_user(conn, tenant_id, user_a, "a@example.com")
        await _insert_user(conn, tenant_id, user_b, "b@example.com")
        await _insert_document(
            conn,
            document_id=doc_id,
            group_id=group_id,
            tenant_id=tenant_id,
            title="v1",
        )

    async with AsyncSession(app_engine, expire_on_commit=False) as session:
        async with session.begin():
            await _set_tenant(session, tenant_id)
            assert await next_version(session, document_group_id=group_id, tenant_id=tenant_id) == 2
            assert (
                await claim_thread(
                    session, thread_id="thread-1", tenant_id=tenant_id, user_id=user_a
                )
                is True
            )
            assert (
                await claim_thread(
                    session, thread_id="thread-1", tenant_id=tenant_id, user_id=user_a
                )
                is True
            )
            assert (
                await claim_thread(
                    session, thread_id="thread-1", tenant_id=tenant_id, user_id=user_b
                )
                is False
            )
