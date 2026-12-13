"""Database integration tests: migrations, RLS, ACL, Blue/Green, idempotency."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from app.db.repositories.business_repo import (
    claim_thread,
    create_refund_idempotent,
    create_ticket_idempotent,
)
from app.db.repositories.chunk_repo import (
    _vector_literal,
    get_chunks_by_hashes,
    hybrid_search,
    hybrid_search_with_stats,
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


def _payload(
    *,
    document_id: UUID,
    tenant_id: UUID,
    version: int,
    content: str,
    embedding: list[float] | None = None,
    acl: list[str] | None = None,
) -> ChunkPayload:
    return ChunkPayload(
        document_id=document_id,
        tenant_id=tenant_id,
        version=version,
        is_active=False,
        content=content,
        page_number=1,
        section_title="test",
        acl=acl or ["all"],
        embed_model="test-embed",
        embed_dim=768,
        content_hash=_hash(content),
        embedding=embedding or BASE_VECTOR,
    )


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


async def _insert_payment(
    conn,
    *,
    payment_id: str,
    tenant_id: UUID,
    user_id: UUID,
    amount: str = "100.00",
    currency: str = "RUB",
    status: str = "succeeded",
) -> None:
    await conn.execute(
        text(
            "INSERT INTO payments "
            "(payment_id, tenant_id, user_id, amount, currency, status) "
            "VALUES (:payment_id, :tid, :uid, :amount, :currency, :status)"
        ),
        {
            "payment_id": payment_id,
            "tid": tenant_id,
            "uid": user_id,
            "amount": Decimal(amount),
            "currency": currency,
            "status": status,
        },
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
    assert "UNIQUE" in definitions["uq_chunks_document_content_hash"]


async def test_chunks_is_partitioned_per_bucket(owner_engine: AsyncEngine) -> None:
    """Every bucket is a real table with its own graph and its own RLS."""
    async with owner_engine.connect() as conn:
        kind = (
            await conn.execute(
                text("SELECT relkind::text FROM pg_class WHERE relname = 'chunks'")
            )
        ).scalar_one()
        assert kind == "p", "chunks must be a partitioned table"

        partitions = (
            await conn.execute(
                text(
                    "SELECT count(*) FROM pg_inherits "
                    "JOIN pg_class parent ON parent.oid = inhparent "
                    "WHERE parent.relname = 'chunks'"
                )
            )
        ).scalar_one()
        hnsw_indexes = (
            await conn.execute(
                text(
                    "SELECT count(*) FROM pg_indexes "
                    "WHERE tablename LIKE 'chunks\\_p%' AND indexdef LIKE '%USING hnsw%'"
                )
            )
        ).scalar_one()
        secured = (
            await conn.execute(
                text(
                    "SELECT count(*) FROM pg_class "
                    "WHERE relname LIKE 'chunks\\_p%' AND relkind = 'r' "
                    "AND relrowsecurity AND relforcerowsecurity"
                )
            )
        ).scalar_one()

    assert partitions == 256
    assert hnsw_indexes == partitions
    assert secured == partitions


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


async def test_hybrid_search_reports_branch_row_counts(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    """A short vector branch must be countable, not inferred from the fused page."""
    tenant_id = uuid4()
    doc_id = uuid4()
    support_chunk, admin_chunk = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Stats tenant")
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
            content="Политика возврата средств: деньги возвращаются в течение 14 дней.",
            acl=["all", "support"],
        )
        await _insert_chunk(
            conn,
            chunk_id=admin_chunk,
            document_id=doc_id,
            tenant_id=tenant_id,
            content="Инструкция администратора по ручному возврату средств.",
            acl=["admin"],
        )

    async with AsyncSession(app_engine, expire_on_commit=False) as session:
        async with session.begin():
            await _set_tenant(session, tenant_id)
            chunks, stats = await hybrid_search_with_stats(
                session,
                tenant_id=tenant_id,
                user_roles=["all", "support"],
                query_embedding=BASE_VECTOR,
                query_text="возврат средств",
            )

    assert [chunk.chunk_id for chunk in chunks] == [support_chunk]
    # Both branches see exactly the one chunk the ACL lets through; the admin
    # chunk matches the full-text query but must not be counted.
    assert stats.vector_hits == 1
    assert stats.fts_hits == 1
    assert stats.vector_top_k == 30
    assert stats.rrf_top_k == 20
    assert stats.returned == 1
    assert stats.vector_short is True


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


async def test_redelivery_does_not_duplicate_chunks(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_id, group_id, document_id = uuid4(), uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Dedupe")
        await _insert_document(
            conn,
            document_id=document_id,
            group_id=group_id,
            tenant_id=tenant_id,
            title="dedupe",
            version=2,
            status="embedding",
        )

    payload = [
        _payload(
            document_id=document_id,
            tenant_id=tenant_id,
            version=2,
            content="повторно доставленный чанк",
        )
    ]
    for _ in range(2):
        async with AsyncSession(app_engine, expire_on_commit=False) as session:
            async with session.begin():
                await _set_tenant(session, tenant_id)
                await upsert_chunks_blue_green(
                    session,
                    document_id=document_id,
                    tenant_id=tenant_id,
                    new_version=2,
                    chunks=payload,
                )

    async with owner_engine.connect() as conn:
        count = await conn.scalar(
            text("SELECT count(*) FROM chunks WHERE document_id = :doc"),
            {"doc": document_id},
        )
        active = await conn.scalar(
            text("SELECT count(*) FROM chunks WHERE document_id = :doc AND is_active = TRUE"),
            {"doc": document_id},
        )
    assert count == 1
    assert active == 1


async def test_get_chunks_by_hashes_is_tenant_scoped(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_a, tenant_b = uuid4(), uuid4()
    doc_a, doc_b = uuid4(), uuid4()
    content = "одинаковый текст в двух тенантах"
    vector_a = [1.0] + [0.0] * 767
    vector_b = [0.0, 1.0] + [0.0] * 766
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_a, "Embedding tenant A")
        await _insert_tenant(conn, tenant_b, "Embedding tenant B")
        for tenant_id, document_id, vector in (
            (tenant_a, doc_a, vector_a),
            (tenant_b, doc_b, vector_b),
        ):
            await _insert_document(
                conn,
                document_id=document_id,
                group_id=uuid4(),
                tenant_id=tenant_id,
                title="dedupe",
            )
            await _insert_chunk(
                conn,
                chunk_id=uuid4(),
                document_id=document_id,
                tenant_id=tenant_id,
                content=content,
                embedding=vector,
            )

    content_hash = _hash(content)
    for tenant_id, expected in ((tenant_a, vector_a), (tenant_b, vector_b)):
        async with AsyncSession(app_engine, expire_on_commit=False) as session:
            async with session.begin():
                await _set_tenant(session, tenant_id)
                found = await get_chunks_by_hashes(
                    session,
                    tenant_id=tenant_id,
                    hashes=[content_hash],
                    embed_model="test-embed",
                )
        assert found[content_hash] == expected


async def test_refund_is_idempotent(owner_engine: AsyncEngine, app_engine: AsyncEngine) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Refunds")
        await _insert_user(conn, tenant_id, user_id, "refund@example.com")
        await _insert_payment(conn, payment_id="pay_1", tenant_id=tenant_id, user_id=user_id)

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


async def _refund(
    app_engine: AsyncEngine,
    *,
    tenant_id: UUID,
    user_id: UUID,
    payment_id: str,
    amount: str,
    currency: str = "RUB",
    key: UUID | None = None,
) -> dict[str, Any]:
    args = RefundToolArgs(
        payment_id=payment_id,
        amount=Decimal(amount),
        currency=currency,
        reason="customer request",
        idempotency_key=key or uuid4(),
    )
    async with AsyncSession(app_engine, expire_on_commit=False) as session:
        async with session.begin():
            await _set_tenant(session, tenant_id)
            return await create_refund_idempotent(
                session, args=args, tenant_id=tenant_id, user_id=user_id
            )


async def test_refund_rejects_foreign_payment(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_id = uuid4()
    owner_user, attacker = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Foreign refund")
        await _insert_user(conn, tenant_id, owner_user, "owner@example.com")
        await _insert_user(conn, tenant_id, attacker, "attacker@example.com")
        await _insert_payment(conn, payment_id="pay_owner", tenant_id=tenant_id, user_id=owner_user)

    result = await _refund(
        app_engine,
        tenant_id=tenant_id,
        user_id=attacker,
        payment_id="pay_owner",
        amount="10.00",
    )
    assert result["status"] == "payment_not_found"


async def test_refund_rejects_amount_above_payment(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Over refund")
        await _insert_user(conn, tenant_id, user_id, "over@example.com")
        await _insert_payment(conn, payment_id="pay_over", tenant_id=tenant_id, user_id=user_id)

    result = await _refund(
        app_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        payment_id="pay_over",
        amount="150.00",
    )
    assert result["status"] == "amount_exceeds_remaining"

    async with owner_engine.connect() as conn:
        count = await conn.scalar(
            text("SELECT count(*) FROM refunds WHERE tenant_id = :tid"),
            {"tid": tenant_id},
        )
    assert count == 0


async def test_refund_total_cannot_exceed_payment(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Partial refunds")
        await _insert_user(conn, tenant_id, user_id, "partial@example.com")
        await _insert_payment(conn, payment_id="pay_partial", tenant_id=tenant_id, user_id=user_id)

    first = await _refund(
        app_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        payment_id="pay_partial",
        amount="60.00",
    )
    second = await _refund(
        app_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        payment_id="pay_partial",
        amount="60.00",
    )
    assert first["status"] == "created"
    assert second["status"] == "amount_exceeds_remaining"

    async with owner_engine.connect() as conn:
        total = await conn.scalar(
            text("SELECT sum(amount) FROM refunds WHERE tenant_id = :tid"),
            {"tid": tenant_id},
        )
    assert total == Decimal("60.00")


async def test_refund_rejects_currency_mismatch(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Currency")
        await _insert_user(conn, tenant_id, user_id, "currency@example.com")
        await _insert_payment(conn, payment_id="pay_cur", tenant_id=tenant_id, user_id=user_id)

    result = await _refund(
        app_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        payment_id="pay_cur",
        amount="10.00",
        currency="USD",
    )
    assert result["status"] == "currency_mismatch"


async def test_refund_rejects_pending_payment(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Pending")
        await _insert_user(conn, tenant_id, user_id, "pending@example.com")
        await _insert_payment(
            conn,
            payment_id="pay_pending",
            tenant_id=tenant_id,
            user_id=user_id,
            status="pending",
        )

    result = await _refund(
        app_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        payment_id="pay_pending",
        amount="10.00",
    )
    assert result["status"] == "payment_not_refundable"


async def test_refund_key_is_scoped_to_tenant(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    """The same idempotency key in two tenants must not collide."""
    tenant_a, tenant_b = uuid4(), uuid4()
    user_a, user_b = uuid4(), uuid4()
    shared_key = uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_a, "Key tenant A")
        await _insert_tenant(conn, tenant_b, "Key tenant B")
        await _insert_user(conn, tenant_a, user_a, "a@example.com")
        await _insert_user(conn, tenant_b, user_b, "b@example.com")
        await _insert_payment(conn, payment_id="pay_a", tenant_id=tenant_a, user_id=user_a)
        await _insert_payment(conn, payment_id="pay_b", tenant_id=tenant_b, user_id=user_b)

    result_a = await _refund(
        app_engine,
        tenant_id=tenant_a,
        user_id=user_a,
        payment_id="pay_a",
        amount="10.00",
        key=shared_key,
    )
    result_b = await _refund(
        app_engine,
        tenant_id=tenant_b,
        user_id=user_b,
        payment_id="pay_b",
        amount="10.00",
        key=shared_key,
    )
    assert result_a["status"] == "created"
    assert result_b["status"] == "created"
    assert result_a["refund_id"] != result_b["refund_id"]

    async with owner_engine.connect() as conn:
        count = await conn.scalar(
            text("SELECT count(*) FROM refunds WHERE idempotency_key = :key"),
            {"key": shared_key},
        )
    assert count == 2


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


async def test_ticket_same_key_different_arguments_is_conflict(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    async with owner_engine.begin() as conn:
        await _insert_tenant(conn, tenant_id, "Ticket conflict")
        await _insert_user(conn, tenant_id, user_id, "conflict@example.com")

    key = uuid4()
    first_args = SupportTicketToolArgs(
        subject="Не приходит письмо",
        description="Письмо с подтверждением не пришло.",
        idempotency_key=key,
    )
    second_args = SupportTicketToolArgs(
        subject="Другая тема",
        description="Письмо с подтверждением не пришло.",
        idempotency_key=key,
    )
    async with AsyncSession(app_engine, expire_on_commit=False) as session:
        async with session.begin():
            await _set_tenant(session, tenant_id)
            first = await create_ticket_idempotent(
                session, args=first_args, tenant_id=tenant_id, user_id=user_id
            )
        async with session.begin():
            await _set_tenant(session, tenant_id)
            second = await create_ticket_idempotent(
                session, args=second_args, tenant_id=tenant_id, user_id=user_id
            )
    assert first["status"] == "created"
    assert second["status"] == "conflict"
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
