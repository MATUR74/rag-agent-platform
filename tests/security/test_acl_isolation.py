"""Security: ACL is applied inside SQL, before ranking; cache roles are isolated."""

from __future__ import annotations

import hashlib
from uuid import uuid4

import pytest
from app.db.repositories.chunk_repo import hybrid_search
from app.services.rag.cache import acl_hash
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

pytestmark = pytest.mark.integration

VECTOR = "[" + ",".join("1.00000000" if index == 0 else "0.00000000" for index in range(768)) + "]"


async def _seed_chunks(owner_engine: AsyncEngine, tenant_id) -> tuple[str, str]:
    public_text = "Публичная политика возврата: 14 дней."
    secret_text = "Секретный финансовый регламент: доступ только финансам."
    async with owner_engine.begin() as conn:
        await conn.execute(
            text("INSERT INTO tenants (id, name) VALUES (:id, 'acl')"),
            {"id": tenant_id},
        )
        document_id, group_id = uuid4(), uuid4()
        await conn.execute(
            text(
                "INSERT INTO documents "
                "(id, document_group_id, tenant_id, title, s3_path, version, status, acl) "
                "VALUES (:id, :group, :tid, 'acl', 'k', 1, 'ready', ARRAY['all'])"
            ),
            {"id": document_id, "group": group_id, "tid": tenant_id},
        )
        for content, acl in (
            (public_text, ["all"]),
            (secret_text, ["finance_secret"]),
        ):
            await conn.execute(
                text(
                    "INSERT INTO chunks "
                    "(id, document_id, tenant_id, version, is_active, content, page_number, "
                    " section_title, acl, embed_model, embed_dim, content_hash, embedding) "
                    "VALUES (:id, :doc, :tid, 1, TRUE, :content, 1, 's', "
                    " CAST(:acl AS text[]), 'test-embed', 768, :hash, CAST(:emb AS vector))"
                ),
                {
                    "id": uuid4(),
                    "doc": document_id,
                    "tid": tenant_id,
                    "content": content,
                    "acl": acl,
                    "hash": hashlib.sha256(content.encode()).hexdigest(),
                    "emb": VECTOR,
                },
            )
    return public_text, secret_text


@pytest.mark.asyncio
async def test_acl_filters_secret_chunk_before_ranking(
    owner_engine: AsyncEngine, app_engine: AsyncEngine
) -> None:
    tenant_id = uuid4()
    public_text, secret_text = await _seed_chunks(owner_engine, tenant_id)

    async def _search(roles: list[str]) -> set[str]:
        async with AsyncSession(app_engine, expire_on_commit=False) as session:
            async with session.begin():
                await session.execute(
                    text("SELECT set_config('app.current_tenant_id', :tid, true)"),
                    {"tid": str(tenant_id)},
                )
                hits = await hybrid_search(
                    session,
                    tenant_id=tenant_id,
                    user_roles=roles,
                    query_embedding=[1.0] + [0.0] * 767,
                    query_text="возврат регламент",
                )
        return {hit.content for hit in hits}

    public_only = await _search(["all"])
    assert public_text in public_only
    assert secret_text not in public_only

    with_finance = await _search(["all", "finance_secret"])
    assert secret_text in with_finance


def test_cache_roles_have_different_keys() -> None:
    assert acl_hash(["all"]) != acl_hash(["all", "finance_secret"])
    assert acl_hash(["finance", "all"]) == acl_hash(["all", "finance"])
