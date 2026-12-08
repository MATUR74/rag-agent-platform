"""Semantic cache keys: tenant, ACL, kb_version and query vector."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest
from app.schemas.contracts import AskResponse, CitationItem
from app.services.rag.cache import (
    SemanticCache,
    acl_hash,
    query_embedding_hash,
)

from tests.rag_fakes import FakeRedis


def _response() -> AskResponse:
    return AskResponse(
        answer="Ответ",
        citations=[
            CitationItem(
                index=1,
                document_id=uuid4(),
                document_group_id=uuid4(),
                document_title="Документ",
                page_number=1,
                quote_snippet="цитата",
            )
        ],
        grounded=True,
        trace_id=uuid4(),
    )


def test_acl_hash_is_order_independent() -> None:
    assert acl_hash(["support", "all"]) == acl_hash(["all", "support"])
    assert acl_hash(["support", "all"]) != acl_hash(["support", "admin"])


def test_query_embedding_hash_is_stable_and_quantized() -> None:
    vector = [0.123456] + [0.0] * 767
    assert query_embedding_hash(vector) == query_embedding_hash(list(vector))
    assert query_embedding_hash(vector) != query_embedding_hash([1.0] + [0.0] * 767)
    assert query_embedding_hash([1.00001] + [0.0] * 767) == query_embedding_hash(
        [0.99999] + [0.0] * 767
    )


def test_key_contains_every_isolation_dimension() -> None:
    tenant_id = uuid4()
    embedding = [1.0] + [0.0] * 767
    key = SemanticCache.key(
        tenant_id=tenant_id,
        roles=["all"],
        kb_version=7,
        embedding=embedding,
    )
    parts = key.split(":")
    assert parts[0] == "rag_cache"
    assert parts[1] == str(tenant_id)
    assert parts[2] == acl_hash(["all"])
    assert parts[3] == "7"
    assert parts[4] == query_embedding_hash(embedding)


@pytest.mark.asyncio
async def test_cache_roundtrip_marks_cached() -> None:
    redis = FakeRedis()
    cache = SemanticCache(redis, ttl_seconds=60)  # type: ignore[arg-type]
    tenant_id = uuid4()
    embedding = [1.0] + [0.0] * 767
    response = _response()

    await cache.set(
        tenant_id=tenant_id,
        roles=["all"],
        kb_version=1,
        embedding=embedding,
        response=response,
    )
    hit = await cache.get(
        tenant_id=tenant_id,
        roles=["all"],
        kb_version=1,
        embedding=embedding,
    )
    assert hit is not None
    assert hit.answer == response.answer
    assert hit.cached is True
    assert redis.ttls[next(iter(redis.data))] == 60


@pytest.mark.asyncio
async def test_other_roles_never_read_the_entry() -> None:
    redis = FakeRedis()
    cache = SemanticCache(redis, ttl_seconds=60)  # type: ignore[arg-type]
    tenant_id = uuid4()
    embedding = [1.0] + [0.0] * 767
    await cache.set(
        tenant_id=tenant_id,
        roles=["hr", "all"],
        kb_version=1,
        embedding=embedding,
        response=_response(),
    )
    miss = await cache.get(
        tenant_id=tenant_id,
        roles=["sales", "all"],
        kb_version=1,
        embedding=embedding,
    )
    assert miss is None


@pytest.mark.asyncio
async def test_version_inside_value_is_rechecked() -> None:
    redis = FakeRedis()
    cache = SemanticCache(redis, ttl_seconds=60)  # type: ignore[arg-type]
    tenant_id = uuid4()
    embedding = [1.0] + [0.0] * 767
    key = cache.key(
        tenant_id=tenant_id,
        roles=["all"],
        kb_version=2,
        embedding=embedding,
    )
    stale = {"kb_version": 1, "response": _response().model_dump(mode="json")}
    await redis.set(key, json.dumps(stale))

    miss = await cache.get(
        tenant_id=tenant_id,
        roles=["all"],
        kb_version=2,
        embedding=embedding,
    )
    assert miss is None


@pytest.mark.asyncio
async def test_disabled_cache_is_a_safe_noop() -> None:
    cache = SemanticCache(None)
    assert cache.enabled is False
    assert await cache.kb_version(uuid4()) == 0
    assert (
        await cache.get(
            tenant_id=uuid4(),
            roles=["all"],
            kb_version=0,
            embedding=[0.0] * 768,
        )
        is None
    )
    await cache.set(
        tenant_id=uuid4(),
        roles=["all"],
        kb_version=0,
        embedding=[0.0] * 768,
        response=_response(),
    )
