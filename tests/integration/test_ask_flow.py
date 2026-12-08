"""End-to-end /ask: retrieval, threshold, cache isolation, PII and SSE."""

from __future__ import annotations

import hashlib
from uuid import UUID, uuid4

import httpx
import pytest
from app.api.deps import get_quota_service, get_rag_service
from app.core.config import Settings, get_settings
from app.core.errors import QuotaExceededError
from app.main import create_app
from app.schemas.contracts import SSEStreamEvent, TenantTokenQuotaStatus
from app.services.pii_guard import PiiMasker
from app.services.rag.cache import SemanticCache
from app.services.rag.generator import REFUSAL_TEXT
from app.services.rag.retriever import RAGRetriever
from app.services.rag.service import RAGService
from redis.asyncio import Redis, from_url
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    async_sessionmaker,
)

pytestmark = pytest.mark.integration

BASE_VECTOR = [1.0] + [0.0] * 767


class FakeEmbedder:
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [BASE_VECTOR for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return BASE_VECTOR


class FakeReranker:
    def __init__(self, value: float = 0.9) -> None:
        self.value = value
        self.calls = 0

    async def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls += 1
        return [self.value for _ in texts]


class RecordingGenerator:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls = 0
        self.last_context = ""

    async def stream(self, *, question: str, context: str):
        self.calls += 1
        self.last_context = context
        for index in range(0, len(self.answer), 7):
            yield self.answer[index : index + 7]


class FakeQuota:
    def __init__(self, *, exceeded: bool = False) -> None:
        self.exceeded = exceeded
        self.tokens = 0
        self.reserved = 0

    async def reserve(self, tenant_id: UUID, expected: int):
        if self.exceeded:
            raise QuotaExceededError()
        self.reserved = expected
        return TenantTokenQuotaStatus(
            tenant_id=tenant_id,
            daily_limit=1_000_000,
            tokens_used=expected,
            remaining_tokens=1_000_000 - expected,
            is_exceeded=False,
        )

    async def settle(self, tenant_id: UUID, *, reserved: int, actual: int):
        self.tokens += actual
        return TenantTokenQuotaStatus(
            tenant_id=tenant_id,
            daily_limit=1_000_000,
            tokens_used=actual,
            remaining_tokens=1_000_000 - actual,
            is_exceeded=False,
        )


class FakeLimiter:
    async def consume(self, *, tenant_id: UUID, user_id: UUID) -> float:
        return 1.0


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


def _settings() -> Settings:
    return get_settings().model_copy(
        update={
            "embedding_model": "test-embed",
            "reranker_threshold": 0.35,
            "retrieval_top_k": 10,
            "rerank_top_k": 5,
            "max_context_tokens": 2000,
            "chunk_chars_per_token": 3.2,
            "cache_ttl_seconds": 120,
        }
    )


def _service(
    app_engine: AsyncEngine,
    redis_client: Redis,
    *,
    reranker: FakeReranker,
    generator: RecordingGenerator,
) -> RAGService:
    factory = async_sessionmaker(app_engine, expire_on_commit=False)
    settings = _settings()
    return RAGService(
        retriever=RAGRetriever(factory, settings),
        reranker=reranker,
        generator=generator,
        cache=SemanticCache(redis_client, ttl_seconds=settings.cache_ttl_seconds),
        embedder=FakeEmbedder(),
        masker=PiiMasker(redis_client, secret="integration-secret-0123456789"),
        settings=settings,
        session_factory=factory,
    )


async def _seed(
    owner_engine: AsyncEngine,
    *,
    tenant_id: UUID,
    user_id: UUID,
    content: str,
    acl: list[str] | None = None,
) -> tuple[UUID, UUID]:
    document_id, group_id = uuid4(), uuid4()
    content_hash = hashlib.sha256(content.encode()).hexdigest()
    vector = "[" + ",".join("1.00000000" if i == 0 else "0.00000000" for i in range(768)) + "]"
    async with owner_engine.begin() as conn:
        await conn.execute(
            text("INSERT INTO tenants (id, name) VALUES (:id, :name)"),
            {"id": tenant_id, "name": f"ask-{tenant_id}"},
        )
        await conn.execute(
            text("INSERT INTO users (id, tenant_id, email) VALUES (:id, :tid, :email)"),
            {"id": user_id, "tid": tenant_id, "email": f"{user_id}@example.com"},
        )
        await conn.execute(
            text(
                "INSERT INTO documents "
                "(id, document_group_id, tenant_id, title, s3_path, version, status, acl) "
                "VALUES (:id, :group, :tid, 'Политика', 'k', 1, 'ready', "
                "CAST(:acl AS text[]))"
            ),
            {
                "id": document_id,
                "group": group_id,
                "tid": tenant_id,
                "acl": acl or ["all"],
            },
        )
        await conn.execute(
            text(
                "INSERT INTO chunks "
                "(id, document_id, tenant_id, version, is_active, content, page_number, "
                " section_title, acl, embed_model, embed_dim, content_hash, embedding) "
                "VALUES (:id, :doc, :tid, 1, TRUE, :content, 1, 'Возвраты', "
                " CAST(:acl AS text[]), 'test-embed', 768, :hash, CAST(:emb AS vector))"
            ),
            {
                "id": uuid4(),
                "doc": document_id,
                "tid": tenant_id,
                "content": content,
                "acl": acl or ["all"],
                "hash": content_hash,
                "emb": vector,
            },
        )
    return document_id, group_id


async def _collect(stream) -> list[SSEStreamEvent]:
    return [event async for event in stream]


async def test_answer_has_citations_and_cache_hit(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    redis_client: Redis,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    document_id, _ = await _seed(
        owner_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        content="Политика возврата: деньги приходят за 14 дней.",
    )
    generator = RecordingGenerator("Деньги приходят за 14 дней [1].")
    service = _service(app_engine, redis_client, reranker=FakeReranker(0.9), generator=generator)

    first = await _collect(
        service.ask_stream(
            tenant_id=tenant_id,
            user_id=user_id,
            user_roles=["all"],
            query="возврат денег",
            trace_id=uuid4(),
        )
    )
    tokens = [event.data for event in first if event.event == "token"]
    assert "".join(tokens).startswith("Деньги приходят")
    citations = [event.data for event in first if event.event == "citations"][0]
    assert citations[0].document_id == document_id
    assert first[-1].event == "done"

    cache_keys = await redis_client.keys("rag_cache:*")
    assert len(cache_keys) == 1

    second = await _collect(
        service.ask_stream(
            tenant_id=tenant_id,
            user_id=user_id,
            user_roles=["all"],
            query="возврат денег",
            trace_id=uuid4(),
        )
    )
    assert generator.calls == 1
    assert "".join(event.data for event in second if event.event == "token").startswith(
        "Деньги приходят"
    )

    async with owner_engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT details FROM audit_logs "
                    "WHERE tenant_id = :tid AND action = 'ask_query' "
                    "ORDER BY created_at"
                ),
                {"tid": tenant_id},
            )
        ).scalars()
    details = list(rows)
    assert details[0]["grounded"] is True
    assert details[-1]["cached"] is True


async def test_low_score_refuses_without_llm_and_caches_refusal(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    redis_client: Redis,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    await _seed(
        owner_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        content="Политика возврата: деньги приходят за 14 дней.",
    )
    generator = RecordingGenerator("не должен вызываться")
    service = _service(app_engine, redis_client, reranker=FakeReranker(0.1), generator=generator)
    events = await _collect(
        service.ask_stream(
            tenant_id=tenant_id,
            user_id=user_id,
            user_roles=["all"],
            query="как сварить борщ",
            trace_id=uuid4(),
        )
    )
    assert generator.calls == 0
    assert [event.data for event in events if event.event == "token"] == [REFUSAL_TEXT]
    assert await redis_client.keys("rag_cache:*")


async def test_cache_is_isolated_by_roles(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    redis_client: Redis,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    await _seed(
        owner_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        content="Политика возврата: деньги приходят за 14 дней.",
    )
    generator = RecordingGenerator("Ответ [1].")
    service = _service(app_engine, redis_client, reranker=FakeReranker(0.9), generator=generator)

    for roles in (["hr", "all"], ["sales", "all"]):
        await _collect(
            service.ask_stream(
                tenant_id=tenant_id,
                user_id=user_id,
                user_roles=roles,
                query="возврат",
                trace_id=uuid4(),
            )
        )
    assert generator.calls == 2
    assert len(await redis_client.keys("rag_cache:*")) == 2


async def test_kb_version_bump_invalidates_cache(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    redis_client: Redis,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    await _seed(
        owner_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        content="Политика возврата: деньги приходят за 14 дней.",
    )
    generator = RecordingGenerator("Ответ [1].")
    service = _service(app_engine, redis_client, reranker=FakeReranker(0.9), generator=generator)
    args = dict(
        tenant_id=tenant_id,
        user_id=user_id,
        user_roles=["all"],
        query="возврат",
    )
    await _collect(service.ask_stream(trace_id=uuid4(), **args))
    await redis_client.set(f"kb_version:{tenant_id}", "1")
    await _collect(service.ask_stream(trace_id=uuid4(), **args))
    assert generator.calls == 2


async def test_pii_is_masked_before_llm_and_restored(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    redis_client: Redis,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    trace_id = uuid4()
    await _seed(
        owner_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        content="Если вопрос по возврату, звони +7 999 123-45-67.",
    )
    generator = RecordingGenerator("Звони [PHONE_1] по возврату.")
    service = _service(app_engine, redis_client, reranker=FakeReranker(0.9), generator=generator)
    events = await _collect(
        service.ask_stream(
            tenant_id=tenant_id,
            user_id=user_id,
            user_roles=["all"],
            query="возврат",
            trace_id=trace_id,
        )
    )
    assert "+7 999" not in generator.last_context
    assert "[PHONE_1]" in generator.last_context
    answer = "".join(event.data for event in events if event.event == "token")
    assert "+7 999 123-45-67" in answer
    assert await redis_client.get(f"pii_map:{trace_id}") is None
    # Answers that contained PII are not cached.
    assert await redis_client.keys("rag_cache:*") == []


async def test_cancelled_stream_is_not_cached(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    redis_client: Redis,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    await _seed(
        owner_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        content="Политика возврата: деньги приходят за 14 дней.",
    )
    generator = RecordingGenerator("очень длинный ответ " * 20)
    service = _service(app_engine, redis_client, reranker=FakeReranker(0.9), generator=generator)
    stream = service.ask_stream(
        tenant_id=tenant_id,
        user_id=user_id,
        user_roles=["all"],
        query="возврат",
        trace_id=uuid4(),
    )
    first = await anext(stream)
    assert first.event == "token"
    await stream.aclose()
    assert await redis_client.keys("rag_cache:*") == []


async def test_http_sse_contract(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    redis_client: Redis,
    auth_headers,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    await _seed(
        owner_engine,
        tenant_id=tenant_id,
        user_id=user_id,
        content="Политика возврата: деньги приходят за 14 дней.",
    )
    generator = RecordingGenerator("Деньги приходят за 14 дней [1].")
    service = _service(app_engine, redis_client, reranker=FakeReranker(0.9), generator=generator)
    quota = FakeQuota()

    application = create_app()
    application.state.rag_service = service
    application.state.quota = quota
    application.state.rate_limiter = FakeLimiter()
    application.dependency_overrides[get_rag_service] = lambda: service
    application.dependency_overrides[get_quota_service] = lambda: quota

    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/ask",
            headers=auth_headers(tenant_id=tenant_id, roles=["support"]),
            json={"question": "возврат денег", "use_cache": False},
        )
    application.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.text
    assert "event: token" in body
    assert "event: citations" in body
    assert "event: done" in body
    assert "Деньги" in body
    assert quota.tokens > 0


async def test_quota_exceeded_returns_429(
    app_engine: AsyncEngine,
    redis_client: Redis,
    auth_headers,
) -> None:
    service = _service(
        app_engine,
        redis_client,
        reranker=FakeReranker(0.9),
        generator=RecordingGenerator("Ответ"),
    )
    quota = FakeQuota(exceeded=True)
    application = create_app()
    application.state.rag_service = service
    application.state.quota = quota
    application.state.rate_limiter = FakeLimiter()
    application.dependency_overrides[get_rag_service] = lambda: service
    application.dependency_overrides[get_quota_service] = lambda: quota

    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/ask",
            headers=auth_headers(tenant_id=uuid4()),
            json={"question": "возврат"},
        )
    application.dependency_overrides.clear()
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "QUOTA_EXCEEDED"
