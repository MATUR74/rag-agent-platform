"""End-to-end ingestion: worker, Redis Streams, Blue/Green, DLQ, XAUTOCLAIM."""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from app.core.config import Settings, get_settings
from app.db.repositories.chunk_repo import hybrid_search
from app.schemas.contracts import AuditActionType, DocumentStatus, IngestionStreamEvent
from app.services.ingestion.storage import StorageError, build_object_key
from app.workers.ingestion_worker import IngestionWorker
from app.workers.streams import (
    claim_stale,
    ensure_group,
    publish_event,
    read_events,
)
from redis.asyncio import Redis, from_url
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
)

pytestmark = pytest.mark.integration

BASE_VECTOR = [1.0] + [0.0] * 767


class FakeStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    async def put(self, key: str, data: bytes) -> None:
        self.objects[key] = data

    async def get_object(self, key: str) -> bytes:
        if key not in self.objects:
            raise StorageError("Object not found")
        return self.objects[key]


class FakeProvider:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.counter = 0

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors = []
        for _ in texts:
            self.counter += 1
            vectors.append([1.0] + [0.0] * 767)
        return vectors


@pytest.fixture
async def redis_client() -> Redis:
    settings = get_settings()
    client = from_url(settings.redis_url, decode_responses=True)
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


@pytest.fixture
def worker_settings() -> Settings:
    suffix = uuid4().hex[:8]
    return get_settings().model_copy(
        update={
            "ingestion_stream": f"test:ingestion:{suffix}",
            "ingestion_dlq_stream": f"test:ingestion:dlq:{suffix}",
            "ingestion_consumer_group": "test-workers",
            "ingestion_block_ms": 100,
            "ingestion_claim_idle_ms": 1000,
            "embedding_model": "test-embed",
            "chunk_target_tokens": 100,
            "chunk_overlap_tokens": 20,
            "embedding_batch_size": 8,
        }
    )


@pytest.fixture
def storage() -> FakeStorage:
    return FakeStorage()


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def worker(
    app_engine: AsyncEngine,
    redis_client: Redis,
    worker_settings: Settings,
    storage: FakeStorage,
    provider: FakeProvider,
) -> IngestionWorker:
    factory = async_sessionmaker(app_engine, expire_on_commit=False)
    return IngestionWorker(
        redis=redis_client,
        session_factory=factory,
        storage=storage,
        provider=provider,
        settings=worker_settings,
        consumer_name="test-consumer",
    )


async def _create_tenant_and_user(
    owner_engine: AsyncEngine, tenant_id: UUID, user_id: UUID
) -> None:
    async with owner_engine.begin() as conn:
        await conn.execute(
            text("INSERT INTO tenants (id, name) VALUES (:id, :name)"),
            {"id": tenant_id, "name": f"tenant-{tenant_id}"},
        )
        await conn.execute(
            text("INSERT INTO users (id, tenant_id, email) VALUES (:id, :tid, :email)"),
            {"id": user_id, "tid": tenant_id, "email": f"{user_id}@example.com"},
        )


async def _create_document(
    owner_engine: AsyncEngine,
    *,
    document_id: UUID,
    tenant_id: UUID,
    group_id: UUID,
    version: int,
    s3_path: str,
    status: DocumentStatus = DocumentStatus.QUEUED,
) -> None:
    async with owner_engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO documents "
                "(id, document_group_id, tenant_id, title, s3_path, version, status, acl) "
                "VALUES (:id, :group, :tid, 'test', :path, :version, :status, "
                "CAST(:acl AS text[]))"
            ),
            {
                "id": document_id,
                "group": group_id,
                "tid": tenant_id,
                "path": s3_path,
                "version": version,
                "status": status.value,
                "acl": ["all"],
            },
        )


async def _event(
    *,
    tenant_id: UUID,
    user_id: UUID,
    document_id: UUID,
    group_id: UUID,
    version: int,
    s3_path: str,
    attempt: int = 1,
) -> IngestionStreamEvent:
    return IngestionStreamEvent(
        trace_id=uuid4(),
        document_id=document_id,
        document_group_id=group_id,
        tenant_id=tenant_id,
        user_id=user_id,
        s3_path=s3_path,
        version=version,
        acl=["all"],
        attempt=attempt,
    )


async def _fetch_document(owner_engine: AsyncEngine, document_id: UUID) -> tuple[str, str | None]:
    async with owner_engine.connect() as conn:
        row = (
            await conn.execute(
                text("SELECT status, error_reason FROM documents WHERE id = :id"),
                {"id": document_id},
            )
        ).one()
    return row.status, row.error_reason


async def _active_chunk_contents(owner_engine: AsyncEngine, tenant_id: UUID) -> list[str]:
    async with owner_engine.connect() as conn:
        rows = (
            await conn.execute(
                text("SELECT content FROM chunks WHERE tenant_id = :tid AND is_active = TRUE"),
                {"tid": tenant_id},
            )
        ).scalars()
    return list(rows)


async def test_worker_indexes_document_and_bumps_kb_version(
    owner_engine: AsyncEngine,
    worker: IngestionWorker,
    redis_client: Redis,
    storage: FakeStorage,
    worker_settings: Settings,
) -> None:
    tenant_id, user_id, group_id, document_id = uuid4(), uuid4(), uuid4(), uuid4()
    await _create_tenant_and_user(owner_engine, tenant_id, user_id)
    key = build_object_key(
        tenant_id=tenant_id,
        document_group_id=group_id,
        version=1,
        filename="policy.txt",
    )
    content = "Политика возврата: деньги приходят за 14 дней. Поддержка отвечает 24/7."
    await storage.put(key, content.encode("utf-8"))
    await _create_document(
        owner_engine,
        document_id=document_id,
        tenant_id=tenant_id,
        group_id=group_id,
        version=1,
        s3_path=key,
    )

    event = await _event(
        tenant_id=tenant_id,
        user_id=user_id,
        document_id=document_id,
        group_id=group_id,
        version=1,
        s3_path=key,
    )
    await publish_event(redis_client, worker_settings.ingestion_stream, event)
    await worker.run(once=True)

    status, error = await _fetch_document(owner_engine, document_id)
    assert status == DocumentStatus.READY.value
    assert error is None
    contents = await _active_chunk_contents(owner_engine, tenant_id)
    assert any("14 дней" in item for item in contents)
    assert await redis_client.get(f"kb_version:{tenant_id}") == "1"

    async with owner_engine.connect() as conn:
        actions = (
            await conn.execute(
                text("SELECT action FROM audit_logs WHERE tenant_id = :tid AND action = :action"),
                {"tid": tenant_id, "action": AuditActionType.DOCUMENT_ACTIVATED.value},
            )
        ).scalars()
    assert list(actions)

    # The original message was acknowledged by the consumer group.
    pending = await redis_client.xpending(
        worker_settings.ingestion_stream, worker_settings.ingestion_consumer_group
    )
    assert pending["pending"] == 0


async def test_second_upload_reuses_embeddings(
    owner_engine: AsyncEngine,
    worker: IngestionWorker,
    redis_client: Redis,
    storage: FakeStorage,
    provider: FakeProvider,
    worker_settings: Settings,
) -> None:
    tenant_id, user_id = uuid4(), uuid4()
    await _create_tenant_and_user(owner_engine, tenant_id, user_id)
    content = "Одинаковый текст для дедупликации векторов."

    documents = [(uuid4(), uuid4(), 1), (uuid4(), uuid4(), 1)]
    for document_id, group_id, version in documents:
        key = build_object_key(
            tenant_id=tenant_id,
            document_group_id=group_id,
            version=version,
            filename="same.txt",
        )
        await storage.put(key, content.encode())
        await _create_document(
            owner_engine,
            document_id=document_id,
            tenant_id=tenant_id,
            group_id=group_id,
            version=version,
            s3_path=key,
        )
        event = await _event(
            tenant_id=tenant_id,
            user_id=user_id,
            document_id=document_id,
            group_id=group_id,
            version=version,
            s3_path=key,
        )
        await publish_event(redis_client, worker_settings.ingestion_stream, event)
        await worker.run(once=True)

    assert len(provider.calls) == 1
    assert provider.calls[0] == [content]


async def test_blue_green_switches_search_to_new_version(
    owner_engine: AsyncEngine,
    app_engine: AsyncEngine,
    worker: IngestionWorker,
    redis_client: Redis,
    storage: FakeStorage,
    worker_settings: Settings,
) -> None:
    tenant_id, user_id, group_id = uuid4(), uuid4(), uuid4()
    await _create_tenant_and_user(owner_engine, tenant_id, user_id)

    versions = [
        (uuid4(), 1, "Старая политика: возврат за 30 дней."),
        (uuid4(), 2, "Новая политика: возврат за 14 дней."),
    ]
    for document_id, version, content in versions:
        key = build_object_key(
            tenant_id=tenant_id,
            document_group_id=group_id,
            version=version,
            filename="policy.txt",
        )
        await storage.put(key, content.encode())
        await _create_document(
            owner_engine,
            document_id=document_id,
            tenant_id=tenant_id,
            group_id=group_id,
            version=version,
            s3_path=key,
        )
        event = await _event(
            tenant_id=tenant_id,
            user_id=user_id,
            document_id=document_id,
            group_id=group_id,
            version=version,
            s3_path=key,
        )
        await publish_event(redis_client, worker_settings.ingestion_stream, event)
        await worker.run(once=True)

    contents = await _active_chunk_contents(owner_engine, tenant_id)
    assert any("14 дней" in item for item in contents)
    assert not any("30 дней" in item for item in contents)

    async with AsyncSession(app_engine, expire_on_commit=False) as session:
        async with session.begin():
            await session.execute(
                text("SELECT set_config('app.current_tenant_id', :tid, true)"),
                {"tid": str(tenant_id)},
            )
            hits = await hybrid_search(
                session,
                tenant_id=tenant_id,
                user_roles=["all"],
                query_embedding=BASE_VECTOR,
                query_text="возврат дней",
            )
    assert hits
    assert all("30 дней" not in hit.content for hit in hits)


async def test_invalid_document_goes_to_dlq_and_marks_failed(
    owner_engine: AsyncEngine,
    worker: IngestionWorker,
    redis_client: Redis,
    storage: FakeStorage,
    worker_settings: Settings,
) -> None:
    tenant_id, user_id, group_id, document_id = uuid4(), uuid4(), uuid4(), uuid4()
    await _create_tenant_and_user(owner_engine, tenant_id, user_id)
    key = build_object_key(
        tenant_id=tenant_id,
        document_group_id=group_id,
        version=1,
        filename="broken.pdf",
    )
    await storage.put(key, b"this is definitely not a pdf")
    await _create_document(
        owner_engine,
        document_id=document_id,
        tenant_id=tenant_id,
        group_id=group_id,
        version=1,
        s3_path=key,
    )

    event = await _event(
        tenant_id=tenant_id,
        user_id=user_id,
        document_id=document_id,
        group_id=group_id,
        version=1,
        s3_path=key,
        attempt=worker_settings.ingestion_max_attempts,
    )
    await publish_event(redis_client, worker_settings.ingestion_stream, event)
    await worker.run(once=True)

    status, error = await _fetch_document(owner_engine, document_id)
    assert status == DocumentStatus.FAILED.value
    assert error
    assert await redis_client.xlen(worker_settings.ingestion_dlq_stream) == 1

    async with owner_engine.connect() as conn:
        actions = (
            await conn.execute(
                text("SELECT action FROM audit_logs WHERE tenant_id = :tid AND action = :action"),
                {"tid": tenant_id, "action": AuditActionType.DOCUMENT_FAILED.value},
            )
        ).scalars()
    assert list(actions)


async def test_xautoclaim_returns_message_of_dead_consumer(
    worker: IngestionWorker,
    redis_client: Redis,
    worker_settings: Settings,
) -> None:
    await ensure_group(
        redis_client,
        worker_settings.ingestion_stream,
        worker_settings.ingestion_consumer_group,
    )
    event = await _event(
        tenant_id=uuid4(),
        user_id=uuid4(),
        document_id=uuid4(),
        group_id=uuid4(),
        version=1,
        s3_path="tenant/group/v1/file.txt",
    )
    message_id = await publish_event(redis_client, worker_settings.ingestion_stream, event)

    claimed_by_dead = await read_events(
        redis_client,
        stream=worker_settings.ingestion_stream,
        group=worker_settings.ingestion_consumer_group,
        consumer="dead-consumer",
        count=10,
        block_ms=10,
    )
    assert [message.message_id for message in claimed_by_dead] == [message_id]

    reclaimed = await claim_stale(
        redis_client,
        stream=worker_settings.ingestion_stream,
        group=worker_settings.ingestion_consumer_group,
        consumer="new-consumer",
        min_idle_ms=0,
        count=10,
    )
    assert [message.message_id for message in reclaimed] == [message_id]
