"""Ingestion worker: Redis Streams consumer with retries, DLQ and Blue/Green.

Pipeline per event:
  status=parsing -> download -> parse -> chunk -> dedup embeddings
  -> one transaction: chunks inactive, old versions off, new on, status=ready
  -> after COMMIT: INCR kb_version:{tenant}

The PostgreSQL transaction and the Redis ``INCR`` are intentionally separate:
they are different systems, so the cache version is bumped strictly after commit.
"""

from __future__ import annotations

import asyncio
import os
import signal
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Protocol
from uuid import UUID

from pydantic import ValidationError
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger, trace_id_ctx
from app.core.redis import create_redis_manager
from app.db.repositories.audit_repo import log_action
from app.db.repositories.chunk_repo import upsert_chunks_blue_green
from app.db.repositories.document_repo import get_document, set_status
from app.db.session import dispose_engine, get_session_factory
from app.schemas.contracts import (
    AuditActionType,
    ChunkDraft,
    DocumentStatus,
    IngestionStreamEvent,
    ParsedBlock,
)
from app.services.ingestion.chunker import chunk_blocks
from app.services.ingestion.embedder import (
    EmbeddingError,
    EmbeddingProvider,
    build_embedding_provider,
    embed_chunks,
    load_cached_embeddings,
)
from app.services.ingestion.parser import ParserError, parse_document
from app.services.ingestion.storage import ObjectStorage, StorageError
from app.workers.streams import (
    StreamMessage,
    ack_event,
    claim_stale,
    ensure_group,
    publish_event,
    read_events,
)

logger = get_logger(__name__)


class IngestionError(Exception):
    """A document cannot be ingested; the message is safe for logs."""


class DocumentStorage(Protocol):
    async def get_object(self, key: str) -> bytes: ...


async def parse_and_chunk(
    data: bytes,
    *,
    filename: str,
    settings: Settings,
    acl: list[str],
) -> tuple[list[ParsedBlock], list[ChunkDraft]]:
    """Parse and chunk a document off the event loop.

    PyMuPDF, python-docx and the chunker are CPU-bound and synchronous: running
    them inline would freeze the consumer for the whole document and stall every
    other message in the stream.
    """
    blocks = await asyncio.to_thread(parse_document, data, filename=filename, settings=settings)
    drafts = await asyncio.to_thread(
        chunk_blocks,
        blocks,
        acl=acl,
        target_tokens=settings.chunk_target_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
        chars_per_token=settings.chunk_chars_per_token,
    )
    return blocks, drafts


class IngestionWorker:
    def __init__(
        self,
        *,
        redis: Redis,
        session_factory: async_sessionmaker[AsyncSession],
        storage: DocumentStorage,
        provider: EmbeddingProvider,
        settings: Settings,
        consumer_name: str | None = None,
    ) -> None:
        self._redis = redis
        self._session_factory = session_factory
        self._storage = storage
        self._provider = provider
        self._settings = settings
        self._consumer = consumer_name or f"{socket.gethostname()}-{os.getpid()}"
        self._stop = asyncio.Event()

    def stop(self) -> None:
        """Ask the loop to finish the current message and exit."""
        self._stop.set()

    @property
    def consumer_name(self) -> str:
        return self._consumer

    async def run(self, *, once: bool = False) -> None:
        settings = self._settings
        await ensure_group(
            self._redis, settings.ingestion_stream, settings.ingestion_consumer_group
        )
        while not self._stop.is_set():
            claimed = await claim_stale(
                self._redis,
                stream=settings.ingestion_stream,
                group=settings.ingestion_consumer_group,
                consumer=self._consumer,
                min_idle_ms=settings.ingestion_claim_idle_ms,
                count=settings.ingestion_batch_size,
            )
            for message in claimed:
                await self.process_message(message)
            messages = await read_events(
                self._redis,
                stream=settings.ingestion_stream,
                group=settings.ingestion_consumer_group,
                consumer=self._consumer,
                count=settings.ingestion_batch_size,
                block_ms=settings.ingestion_block_ms,
            )
            for message in messages:
                await self.process_message(message)
                if self._stop.is_set():
                    break
            if once:
                break

    async def process_message(self, message: StreamMessage) -> None:
        try:
            event = IngestionStreamEvent.model_validate_json(message.payload)
        except ValidationError:
            await self._dead_letter_raw(message, reason="invalid_event")
            return

        token = trace_id_ctx.set(str(event.trace_id))
        try:
            await self._handle(event)
        except Exception as exc:  # noqa: BLE001 - every failure must reach DLQ
            await self._handle_failure(event, exc, message.message_id)
        else:
            await ack_event(
                self._redis,
                self._settings.ingestion_stream,
                self._settings.ingestion_consumer_group,
                message.message_id,
            )
        finally:
            trace_id_ctx.reset(token)

    @asynccontextmanager
    async def _tenant_session(self, tenant_id: UUID) -> AsyncIterator[AsyncSession]:
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(
                    text("SELECT set_config('app.current_tenant_id', :tid, true)"),
                    {"tid": str(tenant_id)},
                )
                yield session

    async def _handle(self, event: IngestionStreamEvent) -> None:
        settings = self._settings
        async with self._tenant_session(event.tenant_id) as session:
            document = await get_document(
                session,
                document_id=event.document_id,
                tenant_id=event.tenant_id,
            )
            if document is None:
                raise IngestionError("document_not_found")
            if document.status == DocumentStatus.READY.value:
                logger.info(
                    "ingestion_already_ready",
                    extra={"document_id": str(event.document_id)},
                )
                return
            await set_status(
                session,
                document_id=event.document_id,
                status=DocumentStatus.PARSING,
                tenant_id=event.tenant_id,
            )

        try:
            data = await self._storage.get_object(event.s3_path)
        except StorageError as exc:
            raise IngestionError("storage_unavailable") from exc

        filename = event.s3_path.rsplit("/", 1)[-1]
        _, drafts = await parse_and_chunk(
            data,
            filename=filename,
            settings=settings,
            acl=event.acl,
        )
        if not drafts:
            raise IngestionError("document_has_no_chunks")

        async with self._tenant_session(event.tenant_id) as session:
            await set_status(
                session,
                document_id=event.document_id,
                status=DocumentStatus.EMBEDDING,
                tenant_id=event.tenant_id,
            )
            cached = await load_cached_embeddings(
                session,
                tenant_id=event.tenant_id,
                drafts=drafts,
                settings=settings,
            )

        payloads = await embed_chunks(
            tenant_id=event.tenant_id,
            document_id=event.document_id,
            version=event.version,
            drafts=drafts,
            provider=self._provider,
            settings=settings,
            cached=cached,
        )

        async with self._tenant_session(event.tenant_id) as session:
            document = await get_document(
                session,
                document_id=event.document_id,
                tenant_id=event.tenant_id,
            )
            if document is None:
                raise IngestionError("document_not_found")
            if document.status == DocumentStatus.READY.value:
                return
            await upsert_chunks_blue_green(
                session,
                document_id=event.document_id,
                tenant_id=event.tenant_id,
                new_version=event.version,
                chunks=payloads,
            )
            await set_status(
                session,
                document_id=event.document_id,
                status=DocumentStatus.READY,
                tenant_id=event.tenant_id,
            )
            await log_action(
                session,
                tenant_id=event.tenant_id,
                user_id=event.user_id,
                trace_id=event.trace_id,
                action=AuditActionType.DOCUMENT_ACTIVATED,
                details={
                    "document_id": str(event.document_id),
                    "version": event.version,
                    "chunks": len(payloads),
                },
            )

        # Strictly after COMMIT: the cache version must never move ahead of data.
        await self._bump_kb_version(event.tenant_id)

    async def _handle_failure(
        self,
        event: IngestionStreamEvent,
        exc: Exception,
        message_id: str,
    ) -> None:
        settings = self._settings
        attempt = event.attempt + 1
        reason = self._safe_error(exc)
        logger.warning(
            "ingestion_failed",
            extra={
                "document_id": str(event.document_id),
                "attempt": attempt,
                "error": reason,
            },
        )

        if attempt <= settings.ingestion_max_attempts:
            retry_event = event.model_copy(update={"attempt": attempt})
            await asyncio.sleep(min(2 ** (attempt - 1), 8))
            try:
                await publish_event(self._redis, settings.ingestion_stream, retry_event)
            except Exception as publish_exc:  # noqa: BLE001 - message stays pending
                logger.error(
                    "ingestion_retry_publish_failed",
                    extra={"error": type(publish_exc).__name__},
                )
                return
            await ack_event(
                self._redis,
                settings.ingestion_stream,
                settings.ingestion_consumer_group,
                message_id,
            )
            return

        dead_event = event.model_copy(update={"attempt": attempt})
        try:
            await publish_event(self._redis, settings.ingestion_dlq_stream, dead_event)
        except Exception as publish_exc:  # noqa: BLE001 - message stays pending
            logger.error(
                "ingestion_dlq_publish_failed",
                extra={"error": type(publish_exc).__name__},
            )
            return

        async with self._tenant_session(event.tenant_id) as session:
            await set_status(
                session,
                document_id=event.document_id,
                status=DocumentStatus.FAILED,
                error_reason=reason,
                tenant_id=event.tenant_id,
            )
            await log_action(
                session,
                tenant_id=event.tenant_id,
                user_id=event.user_id,
                trace_id=event.trace_id,
                action=AuditActionType.DOCUMENT_FAILED,
                details={
                    "document_id": str(event.document_id),
                    "version": event.version,
                    "error": reason,
                },
            )
        await ack_event(
            self._redis,
            settings.ingestion_stream,
            settings.ingestion_consumer_group,
            message_id,
        )

    async def _dead_letter_raw(self, message: StreamMessage, *, reason: str) -> None:
        logger.warning("ingestion_invalid_event", extra={"reason": reason})
        try:
            await self._redis.xadd(
                self._settings.ingestion_dlq_stream,
                {"payload": message.payload, "error": reason},
            )
        except Exception as exc:  # noqa: BLE001 - leave pending for XAUTOCLAIM
            logger.error("ingestion_dlq_publish_failed", extra={"error": type(exc).__name__})
            return
        await ack_event(
            self._redis,
            self._settings.ingestion_stream,
            self._settings.ingestion_consumer_group,
            message.message_id,
        )

    async def _bump_kb_version(self, tenant_id: UUID) -> None:
        key = f"kb_version:{tenant_id}"
        for attempt in range(1, 4):
            try:
                await self._redis.incr(key)
                return
            except Exception as exc:  # noqa: BLE001 - cache is recoverable
                logger.warning(
                    "kb_version_bump_failed",
                    extra={"attempt": attempt, "error": type(exc).__name__},
                )
                await asyncio.sleep(0.5 * attempt)
        logger.error(
            "kb_version_bump_exhausted",
            extra={"tenant_id": str(tenant_id)},
        )

    @staticmethod
    def _safe_error(exc: Exception) -> str:
        if isinstance(exc, (IngestionError, ParserError, EmbeddingError, StorageError)):
            return str(exc)[:300]
        return type(exc).__name__


def _install_stop_handlers(worker: IngestionWorker) -> None:
    """Stop gracefully on SIGINT/SIGTERM (Windows lacks add_signal_handler)."""
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            asyncio.get_running_loop().add_signal_handler(sig, worker.stop)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig, lambda *_: worker.stop())


async def _main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    redis_manager = create_redis_manager(settings)
    redis = await redis_manager.connect()
    storage = ObjectStorage(settings)
    await storage.ensure_bucket()
    worker = IngestionWorker(
        redis=redis,
        session_factory=get_session_factory(),
        storage=storage,
        provider=build_embedding_provider(settings),
        settings=settings,
    )
    _install_stop_handlers(worker)
    logger.info("ingestion_worker_started", extra={"consumer": worker.consumer_name})
    try:
        await worker.run()
    finally:
        await redis_manager.close()
        await dispose_engine()
        logger.info("ingestion_worker_stopped")


if __name__ == "__main__":
    asyncio.run(_main())
