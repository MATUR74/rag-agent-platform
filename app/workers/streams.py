"""Redis Streams primitives used by the ingestion worker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.schemas.contracts import IngestionStreamEvent

PAYLOAD_FIELD = "payload"


@dataclass(frozen=True)
class StreamMessage:
    """One raw stream entry; payload parsing happens in the worker."""

    message_id: str
    payload: str


async def ensure_group(redis: Redis, stream: str, group: str) -> None:
    """Create the consumer group once; safe to call on every start."""
    try:
        await redis.xgroup_create(name=stream, groupname=group, id="0", mkstream=True)
    except ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


async def publish_event(redis: Redis, stream: str, event: IngestionStreamEvent) -> str:
    """Append an event to a stream and return its message id."""
    message_id = await redis.xadd(stream, {PAYLOAD_FIELD: event.model_dump_json()})
    return str(message_id)


async def ack_event(redis: Redis, stream: str, group: str, message_id: str) -> None:
    await redis.xack(stream, group, message_id)


def _to_messages(raw: Any) -> list[StreamMessage]:
    messages: list[StreamMessage] = []
    for _stream_name, entries in raw or []:
        for message_id, fields in entries:
            payload = fields.get(PAYLOAD_FIELD)
            if payload is None:
                payload = fields.get(PAYLOAD_FIELD.encode())  # type: ignore[arg-type]
            if payload is None:
                payload = ""
            messages.append(StreamMessage(message_id=str(message_id), payload=str(payload)))
    return messages


async def read_events(
    redis: Redis,
    *,
    stream: str,
    group: str,
    consumer: str,
    count: int,
    block_ms: int,
) -> list[StreamMessage]:
    try:
        raw = await redis.xreadgroup(
            groupname=group,
            consumername=consumer,
            streams={stream: ">"},
            count=count,
            block=block_ms,
        )
    except RedisTimeoutError:
        # A blocked XREADGROUP may outlive the socket timeout. No entry was
        # delivered in that case, so an empty batch is the correct answer.
        return []
    return _to_messages(raw)


async def claim_stale(
    redis: Redis,
    *,
    stream: str,
    group: str,
    consumer: str,
    min_idle_ms: int,
    count: int,
) -> list[StreamMessage]:
    """Take over messages whose previous consumer died without XACK."""
    raw = await redis.xautoclaim(
        name=stream,
        groupname=group,
        consumername=consumer,
        min_idle_time=min_idle_ms,
        start_id="0-0",
        count=count,
    )
    # redis-py returns (cursor, messages[, deleted_ids]) as a tuple or a list.
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        messages: list[Any] = raw[1]
    else:
        messages = []
    return _to_messages([(stream, messages)])
