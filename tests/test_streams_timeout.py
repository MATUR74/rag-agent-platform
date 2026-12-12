"""A blocked XREADGROUP must not kill the worker.

redis-py applies ``socket_timeout`` to blocking stream reads. When the block is
longer than the socket timeout the call raises ``TimeoutError`` even though no
entry was delivered. The worker treats that as an empty batch.
"""

from __future__ import annotations

import pytest
from app.workers.streams import read_events
from redis.exceptions import TimeoutError as RedisTimeoutError


class _TimingOutRedis:
    async def xreadgroup(self, **_: object) -> object:
        raise RedisTimeoutError("Timeout reading from 127.0.0.1:6379")


@pytest.mark.asyncio
async def test_read_events_returns_empty_batch_on_socket_timeout() -> None:
    messages = await read_events(
        _TimingOutRedis(),  # type: ignore[arg-type]
        stream="ingestion",
        group="workers",
        consumer="test",
        count=10,
        block_ms=5000,
    )
    assert messages == []
