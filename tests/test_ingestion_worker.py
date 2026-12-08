"""Worker: CPU-bound parsing and chunking must not run on the event loop."""

from __future__ import annotations

import threading

import pytest
from app.core.config import Settings
from app.schemas.contracts import BlockType, ParsedBlock
from app.workers import ingestion_worker


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        gemini_api_key="test",
        chunk_target_tokens=200,
        chunk_overlap_tokens=20,
    )


@pytest.mark.asyncio
async def test_parsing_does_not_block_the_event_loop(monkeypatch) -> None:
    caller_thread = threading.get_ident()
    parse_threads: list[int] = []

    def fake_parse(data, *, filename, settings):
        parse_threads.append(threading.get_ident())
        return [
            ParsedBlock(
                text="Возврат денег приходит за 14 дней.",
                block_type=BlockType.PARAGRAPH,
            )
        ]

    monkeypatch.setattr(ingestion_worker, "parse_document", fake_parse)

    blocks, drafts = await ingestion_worker.parse_and_chunk(
        b"raw bytes",
        filename="policy.txt",
        settings=_settings(),
        acl=["all"],
    )

    assert len(blocks) == 1
    assert drafts, "chunking must still produce a chunk"
    assert parse_threads, "parse_document must be called"
    assert parse_threads[0] != caller_thread, "parsing must run in a worker thread"
