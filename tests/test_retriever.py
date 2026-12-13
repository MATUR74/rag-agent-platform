"""Retriever: HNSW settings come from ``Settings``, a short vector branch is an event."""

from __future__ import annotations

import logging
from typing import Any, cast
from uuid import UUID, uuid4

import pytest
from app.core.config import Settings
from app.services.rag.retriever import RAGRetriever
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

TENANT_ID = UUID("11111111-1111-1111-1111-111111111111")


class _Result:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def mappings(self) -> _Result:
        return self

    def all(self) -> list[dict[str, Any]]:
        return self._rows


class _Transaction:
    async def __aenter__(self) -> _Transaction:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False


class _SessionContext:
    def __init__(self, session: FakeSession) -> None:
        self._session = session

    async def __aenter__(self) -> FakeSession:
        return self._session

    async def __aexit__(self, *exc: object) -> bool:
        return False


class FakeSession:
    """Only the two calls the retriever makes: ``execute`` and ``begin``."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: object, params: dict[str, Any] | None = None) -> _Result:
        self.calls.append((str(statement), params or {}))
        return _Result(self._rows)

    def begin(self) -> _Transaction:
        return _Transaction()

    def settings(self, name: str) -> list[dict[str, Any]]:
        return [params for sql, params in self.calls if name in sql]


def _row(*, vector_hits: int, fts_hits: int) -> dict[str, Any]:
    return {
        "id": uuid4(),
        "document_id": uuid4(),
        "document_group_id": uuid4(),
        "title": "Политика возврата",
        "content": "Деньги возвращаются за 14 дней.",
        "page_number": None,
        "section_title": None,
        "rrf_score": 0.5,
        "vector_hits": vector_hits,
        "fts_hits": fts_hits,
    }


def _retriever(session: FakeSession, **overrides: object) -> RAGRetriever:
    settings = Settings(_env_file=None, **overrides)
    factory = cast("async_sessionmaker[AsyncSession]", lambda: _SessionContext(session))
    return RAGRetriever(factory, settings)


async def _search(retriever: RAGRetriever) -> None:
    await retriever.search(
        tenant_id=TENANT_ID,
        user_roles=["support"],
        query_text="возврат",
        query_embedding=[0.0] * 8,
    )


async def test_hnsw_settings_are_read_from_config() -> None:
    session = FakeSession([_row(vector_hits=30, fts_hits=0)])
    retriever = _retriever(
        session,
        hnsw_ef_search=200,
        hnsw_iterative_scan=True,
        hnsw_max_scan_tuples=5_000,
    )

    await _search(retriever)

    assert session.settings("hnsw.ef_search") == [{"ef": "200"}]
    assert session.settings("hnsw.iterative_scan") == [{}]
    assert session.settings("hnsw.max_scan_tuples") == [{"tuples": "5000"}]


async def test_iterative_scan_is_off_by_default() -> None:
    session = FakeSession([_row(vector_hits=30, fts_hits=0)])
    retriever = _retriever(session)

    await _search(retriever)

    assert session.settings("hnsw.ef_search") == [{"ef": "40"}]
    assert session.settings("hnsw.iterative_scan") == []
    assert session.settings("hnsw.max_scan_tuples") == []


async def test_short_vector_branch_is_logged_as_an_event(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = FakeSession([_row(vector_hits=3, fts_hits=20)])
    retriever = _retriever(session)

    with caplog.at_level(logging.WARNING):
        await _search(retriever)

    records = [
        record for record in caplog.records if record.message == "retrieval_vector_branch_short"
    ]
    assert records, "the short vector branch must not pass silently"
    assert records[0].vector_hits == 3
    assert records[0].vector_top_k == 30
    assert records[0].returned == 1


async def test_full_vector_branch_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    session = FakeSession([_row(vector_hits=30, fts_hits=0)])
    retriever = _retriever(session)

    with caplog.at_level(logging.WARNING):
        await _search(retriever)

    assert not [
        record for record in caplog.records if record.message == "retrieval_vector_branch_short"
    ]


@pytest.mark.parametrize(("vector_hits", "expected"), [(20, False), (19, True)])
async def test_short_threshold_is_a_full_fused_page(
    vector_hits: int, expected: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """A corpus smaller than ``vector_top_k`` is not an incident by itself."""
    session = FakeSession([_row(vector_hits=vector_hits, fts_hits=20)])
    retriever = _retriever(session)

    with caplog.at_level(logging.WARNING):
        await _search(retriever)

    logged = bool(
        [record for record in caplog.records if record.message == "retrieval_vector_branch_short"]
    )
    assert logged is expected
