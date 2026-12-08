"""Model metadata invariants (catches accidental schema drift)."""

from __future__ import annotations

import pytest
from app.db import models  # noqa: F401  (registers metadata)
from app.db.base import Base
from app.db.repositories.chunk_repo import _vector_literal

EXPECTED_TABLES = {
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
}


def test_all_tables_are_registered() -> None:
    assert EXPECTED_TABLES <= set(Base.metadata.tables)


def test_documents_have_unique_version_per_group() -> None:
    constraints = Base.metadata.tables["documents"].constraints
    names = {constraint.name for constraint in constraints}
    assert "uq_documents_group_version" in names


def test_chunks_embedding_is_pinned_to_768() -> None:
    embedding = Base.metadata.tables["chunks"].c.embedding
    assert getattr(embedding.type, "dim", None) == 768


def test_money_columns_are_numeric_not_float() -> None:
    for table_name in ("payments", "refunds"):
        amount_type = Base.metadata.tables[table_name].c.amount.type
        assert amount_type.__class__.__name__ == "Numeric"
        assert amount_type.precision == 12
        assert amount_type.scale == 2


def test_idempotency_keys_are_unique() -> None:
    for table_name, constraint_name in (
        ("refunds", "uq_refunds_tenant_idempotency_key"),
        ("support_tickets", "uq_support_tickets_tenant_idempotency_key"),
    ):
        names = {constraint.name for constraint in Base.metadata.tables[table_name].constraints}
        assert constraint_name in names


def test_vector_literal_format() -> None:
    assert _vector_literal([1.0, 2.5]) == "[1.00000000,2.50000000]"


@pytest.mark.parametrize("table", ["documents", "chunks", "audit_logs"])
def test_tenant_tables_have_tenant_id(table: str) -> None:
    assert "tenant_id" in Base.metadata.tables[table].c
