"""Partition chunks by tenant so HNSW never searches other tenants' rows.

Revision ID: 0002_partition_chunks
Revises: 0001_initial
Create Date: 2026-12-13

Why
---
``docs/reports/07-cost-and-scale.md`` measured the vector branch at 100 000
chunks and 20 tenants: the shared HNSW graph held every tenant, the tenant/ACL
filter rejected 96% of the visited nodes, and ``LIMIT 20`` returned zero rows.
Partitioning by ``tenant_id`` puts each tenant's rows into one physical table
with its own graph, so the graph no longer walks over foreign tenants.

Why hash and not list
---------------------
A LIST partition per tenant would isolate tenants exactly, but every new tenant
would need DDL, and the application role is not the table owner. Hash buckets
need no DDL at signup. The cost is collisions: two tenants in one bucket share
a graph, and the benefit shrinks as tenants per bucket grows. ``PARTITIONS``
below is sized for the current scale; see the report for the measured value and
the sizing rule.

Constraints on a partitioned table must include the partition key, hence the
composite primary key and the widened uniqueness index. ``id`` stays globally
unique by construction; the database enforces uniqueness within a tenant.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_partition_chunks"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

APP_ROLE = "rag_app"
# 256 buckets: every bucket stays under ~100k active chunks at a planned 20M
# corpus, and up to ~256 tenants get an exclusive bucket. Hash collisions are
# probabilistic, not impossible; the sizing rule is in ADR-0016.
PARTITIONS = 256

COLUMNS = (
    "id, document_id, tenant_id, version, is_active, content, page_number, "
    "section_title, acl, embed_model, embed_dim, content_hash, embedding, created_at"
)


def _create_table(name: str, *, partitioned: bool) -> None:
    # The primary key name is temporary: its backing index would collide with
    # the one the live table still owns until the swap.
    op.execute(
        f"""
        CREATE TABLE {name} (
            id uuid NOT NULL DEFAULT gen_random_uuid(),
            document_id uuid NOT NULL,
            tenant_id uuid NOT NULL,
            version integer NOT NULL,
            is_active boolean NOT NULL DEFAULT FALSE,
            content text NOT NULL,
            page_number integer,
            section_title text,
            acl text[] NOT NULL,
            embed_model text NOT NULL,
            embed_dim integer NOT NULL DEFAULT 768,
            content_hash text NOT NULL,
            embedding vector(768) NOT NULL,
            tsv tsvector GENERATED ALWAYS AS (to_tsvector('russian', content)) STORED,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT ck_chunks_acl_not_empty CHECK (cardinality(acl) > 0),
            CONSTRAINT fk_chunks_document_id_documents FOREIGN KEY (document_id)
                REFERENCES documents(id) ON DELETE CASCADE,
            CONSTRAINT fk_chunks_tenant_id_tenants FOREIGN KEY (tenant_id)
                REFERENCES tenants(id) ON DELETE CASCADE,
            CONSTRAINT pk_chunks_swap PRIMARY KEY (tenant_id, id)
        ){' PARTITION BY HASH (tenant_id)' if partitioned else ''}
        """
    )


def _create_partitions(table: str, partitions: int) -> None:
    for index in range(partitions):
        op.execute(
            f"CREATE TABLE {table}_p{index:02d} PARTITION OF {table} "
            f"FOR VALUES WITH (MODULUS {partitions}, REMAINDER {index})"
        )


def _create_indexes(*, partitioned: bool) -> None:
    op.create_index("ix_chunks_tenant_id", "chunks", ["tenant_id"])
    op.create_index(
        "idx_chunks_emb",
        "chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_where=sa.text("is_active = TRUE"),
    )
    op.create_index(
        "idx_chunks_tsv",
        "chunks",
        ["tsv"],
        postgresql_using="gin",
        postgresql_where=sa.text("is_active = TRUE"),
    )
    op.create_index(
        "idx_chunks_acl",
        "chunks",
        ["tenant_id"],
        postgresql_include=["acl"],
        postgresql_where=sa.text("is_active = TRUE"),
    )
    # A unique index on a partitioned table must contain the partition key.
    # Within one tenant ``tenant_id`` is constant, so the constraint is as
    # strict as the original ``(document_id, content_hash)``.
    key = ["tenant_id", "document_id", "content_hash"] if partitioned else [
        "document_id",
        "content_hash",
    ]
    op.create_index("uq_chunks_document_content_hash", "chunks", key, unique=True)
    op.create_index("idx_chunks_doc_active", "chunks", ["document_id", "is_active"])


def _policy(table: str) -> None:
    op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
    op.execute(f"DROP POLICY IF EXISTS tenant_isolation_chunks ON {table}")
    op.execute(
        f"""
        CREATE POLICY tenant_isolation_chunks ON {table}
        USING (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
        WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true)::uuid)
        """
    )


def _protect_partitions(partitions: int) -> None:
    # Policies are per relation: a query through the parent is covered by the
    # parent policy, but a direct ``SELECT ... FROM chunks_p03`` is not.
    for index in range(partitions):
        op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON chunks_p{index:02d} TO {APP_ROLE}")
        _policy(f"chunks_p{index:02d}")


def upgrade() -> None:
    # Created under a temporary name because the canonical index names still
    # belong to the old table. No indexes yet: building them once after the
    # copy is cheaper than maintaining them through the insert.
    _create_table("chunks_partitioned", partitioned=True)
    _create_partitions("chunks_partitioned", PARTITIONS)
    op.execute(f"INSERT INTO chunks_partitioned ({COLUMNS}) SELECT {COLUMNS} FROM chunks")
    op.execute("DROP TABLE chunks")
    op.execute("ALTER TABLE chunks_partitioned RENAME TO chunks")
    op.execute("ALTER TABLE chunks RENAME CONSTRAINT pk_chunks_swap TO pk_chunks")
    for index in range(PARTITIONS):
        # Renaming the parent does not rename its children.
        op.execute(
            f"ALTER TABLE chunks_partitioned_p{index:02d} RENAME TO chunks_p{index:02d}"
        )

    _create_indexes(partitioned=True)
    _policy("chunks")
    op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON chunks TO {APP_ROLE}")
    _protect_partitions(PARTITIONS)


def downgrade() -> None:
    # Reverse: a plain table again, with the original key and indexes.
    _create_table("chunks_unpartitioned", partitioned=False)
    op.execute(f"INSERT INTO chunks_unpartitioned ({COLUMNS}) SELECT {COLUMNS} FROM chunks")
    op.execute("DROP TABLE chunks")
    op.execute("ALTER TABLE chunks_unpartitioned RENAME TO chunks")
    op.execute("ALTER TABLE chunks RENAME CONSTRAINT pk_chunks_swap TO pk_chunks")

    _create_indexes(partitioned=False)
    _policy("chunks")
    op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON chunks TO {APP_ROLE}")
