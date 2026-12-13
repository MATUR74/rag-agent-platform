"""Repository layer.

Repositories never commit: the transaction boundary belongs to the caller
(HTTP dependency or worker). Every tenant-scoped query also filters
``tenant_id`` explicitly; PostgreSQL RLS is the second lock.
"""

from app.db.repositories.audit_repo import log_action
from app.db.repositories.business_repo import (
    claim_thread,
    create_refund_idempotent,
    create_ticket_idempotent,
    get_payments,
    get_subscription,
)
from app.db.repositories.chunk_repo import (
    SearchStats,
    get_chunks_by_hashes,
    hybrid_search,
    hybrid_search_with_stats,
    upsert_chunks_blue_green,
)
from app.db.repositories.document_repo import next_version, set_status

__all__ = [
    "SearchStats",
    "claim_thread",
    "create_refund_idempotent",
    "create_ticket_idempotent",
    "get_chunks_by_hashes",
    "get_payments",
    "get_subscription",
    "hybrid_search",
    "hybrid_search_with_stats",
    "log_action",
    "next_version",
    "set_status",
    "upsert_chunks_blue_green",
]
