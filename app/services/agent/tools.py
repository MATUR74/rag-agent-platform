"""Agent tools. Security context never comes from LLM arguments."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.repositories.business_repo import (
    create_refund_idempotent,
    create_ticket_idempotent,
    get_payments,
    get_subscription,
)
from app.schemas.contracts import (
    CitationItem,
    RefundToolArgs,
    SupportTicketToolArgs,
)
from app.services.agent.pii_guard import AgentPiiGuard
from app.services.rag.generator import escape_context_markers
from app.services.rag.service import RAGService


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    mutating: bool
    args_schema: type[BaseModel] | None = None


@dataclass(frozen=True)
class ToolContext:
    tenant_id: UUID
    user_id: UUID
    user_roles: list[str]
    trace_id: UUID
    thread_id: str
    session_factory: async_sessionmaker[AsyncSession]
    rag_service: RAGService
    pii: AgentPiiGuard


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="search_knowledge_base",
        description="Найти факты в корпоративной базе знаний по вопросу.",
        mutating=False,
    ),
    ToolSpec(
        name="check_subscription",
        description="Показать текущую подписку пользователя.",
        mutating=False,
    ),
    ToolSpec(
        name="get_payment_history",
        description="Показать последние платежи пользователя.",
        mutating=False,
    ),
    ToolSpec(
        name="initiate_refund",
        description="Оформить возврат средств по платежу. Требует подтверждения.",
        mutating=True,
        args_schema=RefundToolArgs,
    ),
    ToolSpec(
        name="create_support_ticket",
        description="Создать тикет в поддержку. Требует подтверждения.",
        mutating=True,
        args_schema=SupportTicketToolArgs,
    ),
)

_TOOL_BY_NAME = {spec.name: spec for spec in TOOL_SPECS}


def get_tool_spec(name: str) -> ToolSpec | None:
    """Look up a tool by name (unknown names are rejected by the graph)."""
    return _TOOL_BY_NAME.get(name)


def mutation_idempotency_key(*, thread_id: str, tool: str, args: dict[str, Any]) -> UUID:
    """Stable key for a mutation: repeated approve reuses the same row."""
    canonical = json.dumps(args, sort_keys=True, default=str, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return uuid5(NAMESPACE_URL, f"agent:{thread_id}:{tool}:{digest}")


class AgentTools:
    def __init__(self, context: ToolContext) -> None:
        self._ctx = context

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        return TOOL_SPECS

    def get(self, name: str) -> ToolSpec | None:
        return _TOOL_BY_NAME.get(name)

    @asynccontextmanager
    async def _tenant_session(self) -> AsyncIterator[AsyncSession]:
        async with self._ctx.session_factory() as session:
            async with session.begin():
                await session.execute(
                    text("SELECT set_config('app.current_tenant_id', :tid, true)"),
                    {"tid": str(self._ctx.tenant_id)},
                )
                yield session

    async def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        spec = self.get(name)
        if spec is None or spec.mutating:
            return {"status": "unknown_tool", "tool": name}
        if name == "search_knowledge_base":
            return await self._search(args)
        if name == "check_subscription":
            return await self._subscription()
        if name == "get_payment_history":
            return await self._payments(args)
        return {"status": "unknown_tool", "tool": name}

    async def _search(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        if not query:
            return {"status": "invalid_arguments", "message": "query is required"}
        result = await self._ctx.rag_service.retrieve_and_rerank(
            tenant_id=self._ctx.tenant_id,
            user_roles=self._ctx.user_roles,
            query=query,
            trace_id=self._ctx.trace_id,
        )
        if not result.is_confident or not result.chunks:
            return {
                "status": "not_found",
                "text": "В базе знаний нет информации по этому вопросу.",
                "citations": [],
                "max_score": result.max_score,
            }
        entries: list[str] = []
        citations: list[dict[str, Any]] = []
        for index, chunk in enumerate(result.chunks, start=1):
            masked = await self._ctx.pii.mask(chunk.content, thread_id=self._ctx.thread_id)
            masked_title = await self._ctx.pii.mask(
                chunk.document_title, thread_id=self._ctx.thread_id
            )
            entries.append(f"[{index}] {masked_title.masked_text}: {masked.masked_text}")
            citations.append(
                CitationItem(
                    index=index,
                    document_id=chunk.document_id,
                    document_group_id=chunk.document_group_id,
                    document_title=chunk.document_title,
                    page_number=chunk.page_number,
                    quote_snippet=chunk.content[:1000],
                ).model_dump(mode="json")
            )
        inner = escape_context_markers("\n\n".join(entries))
        return {
            "status": "ok",
            "text": f"<retrieved_context>\n{inner}\n</retrieved_context>",
            "citations": citations,
            "max_score": round(result.max_score, 4),
        }

    async def _subscription(self) -> dict[str, Any]:
        async with self._tenant_session() as session:
            info = await get_subscription(
                session,
                tenant_id=self._ctx.tenant_id,
                user_id=self._ctx.user_id,
            )
        if info is None:
            return {"status": "not_found", "subscription": None}
        return {"status": "ok", "subscription": info.model_dump(mode="json")}

    async def _payments(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            limit = int(args.get("limit", 20))
        except (TypeError, ValueError):
            limit = 20
        limit = max(1, min(limit, 50))
        async with self._tenant_session() as session:
            payments = await get_payments(
                session,
                tenant_id=self._ctx.tenant_id,
                user_id=self._ctx.user_id,
                limit=limit,
            )
        return {
            "status": "ok",
            "payments": [payment.model_dump(mode="json") for payment in payments],
        }

    async def describe_mutation(
        self, name: str, args: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """Return a human summary and masked parameters for the HITL card."""
        masked: dict[str, Any] = {}
        for key, value in args.items():
            if key == "idempotency_key":
                continue
            if isinstance(value, str):
                result = await self._ctx.pii.mask(value, thread_id=self._ctx.thread_id)
                masked[key] = result.masked_text
            else:
                masked[key] = str(value) if not isinstance(value, (int, float)) else value
        if name == "initiate_refund":
            summary = (
                f"Возврат {masked.get('amount')} {masked.get('currency', 'RUB')} "
                f"по платежу {masked.get('payment_id')}. "
                f"Причина: {masked.get('reason')}"
            )
        elif name == "create_support_ticket":
            summary = f"Создать тикет «{masked.get('subject')}» в поддержку."
        else:
            summary = f"Выполнить {name} с параметрами {masked}"
        return summary[:1000], masked

    async def execute_mutation(
        self, name: str, args: dict[str, Any], *, idempotency_key: UUID
    ) -> dict[str, Any]:
        spec = self.get(name)
        if spec is None or not spec.mutating or spec.args_schema is None:
            return {"status": "unknown_tool", "tool": name}
        payload = {key: value for key, value in args.items() if key != "idempotency_key"}
        try:
            validated = spec.args_schema(idempotency_key=idempotency_key, **payload)
        except ValidationError:
            return {
                "status": "invalid_arguments",
                "message": "Аргументы операции не прошли валидацию.",
            }
        async with self._tenant_session() as session:
            if name == "initiate_refund":
                assert isinstance(validated, RefundToolArgs)
                return await create_refund_idempotent(
                    session,
                    args=validated,
                    tenant_id=self._ctx.tenant_id,
                    user_id=self._ctx.user_id,
                )
            assert isinstance(validated, SupportTicketToolArgs)
            return await create_ticket_idempotent(
                session,
                args=validated,
                tenant_id=self._ctx.tenant_id,
                user_id=self._ctx.user_id,
            )
