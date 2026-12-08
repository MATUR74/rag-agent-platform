"""Единый контракт DTO для системы «RAG + AI-Агент v7.0».

Правила:
- Это ЕДИНСТВЕННЫЙ источник правды по типам данных.
- Ни один модуль не объявляет свои DTO — только импортирует отсюда.
- Имена полей не переименовываются.
- Все суммы денег — Decimal, не float.

Файл размещается по пути: app/schemas/contracts.py
"""

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

# ==============================================================================
# 0. ОБЩИЙ КОНТЕКСТ ЗАПРОСА И БЕЗОПАСНОСТИ
# ==============================================================================


class TenantContext(BaseModel):
    """Контекст безопасности и трассировки, собираемый из JWT и middleware.

    ВАЖНО: trace_id генерируется middleware, а tenant_id/user_id/user_roles
    берутся ТОЛЬКО из проверенного JWT. Никогда не из тела запроса.
    """

    model_config = ConfigDict(frozen=True)

    trace_id: UUID = Field(..., description="Сквозной идентификатор запроса")
    tenant_id: UUID = Field(..., description="Идентификатор компании-тенанта")
    user_id: UUID = Field(..., description="Идентификатор текущего пользователя")
    user_roles: list[str] = Field(
        default_factory=lambda: ["all"],
        description=(
            "Роли для ACL-фильтра. 'all' — зарезервированная роль, означающая "
            "'любой аутентифицированный пользователь тенанта'. Сервер обязан "
            "добавлять её к ролям из JWT."
        ),
    )

    @property
    def effective_roles(self) -> list[str]:
        """Роли с гарантированной базовой ролью 'all' (без дублей)."""
        return sorted(set(self.user_roles) | {"all"})


class DevTokenRequest(BaseModel):
    """Запрос dev-эндпоинта выдачи токена (доступен только в dev/test).

    В production эндпоинт отключён: токены выпускает внешний identity provider.
    """

    tenant_id: UUID
    user_id: UUID
    roles: list[str] = Field(
        default_factory=list,
        description="Без роли 'all' — её добавляет сервер",
    )
    expires_minutes: int | None = Field(default=None, ge=1, le=60 * 24 * 7)


class DevTokenResponse(BaseModel):
    """Ответ dev-эндпоинта выдачи токена."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(..., ge=1, description="Срок жизни в секундах")


# ==============================================================================
# 1. СТАТУСЫ И АУДИТ
# ==============================================================================


class DocumentStatus(StrEnum):
    QUEUED = "queued"
    PARSING = "parsing"
    EMBEDDING = "embedding"
    READY = "ready"
    FAILED = "failed"


class AuditActionType(StrEnum):
    DOCUMENT_UPLOAD = "document_upload"
    DOCUMENT_ACTIVATED = "document_activated"
    DOCUMENT_FAILED = "document_failed"
    ASK_QUERY = "ask_query"
    AGENT_RUN = "agent_run"
    HITL_INTERRUPT = "hitl_interrupt"
    HITL_APPROVED = "hitl_approved"
    HITL_REJECTED = "hitl_rejected"
    REFUND_CREATED = "refund_created"
    TICKET_CREATED = "ticket_created"
    QUOTA_EXCEEDED = "quota_exceeded"


class AuditLogCreate(BaseModel):
    """Контракт записи в неизменяемую таблицу audit_logs (только INSERT)."""

    tenant_id: UUID
    user_id: UUID
    trace_id: UUID
    action: AuditActionType
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Только маскированные значения и идентификаторы. Сырые PII запрещены.",
    )


# ==============================================================================
# 2. МОДУЛЬ ЗАГРУЗКИ И ИНДЕКСАЦИИ
# ==============================================================================


class DocumentUploadResponse(BaseModel):
    """Ответ эндпоинта POST /api/v1/documents."""

    document_id: UUID
    document_group_id: UUID = Field(
        ..., description="Логический документ (стабилен между версиями)"
    )
    tenant_id: UUID
    title: str
    version: int = Field(..., ge=1)
    status: DocumentStatus
    s3_path: str
    trace_id: UUID


class IngestionStreamEvent(BaseModel):
    """Событие очереди Redis Streams для фонового воркера индексации."""

    trace_id: UUID
    document_id: UUID = Field(..., description="ID конкретной версии (строки в documents)")
    document_group_id: UUID = Field(..., description="Логический документ")
    tenant_id: UUID
    user_id: UUID
    s3_path: str
    version: int = Field(..., ge=1)
    acl: list[str] = Field(..., min_length=1)
    attempt: int = Field(default=1, ge=1, description="Растёт при повторах; DLQ решается воркером")


class BlockType(StrEnum):
    """Тип извлечённого блока текста."""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"


class ParsedBlock(BaseModel):
    """Блок текста после парсинга, до нарезки на чанки."""

    text: str = Field(..., min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = None
    block_type: BlockType = BlockType.PARAGRAPH


class ChunkDraft(BaseModel):
    """Чанк до векторизации.

    Временный тип: финальный ``ChunkPayload`` собирается после того, как
    embedder добавит ``embedding`` и ``content_hash``.
    """

    content: str = Field(..., min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = None
    acl: list[str] = Field(..., min_length=1)


class ChunkPayload(BaseModel):
    """Подготовленный смысловой чанк перед записью в PostgreSQL (Blue/Green)."""

    document_id: UUID
    tenant_id: UUID
    version: int = Field(..., ge=1)
    is_active: bool = Field(default=False, description="Строго FALSE до завершения транзакции")
    content: str = Field(..., min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = None
    acl: list[str] = Field(..., min_length=1)
    embed_model: str
    embed_dim: int = Field(default=768, ge=1)
    content_hash: str = Field(..., min_length=64, max_length=64, description="SHA-256 текста чанка")
    embedding: list[float] = Field(..., min_length=1)


# ==============================================================================
# 3. МОДУЛЬ ПОИСКА И ГЕНЕРАЦИИ (/ask)
# ==============================================================================


class AskRequest(BaseModel):
    """Запрос пользователя к POST /api/v1/ask."""

    question: str = Field(..., min_length=2, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=10)
    use_cache: bool = Field(default=True)


class RetrievedChunk(BaseModel):
    """Фрагмент после гибридного поиска (RRF) и переранжирования Cross-Encoder."""

    chunk_id: UUID
    document_id: UUID
    document_group_id: UUID
    document_title: str
    content: str
    page_number: int | None = None
    section_title: str | None = None
    rrf_score: float = Field(..., ge=0.0)
    rerank_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Вероятность после sigmoid, не сырой логит",
    )


class RetrievalResult(BaseModel):
    """Результат RAGService.retrieve_and_rerank."""

    chunks: list[RetrievedChunk] = Field(default_factory=list)
    max_score: float = Field(default=0.0, ge=0.0, le=1.0)
    is_confident: bool = Field(
        ...,
        description="True, если max_score >= RERANKER_THRESHOLD (0.35)",
    )


class CitationItem(BaseModel):
    """Кликабельная сноска на источник в ответе пользователю."""

    index: int = Field(..., ge=1, description="Порядковый номер ссылки [1], [2]...")
    document_id: UUID
    document_group_id: UUID
    document_title: str
    page_number: int | None = None
    quote_snippet: str = Field(..., max_length=1000)


class AskResponse(BaseModel):
    """Финальный ответ RAG-конвейера (используется и для Semantic Cache)."""

    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    grounded: bool = Field(..., description="False, если сработала отсечка score < 0.35")
    cached: bool = Field(default=False)
    trace_id: UUID


SSEEventData = Annotated[
    str | list[CitationItem] | None,
    Field(description="str для token/error, list[CitationItem] для citations, None для done"),
]


class SSEStreamEvent(BaseModel):
    """Формат события потоковой передачи (Server-Sent Events)."""

    event: Literal["token", "citations", "error", "done"]
    data: SSEEventData


# ==============================================================================
# 4. МОДУЛЬ ОРКЕСТРАЦИИ, ИНСТРУМЕНТОВ И GUARDRAILS (/agent)
# ==============================================================================


class AgentRunRequest(BaseModel):
    """Запрос на запуск многошагового агента POST /api/v1/agent."""

    thread_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=4000)


class HITLInterruptPayload(BaseModel):
    """JSON-карточка подтверждения при вызове interrupt() в LangGraph."""

    interrupt_id: str
    thread_id: str
    action_name: Literal["initiate_refund", "create_support_ticket"]
    human_readable_summary: str = Field(..., max_length=1000)
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="Маскированные параметры операции для показа человеку",
    )
    expires_at: datetime | None = None


class AgentResumeRequest(BaseModel):
    """Запрос возобновления графа POST /api/v1/agent/resume."""

    thread_id: str = Field(..., min_length=1, max_length=128)
    decision: Literal["approve", "reject"]
    comment: str | None = Field(default=None, max_length=1000)


class AgentRunResponse(BaseModel):
    """Ответ эндпоинтов /agent и /agent/resume."""

    thread_id: str
    status: Literal[
        "completed",
        "interrupted",
        "rejected",
        "failed",
        "recursion_limit_reached",
    ]
    answer: str | None = None
    citations: list[CitationItem] = Field(default_factory=list)
    interrupt_payload: HITLInterruptPayload | None = None
    trace_id: UUID


# --- Контракты инструментов (Tools) и защиты данных ---


class RefundToolArgs(BaseModel):
    """Валидация аргументов мутирующего инструмента возврата средств."""

    payment_id: str = Field(..., min_length=1)
    amount: Decimal = Field(..., gt=0, max_digits=12, decimal_places=2)
    currency: str = Field(default="RUB", min_length=3, max_length=3)
    reason: str = Field(..., min_length=5, max_length=500)
    idempotency_key: UUID = Field(
        ...,
        description="Обязателен для защиты от повторного возврата при resume/retry",
    )


class SupportTicketToolArgs(BaseModel):
    """Валидация аргументов мутирующего инструмента создания тикета."""

    subject: str = Field(..., min_length=3, max_length=200)
    description: str = Field(..., min_length=10, max_length=4000)
    idempotency_key: UUID = Field(...)


class PIIMaskingResult(BaseModel):
    """Результат работы app/services/agent/pii_guard.py до отправки в LLM."""

    masked_text: str
    placeholders_map: dict[str, str] = Field(
        default_factory=dict,
        description="Маппинг [PHONE_1] -> оригинал. Хранить только в защищённом месте сессии.",
    )
    detected_entities_count: int = Field(default=0, ge=0)


# ==============================================================================
# 5. БИЗНЕС-СУЩНОСТИ ДЛЯ ИНСТРУМЕНТОВ АГЕНТА
# ==============================================================================


class SubscriptionInfo(BaseModel):
    """Текущая подписка пользователя (результат check_subscription)."""

    tenant_id: UUID
    user_id: UUID
    plan: str
    status: Literal["active", "past_due", "canceled", "trialing"]
    renews_at: datetime | None = None
    seats: int = Field(default=1, ge=1)


class PaymentRecord(BaseModel):
    """Одна запись истории платежей (элемент get_payment_history)."""

    payment_id: str
    tenant_id: UUID
    user_id: UUID
    amount: Decimal = Field(..., max_digits=12, decimal_places=2)
    currency: str = Field(..., min_length=3, max_length=3)
    status: Literal["succeeded", "pending", "failed", "refunded"]
    created_at: datetime


# ==============================================================================
# 6. МОДУЛЬ НАБЛЮДАЕМОСТИ И КОНТРОЛЯ КАЧЕСТВА
# ==============================================================================


class TenantTokenQuotaStatus(BaseModel):
    """Состояние суточного бюджета токенов тенанта в Redis."""

    tenant_id: UUID
    daily_limit: int = Field(..., ge=0)
    tokens_used: int = Field(..., ge=0)
    remaining_tokens: int = Field(..., ge=0)
    is_exceeded: bool


class EvaluationMetricReport(BaseModel):
    """Отчёт прогона Golden Set через RAGAS / LLM-as-a-Judge."""

    run_id: str
    faithfulness: float = Field(..., ge=0.0, le=1.0, description="Целевой порог >= 0.90")
    answer_relevancy: float = Field(..., ge=0.0, le=1.0)
    context_precision: float = Field(..., ge=0.0, le=1.0)
    samples: int = Field(..., ge=0)
    passed_release_gate: bool
