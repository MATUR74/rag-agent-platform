"""Application factory and lifespan management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.memory import MemorySaver

from app.api.v1 import health
from app.api.v1 import router as api_v1_router
from app.core.config import get_settings
from app.core.errors import register_exception_handlers
from app.core.llm import close_shared_http_client
from app.core.logging import configure_logging, get_logger
from app.core.middleware import TraceMiddleware
from app.core.rate_limiter import DailyQuota, RateLimiter
from app.core.redis import create_redis_manager
from app.core.telemetry import Telemetry
from app.db.session import database_ping, dispose_engine, get_session_factory
from app.services.agent.checkpointer import open_checkpointer
from app.services.agent.graph import (
    AgentRuntime,
    PromptAgentBrain,
    build_agent_graph,
)
from app.services.agent.pii_guard import AgentPiiGuard
from app.services.ingestion.embedder import build_embedding_provider
from app.services.ingestion.storage import ObjectStorage
from app.services.pii_guard import PiiMasker
from app.services.rag.cache import SemanticCache
from app.services.rag.generator import StreamingAnswerGenerator
from app.services.rag.reranker import CrossEncoderReranker
from app.services.rag.retriever import RAGRetriever
from app.services.rag.service import RAGService

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    telemetry = Telemetry(settings)

    redis_manager = create_redis_manager(settings)
    redis_client = None
    try:
        redis_client = await redis_manager.connect()
        logger.info("redis_connected")
    except Exception as exc:  # noqa: BLE001 - app must start for /healthz
        logger.warning("redis_unavailable", extra={"error": str(exc)})

    if not await database_ping():
        logger.warning("database_unavailable_at_startup")

    storage = ObjectStorage(settings)
    try:
        await storage.ensure_bucket()
        logger.info("s3_bucket_ready", extra={"bucket": settings.s3_bucket})
    except Exception as exc:  # noqa: BLE001 - app must start for /healthz
        logger.warning("s3_unavailable", extra={"error": str(exc)})

    session_factory = get_session_factory()
    cache = SemanticCache(redis_client, ttl_seconds=settings.cache_ttl_seconds)
    rag_service = RAGService(
        retriever=RAGRetriever(session_factory, settings),
        reranker=CrossEncoderReranker(settings),
        generator=StreamingAnswerGenerator(settings),
        cache=cache,
        embedder=build_embedding_provider(settings),
        masker=PiiMasker(redis_client, secret=settings.jwt_secret),
        settings=settings,
        session_factory=session_factory,
        telemetry=telemetry,
    )

    exit_stack = AsyncExitStack()
    try:
        checkpointer = await exit_stack.enter_async_context(open_checkpointer(settings))
        logger.info("checkpointer_ready")
    except Exception as exc:  # noqa: BLE001 - app must start for /healthz
        logger.warning("checkpointer_unavailable", extra={"error": str(exc)[:200]})
        checkpointer = MemorySaver()

    agent_pii = AgentPiiGuard(redis_client, secret=settings.jwt_secret)
    agent_graph = build_agent_graph(
        brain=PromptAgentBrain(settings),
        session_factory=session_factory,
        rag_service=rag_service,
        pii=agent_pii,
        checkpointer=checkpointer,
    )
    agent_runtime = AgentRuntime(
        graph=agent_graph, settings=settings, pii=agent_pii, telemetry=telemetry
    )

    app.state.settings = settings
    app.state.telemetry = telemetry
    app.state.redis = redis_manager
    app.state.storage = storage
    app.state.rag_service = rag_service
    app.state.agent_runtime = agent_runtime
    app.state.quota = (
        DailyQuota(redis_client, daily_limit=settings.daily_token_limit)
        if redis_client is not None
        else None
    )
    app.state.rate_limiter = (
        RateLimiter(
            redis_client,
            capacity=settings.rate_limit_capacity,
            refill_per_second=settings.rate_limit_refill_per_second,
        )
        if redis_client is not None
        else None
    )
    yield
    await exit_stack.aclose()
    await close_shared_http_client()
    telemetry.shutdown()
    await redis_manager.close()
    await dispose_engine()
    logger.info("shutdown_complete")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="RAG + AI-Agent Platform",
        version="7.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(TraceMiddleware)

    if settings.app_env == "dev":
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )

    register_exception_handlers(app)
    # Probes live at the root (Kubernetes/Docker conventions).
    app.include_router(health.router)
    app.include_router(api_v1_router)
    return app


app = create_app()
