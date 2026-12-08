"""Application factory and lifespan management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import health
from app.api.v1 import router as api_v1_router
from app.core.config import get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.core.middleware import TraceMiddleware
from app.core.redis import create_redis_manager
from app.db.session import database_ping, dispose_engine
from app.services.ingestion.storage import ObjectStorage

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)

    redis_manager = create_redis_manager(settings)
    try:
        await redis_manager.connect()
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

    app.state.settings = settings
    app.state.redis = redis_manager
    app.state.storage = storage
    yield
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
