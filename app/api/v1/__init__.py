"""API v1 router aggregation."""

from fastapi import APIRouter

from app.api.v1 import agent, ask, auth, documents

router = APIRouter(prefix="/api/v1")
router.include_router(auth.router)
router.include_router(documents.router)
router.include_router(ask.router)
router.include_router(agent.router)
