"""Cross-encoder reranker with a probability threshold.

The score returned to callers is ``sigmoid(logit)``, never a raw logit: the
0.35 honesty threshold only makes sense on a probability scale.
"""

from __future__ import annotations

import asyncio
import math
from typing import Any, Protocol

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class RerankerError(Exception):
    """The reranker model is unavailable or failed."""


class Reranker(Protocol):
    async def score(self, query: str, texts: list[str]) -> list[float]: ...


def sigmoid(value: float) -> float:
    """Numerically stable logistic function."""
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


class CrossEncoderReranker:
    """Lazy singleton around ``BAAI/bge-reranker-v2-m3``.

    The model is created once per process; inference runs in a worker thread so
    the event loop is never blocked.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model: Any | None = None
        self._lock = asyncio.Lock()

    def _load(self) -> Any:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RerankerError(
                "sentence-transformers is not installed; install the 'ingest' extra"
            ) from exc
        logger.info(
            "reranker_loading",
            extra={"model": self._settings.reranker_model},
        )
        return CrossEncoder(
            self._settings.reranker_model,
            max_length=512,
            device="cpu",
        )

    async def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._lock:
            if self._model is None:
                self._model = await asyncio.to_thread(self._load)
        return self._model

    async def warmup(self) -> None:
        """Try to load the model once; startup must not fail without it."""
        try:
            await self._ensure_model()
        except Exception as exc:  # noqa: BLE001 - optional heavy dependency
            logger.warning("reranker_unavailable", extra={"error": str(exc)[:200]})

    async def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        model = await self._ensure_model()
        pairs = [(query, text) for text in texts]
        try:
            raw = await asyncio.to_thread(model.predict, pairs)
        except Exception as exc:  # noqa: BLE001 - model/runtime errors
            raise RerankerError("Reranker inference failed") from exc
        values: list[float] = []
        for item in raw:
            value = item.item() if hasattr(item, "item") else item
            values.append(sigmoid(float(value)))
        return values
