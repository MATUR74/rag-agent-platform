"""Cross-encoder reranker with a probability threshold.

Two runtimes execute the same cross-encoder architecture:

* ``onnx`` — fastembed + onnxruntime, no torch (default for local runs);
* ``sentence_transformers`` — torch, for GPU or hosted setups.

Both backends expose raw model scores; the value returned to callers is
``sigmoid(logit)``. The honesty threshold only makes sense on that probability
scale, and it belongs to the model, not to the architecture: changing
``RERANKER_MODEL`` invalidates it until ``scripts/calibrate_reranker.py`` is
run again.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from typing import Any, Protocol

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class RerankerError(Exception):
    """The reranker model is unavailable or failed."""


class Reranker(Protocol):
    async def score(self, query: str, texts: list[str]) -> list[float]: ...


class RerankerBackend(Protocol):
    """Runtime wrapper: returns one raw model score per document."""

    def raw_scores(self, query: str, texts: list[str]) -> list[float]: ...


def sigmoid(value: float) -> float:
    """Numerically stable logistic function."""
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


class TorchBackend:
    """``sentence_transformers.CrossEncoder``: one forward pass per pair."""

    def __init__(self, model: Any) -> None:
        self._model = model

    def raw_scores(self, query: str, texts: list[str]) -> list[float]:
        raw = self._model.predict([(query, text) for text in texts])
        values: list[float] = []
        for item in raw:
            values.append(float(item.item() if hasattr(item, "item") else item))
        return values


class OnnxBackend:
    """``fastembed.TextCrossEncoder``: batched ONNX inference."""

    def __init__(self, model: Any) -> None:
        self._model = model

    def raw_scores(self, query: str, texts: list[str]) -> list[float]:
        return [float(value) for value in self._model.rerank(query, texts)]


class CrossEncoderReranker:
    """Lazy singleton around the configured cross-encoder.

    The backend is created once per process; inference runs in a worker thread
    so the event loop is never blocked.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        backend_factory: Callable[[], RerankerBackend] | None = None,
    ) -> None:
        self._settings = settings
        self._backend: RerankerBackend | None = None
        self._backend_factory = backend_factory
        self._lock = asyncio.Lock()

    @property
    def provider(self) -> str:
        return self._settings.reranker_provider

    def _load(self) -> RerankerBackend:
        if self._backend_factory is not None:
            backend = self._backend_factory()
        elif self._settings.reranker_provider == "onnx":
            backend = self._load_onnx()
        else:
            backend = self._load_torch()
        calibrated = self._settings.reranker_calibrated_model.strip()
        if calibrated and calibrated != self._settings.reranker_model:
            logger.warning(
                "reranker_threshold_calibrated_for_another_model",
                extra={
                    "calibrated_model": calibrated,
                    "active_model": self._settings.reranker_model,
                    "threshold": self._settings.reranker_threshold,
                },
            )
        return backend

    def _load_torch(self) -> RerankerBackend:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RerankerError(
                "sentence-transformers is not installed; "
                "use RERANKER_PROVIDER=onnx or install the 'ingest' extra"
            ) from exc
        logger.info(
            "reranker_loading",
            extra={"model": self._settings.reranker_model, "runtime": "torch"},
        )
        model = CrossEncoder(self._settings.reranker_model, max_length=512, device="cpu")
        return TorchBackend(model)

    def _load_onnx(self) -> RerankerBackend:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:
            raise RerankerError(
                "fastembed is not installed; install the 'local-embeddings' extra"
            ) from exc
        logger.info(
            "reranker_loading",
            extra={"model": self._settings.reranker_model, "runtime": "onnx"},
        )
        options: dict[str, Any] = {}
        cache_dir = self._settings.reranker_cache_dir.strip()
        if cache_dir:
            options["cache_dir"] = cache_dir
        model = TextCrossEncoder(model_name=self._settings.reranker_model, **options)
        return OnnxBackend(model)

    async def _ensure_backend(self) -> RerankerBackend:
        if self._backend is not None:
            return self._backend
        async with self._lock:
            if self._backend is None:
                self._backend = await asyncio.to_thread(self._load)
        return self._backend

    async def warmup(self) -> None:
        """Try to load the model once; startup must not fail without it."""
        try:
            await self._ensure_backend()
        except Exception as exc:  # noqa: BLE001 - optional heavy dependency
            logger.warning("reranker_unavailable", extra={"error": str(exc)[:200]})

    async def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        backend = await self._ensure_backend()
        try:
            raw = await asyncio.to_thread(backend.raw_scores, query, texts)
        except Exception as exc:  # noqa: BLE001 - model/runtime errors
            raise RerankerError("Reranker inference failed") from exc
        if len(raw) != len(texts):
            raise RerankerError(
                f"Reranker returned {len(raw)} scores for {len(texts)} documents"
            )
        return [sigmoid(value) for value in raw]
