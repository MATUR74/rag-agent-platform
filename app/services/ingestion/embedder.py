"""Embedding pipeline: SHA-256, deduplication and batched provider calls.

Deduplication is ACL-independent: a vector depends only on the text and the
model, so a chunk already embedded in any document of the tenant can be reused.

Two providers implement :class:`EmbeddingProvider`: a remote API one and a
local ONNX one. The choice is configuration (``EMBEDDING_PROVIDER``), so the
same pipeline runs with or without an external key.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from typing import Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.logging import get_logger
from app.db.repositories.chunk_repo import get_chunks_by_hashes
from app.schemas.contracts import ChunkDraft, ChunkPayload

logger = get_logger(__name__)


class EmbeddingError(Exception):
    """The embedding provider failed or returned an invalid vector."""


class EmbeddingProvider(Protocol):
    """Anything that can turn texts into document/query embeddings."""

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


def content_hash(text: str) -> str:
    """Stable SHA-256 of the chunk text (hex, 64 chars)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_hashes(drafts: list[ChunkDraft]) -> list[str]:
    return [content_hash(draft.content) for draft in drafts]


class RemoteEmbeddingProvider:
    """Remote embeddings API with bounded retries on rate limits and 5xx."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: object | None = None

    def _ensure_client(self) -> object:
        if self._client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise EmbeddingError("google-genai is not installed") from exc
            self._client = genai.Client(api_key=self._settings.gemini_api_key)
        return self._client

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if isinstance(status, int) and (status == 429 or status >= 500):
            return True
        text = str(exc).lower()
        return any(
            marker in text
            for marker in ("429", "500", "502", "503", "504", "rate", "unavailable", "timeout")
        )

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._embed([text], task_type="RETRIEVAL_QUERY")
        return vectors[0]

    async def _embed(self, texts: list[str], *, task_type: str) -> list[list[float]]:
        if not texts:
            return []
        from google.genai import types

        client = self._ensure_client()
        retries = self._settings.embedding_max_retries
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                response = await client.aio.models.embed_content(  # type: ignore[attr-defined]
                    model=self._settings.embedding_model,
                    contents=list(texts),
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self._settings.embedding_dim,
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - provider errors vary
                last_error = exc
                if attempt >= retries or not self._is_retryable(exc):
                    raise EmbeddingError("Embedding request failed") from exc
                await asyncio.sleep(min(2**attempt, 8))
                continue

            raw = getattr(response, "embeddings", None) or []
            vectors = [list(item.values) for item in raw]
            if len(vectors) != len(texts):
                raise EmbeddingError("Embedding provider returned a different number of vectors")
            for vector in vectors:
                if len(vector) != self._settings.embedding_dim:
                    raise EmbeddingError("Embedding dimension does not match EMBEDDING_DIM")
            return vectors
        raise EmbeddingError("Embedding request failed") from last_error


ModelFactory = Callable[[], object]


class LocalEmbeddingProvider:
    """Local ONNX embeddings: no API key, no torch, works fully offline.

    The model is loaded on first use (a few hundred milliseconds) and then kept
    in memory. Encoding runs in a worker thread so the event loop is not
    blocked while a batch of chunks is embedded.
    """

    def __init__(self, settings: Settings, model_factory: ModelFactory | None = None) -> None:
        self._settings = settings
        self._model_factory = model_factory
        self._model: object | None = None
        self._load_lock = asyncio.Lock()

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, prefix=self._settings.local_embedding_passage_prefix)

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._embed([text], prefix=self._settings.local_embedding_query_prefix)
        return vectors[0]

    async def _embed(self, texts: list[str], *, prefix: str) -> list[list[float]]:
        if not texts:
            return []
        model = await self._ensure_model()
        prepared = [f"{prefix}{text}" if prefix else text for text in texts]
        vectors = await asyncio.to_thread(self._encode, model, prepared)
        if len(vectors) != len(texts):
            raise EmbeddingError("Local embedding model returned a different number of vectors")
        dim = self._settings.embedding_dim
        for vector in vectors:
            if len(vector) != dim:
                raise EmbeddingError("Embedding dimension does not match EMBEDDING_DIM")
        return vectors

    async def _ensure_model(self) -> object:
        if self._model is not None:
            return self._model
        async with self._load_lock:
            if self._model is None:
                if self._model_factory is not None:
                    self._model = self._model_factory()
                else:
                    self._model = await asyncio.to_thread(self._load_model)
        return self._model

    def _load_model(self) -> object:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise EmbeddingError(
                "fastembed is not installed; install the 'local-embeddings' extra"
            ) from exc
        cache_dir = self._settings.local_embedding_cache_dir or None
        try:
            return TextEmbedding(
                model_name=self._settings.local_embedding_model,
                cache_dir=cache_dir,
            )
        except Exception as exc:  # noqa: BLE001 - onnxruntime errors vary
            raise EmbeddingError("Local embedding model failed to load") from exc

    @staticmethod
    def _encode(model: object, texts: list[str]) -> list[list[float]]:
        encode = getattr(model, "embed", None)
        if encode is None:
            raise EmbeddingError("Local embedding model has no embed() method")
        return [[float(value) for value in vector] for vector in encode(texts)]


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Return the provider selected by ``EMBEDDING_PROVIDER``."""
    if settings.embedding_provider == "local":
        return LocalEmbeddingProvider(settings)
    return RemoteEmbeddingProvider(settings)


async def load_cached_embeddings(
    session: AsyncSession,
    *,
    tenant_id: UUID,
    drafts: list[ChunkDraft],
    settings: Settings,
) -> dict[str, list[float]]:
    """Read reusable vectors for the drafts (only complete 768-dim vectors)."""
    if not drafts:
        return {}
    dim = settings.embedding_dim
    raw = await get_chunks_by_hashes(
        session,
        tenant_id=tenant_id,
        hashes=list(dict.fromkeys(content_hashes(drafts))),
        embed_model=settings.embedding_model,
    )
    return {digest: vector for digest, vector in raw.items() if len(vector) == dim}


async def embed_chunks(
    *,
    tenant_id: UUID,
    document_id: UUID,
    version: int,
    drafts: list[ChunkDraft],
    provider: EmbeddingProvider,
    settings: Settings,
    cached: dict[str, list[float]] | None = None,
) -> list[ChunkPayload]:
    """Embed only the chunks whose text is not already in the tenant."""
    if not drafts:
        return []
    dim = settings.embedding_dim
    hashes = content_hashes(drafts)
    cached = cached or {}

    unique_texts: dict[str, str] = {}
    for draft, digest in zip(drafts, hashes, strict=True):
        unique_texts.setdefault(digest, draft.content)

    missing = [(digest, text) for digest, text in unique_texts.items() if digest not in cached]

    fresh: dict[str, list[float]] = {}
    batch_size = settings.embedding_batch_size
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        vectors = await provider.embed_documents([text for _, text in batch])
        if len(vectors) != len(batch):
            raise EmbeddingError("Embedding provider returned an unexpected batch size")
        for (digest, _), vector in zip(batch, vectors, strict=True):
            if len(vector) != dim:
                raise EmbeddingError("Embedding dimension does not match EMBEDDING_DIM")
            fresh[digest] = vector
        logger.info(
            "embeddings_created",
            extra={"count": len(batch), "reused": len(cached)},
        )

    payloads: list[ChunkPayload] = []
    for draft, digest in zip(drafts, hashes, strict=True):
        resolved = cached.get(digest) or fresh.get(digest)
        if resolved is None:
            raise EmbeddingError("Embedding was not produced for a chunk")
        payloads.append(
            ChunkPayload(
                document_id=document_id,
                tenant_id=tenant_id,
                version=version,
                is_active=False,
                content=draft.content,
                page_number=draft.page_number,
                section_title=draft.section_title,
                acl=draft.acl,
                embed_model=settings.embedding_model,
                embed_dim=dim,
                content_hash=digest,
                embedding=resolved,
            )
        )
    return payloads
