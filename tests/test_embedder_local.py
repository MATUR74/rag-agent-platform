"""Local (ONNX) embeddings: task prefixes, dimension guard, provider selection."""

from __future__ import annotations

import pytest
from app.core.config import Settings
from app.services.ingestion.embedder import (
    EmbeddingError,
    LocalEmbeddingProvider,
    RemoteEmbeddingProvider,
    build_embedding_provider,
)


class FakeModel:
    """Stands in for fastembed's TextEmbedding: records inputs, returns vectors."""

    def __init__(self, dim: int = 768, count: int | None = None) -> None:
        self.inputs: list[str] = []
        self.dim = dim
        self.count = count

    def embed(self, texts: list[str]):  # noqa: ANN201 - mirrors the fastembed API
        self.inputs.extend(texts)
        produced = self.count if self.count is not None else len(texts)
        for index in range(produced):
            yield [0.001 * (index + 1)] * self.dim


def local_settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, embedding_provider="local", **overrides)


def make_provider(
    model: FakeModel, **overrides: object
) -> tuple[LocalEmbeddingProvider, list[int]]:
    settings = local_settings(**overrides)
    loads: list[int] = []

    def factory() -> FakeModel:
        loads.append(1)
        return model

    return LocalEmbeddingProvider(settings, model_factory=factory), loads


async def test_task_prefixes_are_applied_when_configured() -> None:
    model = FakeModel()
    provider, _ = make_provider(
        model,
        local_embedding_query_prefix="query: ",
        local_embedding_passage_prefix="passage: ",
    )

    vector = await provider.embed_query("что такое RAG")
    documents = await provider.embed_documents(["первый чанк", "второй чанк"])

    assert model.inputs == ["query: что такое RAG", "passage: первый чанк", "passage: второй чанк"]
    assert len(vector) == 768
    assert len(documents) == 2
    assert all(len(item) == 768 for item in documents)


async def test_symmetric_models_need_no_prefixes_by_default() -> None:
    model = FakeModel()
    provider, _ = make_provider(model)

    await provider.embed_query("вопрос")
    await provider.embed_documents(["чанк"])

    assert model.inputs == ["вопрос", "чанк"]


async def test_prefixes_can_be_disabled_for_other_models() -> None:
    model = FakeModel()
    provider, _ = make_provider(
        model, local_embedding_query_prefix="", local_embedding_passage_prefix=""
    )

    await provider.embed_query("вопрос")
    await provider.embed_documents(["чанк"])

    assert model.inputs == ["вопрос", "чанк"]


async def test_model_is_loaded_once_and_kept_in_memory() -> None:
    model = FakeModel()
    provider, loads = make_provider(model)

    await provider.embed_documents(["а"])
    await provider.embed_documents(["б"])

    assert len(loads) == 1
    assert model.inputs == ["а", "б"]


async def test_empty_input_does_not_load_the_model() -> None:
    model = FakeModel()
    provider, loads = make_provider(model)

    assert await provider.embed_documents([]) == []
    assert loads == []


async def test_wrong_dimension_is_rejected() -> None:
    provider, _ = make_provider(FakeModel(dim=512))
    with pytest.raises(EmbeddingError):
        await provider.embed_query("вопрос")


async def test_missing_vector_is_rejected() -> None:
    provider, _ = make_provider(FakeModel(count=1))
    with pytest.raises(EmbeddingError):
        await provider.embed_documents(["а", "б"])


def test_provider_is_selected_by_settings() -> None:
    assert isinstance(build_embedding_provider(local_settings()), LocalEmbeddingProvider)
    assert isinstance(
        build_embedding_provider(Settings(_env_file=None)), RemoteEmbeddingProvider
    )
