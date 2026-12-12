"""Reranker backends: raw logits in, probabilities out, one load per process."""

from __future__ import annotations

import asyncio
import logging

import pytest
from app.core.config import Settings
from app.services.rag.reranker import (
    CrossEncoderReranker,
    OnnxBackend,
    RerankerError,
    TorchBackend,
    sigmoid,
)


def settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


class FakeBackend:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    def raw_scores(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        return self.scores


def make_reranker(
    backend: FakeBackend, **overrides: object
) -> tuple[CrossEncoderReranker, list[int]]:
    loads: list[int] = []

    def factory() -> FakeBackend:
        loads.append(1)
        return backend

    return CrossEncoderReranker(settings(**overrides), backend_factory=factory), loads


async def test_raw_logits_are_turned_into_probabilities() -> None:
    backend = FakeBackend([0.0, 2.0, -3.0])
    reranker, _ = make_reranker(backend)

    scores = await reranker.score("вопрос", ["a", "b", "c"])

    assert scores == pytest.approx([sigmoid(0.0), sigmoid(2.0), sigmoid(-3.0)])
    assert 0.0 < scores[2] < scores[0] < scores[1] < 1.0


async def test_empty_document_list_does_not_load_the_model() -> None:
    backend = FakeBackend([])
    reranker, loads = make_reranker(backend)

    assert await reranker.score("вопрос", []) == []
    assert loads == []


async def test_backend_is_created_once_for_concurrent_calls() -> None:
    backend = FakeBackend([1.0, 1.0])
    reranker, loads = make_reranker(backend)

    await asyncio.gather(*[reranker.score("q", ["a", "b"]) for _ in range(5)])

    assert len(loads) == 1
    assert len(backend.calls) == 5


async def test_score_count_mismatch_is_an_error() -> None:
    reranker, _ = make_reranker(FakeBackend([1.0]))

    with pytest.raises(RerankerError, match="1 scores for 2 documents"):
        await reranker.score("q", ["a", "b"])


async def test_backend_failure_is_wrapped() -> None:
    class Broken:
        def raw_scores(self, query: str, texts: list[str]) -> list[float]:
            raise RuntimeError("onnx exploded")

    reranker = CrossEncoderReranker(settings(), backend_factory=lambda: Broken())

    with pytest.raises(RerankerError, match="inference failed"):
        await reranker.score("q", ["a"])


def test_onnx_is_the_default_runtime() -> None:
    assert CrossEncoderReranker(settings()).provider == "onnx"
    assert (
        CrossEncoderReranker(settings(reranker_provider="sentence_transformers")).provider
        == "sentence_transformers"
    )


def test_torch_backend_unwraps_numpy_scalars() -> None:
    class Scalar:
        def __init__(self, value: float) -> None:
            self._value = value

        def item(self) -> float:
            return self._value

    class Model:
        def __init__(self) -> None:
            self.pairs: list[tuple[str, str]] = []

        def predict(self, pairs: list[tuple[str, str]]) -> list[Scalar]:
            self.pairs = pairs
            return [Scalar(0.5), Scalar(-1.5)]

    model = Model()
    values = TorchBackend(model).raw_scores("q", ["a", "b"])

    assert values == [0.5, -1.5]
    assert model.pairs == [("q", "a"), ("q", "b")]


def test_onnx_backend_consumes_the_fastembed_generator() -> None:
    class Model:
        def rerank(self, query: str, texts: list[str]):
            assert query == "q"
            yield from (0.25, -0.75)

    assert OnnxBackend(Model()).raw_scores("q", ["a", "b"]) == [0.25, -0.75]


def test_stale_calibration_is_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reranker = CrossEncoderReranker(
        settings(reranker_calibrated_model="some/other-model"),
        backend_factory=lambda: FakeBackend([0.0]),
    )
    with caplog.at_level(logging.WARNING, logger="app.services.rag.reranker"):
        asyncio.run(reranker.score("q", ["a"]))

    assert "reranker_threshold_calibrated_for_another_model" in caplog.text
