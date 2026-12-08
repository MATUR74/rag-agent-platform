"""Evaluation aggregation and release-gate logic."""

from __future__ import annotations

import pytest
from app.services.evaluation import (
    AnswerWithContext,
    EvaluationError,
    GoldenSample,
    RagasEvaluator,
)


class FakeJudge:
    def __init__(self, value: float) -> None:
        self.value = value
        self.calls = 0

    async def score(self, **kwargs) -> dict[str, float]:
        self.calls += 1
        return {
            "faithfulness": self.value,
            "answer_relevancy": self.value,
            "context_precision": self.value,
        }


async def _answer(question: str) -> AnswerWithContext:
    return AnswerWithContext(answer="ответ", contexts=["контекст"])


def _samples(count: int) -> list[GoldenSample]:
    return [GoldenSample(question=f"q{index}", reference_answer="ref") for index in range(count)]


@pytest.mark.asyncio
async def test_metrics_are_averaged_and_gate_passes() -> None:
    judge = FakeJudge(0.95)
    evaluator = RagasEvaluator(judge, faithfulness_threshold=0.9, min_samples=2)
    report = await evaluator.evaluate(_samples(2), _answer)
    assert report.samples == 2
    assert report.faithfulness == pytest.approx(0.95)
    assert report.passed_release_gate is True
    assert judge.calls == 2


@pytest.mark.asyncio
async def test_gate_fails_on_low_faithfulness() -> None:
    evaluator = RagasEvaluator(FakeJudge(0.5), min_samples=1)
    report = await evaluator.evaluate(_samples(1), _answer)
    assert report.passed_release_gate is False


@pytest.mark.asyncio
async def test_gate_requires_min_samples() -> None:
    evaluator = RagasEvaluator(FakeJudge(0.99), min_samples=5)
    report = await evaluator.evaluate(_samples(2), _answer)
    assert report.passed_release_gate is False


@pytest.mark.asyncio
async def test_invalid_judge_score_is_rejected() -> None:
    evaluator = RagasEvaluator(FakeJudge(1.5), min_samples=1)
    with pytest.raises(EvaluationError):
        await evaluator.evaluate(_samples(1), _answer)


@pytest.mark.asyncio
async def test_empty_golden_set_is_rejected() -> None:
    evaluator = RagasEvaluator(FakeJudge(1.0))
    with pytest.raises(EvaluationError):
        await evaluator.evaluate([], _answer)
