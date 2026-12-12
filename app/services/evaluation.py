"""RAG evaluation: Golden Set, metric aggregation and a Gemini judge.

The report is a dashboard first: ``passed_release_gate`` exists, but CI should
only start blocking releases after the metric baseline is stable.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol
from uuid import uuid4

from app.core.config import Settings
from app.core.llm import ResilientLLM, build_default_llm, strip_json_fence
from app.schemas.contracts import EvaluationMetricReport

METRIC_KEYS = ("faithfulness", "answer_relevancy", "context_precision")


class EvaluationError(Exception):
    """The judge returned invalid scores."""


@dataclass(frozen=True)
class GoldenSample:
    question: str
    reference_answer: str
    expected_sources: list[str] = field(default_factory=list)
    id: str = ""
    role: str = "support"
    kind: str = "fact"
    answerable: bool = True
    forbidden_sources: list[str] = field(default_factory=list)
    must_any: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AnswerWithContext:
    answer: str
    contexts: list[str]


class Judge(Protocol):
    async def score(
        self,
        *,
        question: str,
        answer: str,
        contexts: list[str],
        reference_answer: str,
    ) -> dict[str, float]:
        raise RuntimeError("Judge is a protocol")


class RagasEvaluator:
    def __init__(
        self,
        judge: Judge,
        *,
        faithfulness_threshold: float = 0.9,
        min_samples: int = 5,
    ) -> None:
        self._judge = judge
        self._threshold = faithfulness_threshold
        self._min_samples = min_samples

    async def evaluate(
        self,
        samples: list[GoldenSample],
        answer_fn: Callable[[str], Awaitable[AnswerWithContext]],
        *,
        run_id: str | None = None,
    ) -> EvaluationMetricReport:
        if not samples:
            raise EvaluationError("Golden set is empty")
        totals = dict.fromkeys(METRIC_KEYS, 0.0)
        for sample in samples:
            result = await answer_fn(sample.question)
            scores = await self._judge.score(
                question=sample.question,
                answer=result.answer,
                contexts=result.contexts,
                reference_answer=sample.reference_answer,
            )
            for key in METRIC_KEYS:
                value = float(scores.get(key, -1.0))
                if not 0.0 <= value <= 1.0:
                    raise EvaluationError(f"Judge returned invalid {key}")
                totals[key] += value
        count = len(samples)
        averaged = {key: round(value / count, 4) for key, value in totals.items()}
        passed = averaged["faithfulness"] >= self._threshold and count >= self._min_samples
        return EvaluationMetricReport(
            run_id=run_id or uuid4().hex,
            faithfulness=averaged["faithfulness"],
            answer_relevancy=averaged["answer_relevancy"],
            context_precision=averaged["context_precision"],
            samples=count,
            passed_release_gate=passed,
        )


class GeminiRagasJudge:
    """LLM-as-a-Judge returning the three RAGAS-style metrics as JSON."""

    def __init__(self, settings: Settings, llm: ResilientLLM | None = None) -> None:
        self._llm = llm or build_default_llm(settings)

    async def score(
        self,
        *,
        question: str,
        answer: str,
        contexts: list[str],
        reference_answer: str,
    ) -> dict[str, float]:
        context_text = "\n\n".join(contexts)[:6000]
        prompt = (
            f"Вопрос: {question}\n"
            f"Ответ: {answer}\n"
            f"Эталон: {reference_answer}\n"
            f"Контекст:\n{context_text}\n\n"
            "Оцени три метрики от 0 до 1 и верни строго JSON: "
            '{"faithfulness": 0.0, "answer_relevancy": 0.0, "context_precision": 0.0}. '
            "faithfulness — доля утверждений ответа, подтверждённых контекстом; "
            "answer_relevancy — насколько ответ отвечает на вопрос; "
            "context_precision — доля релевантных фрагментов контекста."
        )
        raw = await self._llm.complete_json(
            prompt=prompt,
            system="Ты — строгий оценщик RAG-систем. Отвечай только JSON.",
            temperature=0.0,
        )
        try:
            data = json.loads(strip_json_fence(raw))
        except json.JSONDecodeError as exc:
            raise EvaluationError("Judge returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise EvaluationError("Judge returned a non-object")
        return {key: float(data.get(key, 0.0)) for key in METRIC_KEYS}
