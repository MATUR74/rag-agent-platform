"""Measure the honesty threshold for the configured reranker.

The threshold is a property of the model, not a constant of the architecture:
a quantised model, a different checkpoint or another language of the knowledge
base moves the whole score distribution. This script answers two questions:

* where is the cut-off that refuses unanswerable questions;
* how many answerable questions that cut-off throws away.

The dataset is JSONL, one object per line:

    {"query": "...", "positive": "...", "negatives": ["...", "..."]}
    {"query": "...", "unanswerable": true}

Every query is scored against a small retrieval-like pool (the positive plus
distractors, or random passages for unanswerable queries). The decision is made
by the highest score, exactly as ``RAGService.retrieve_and_rerank`` does.

    python scripts/calibrate_reranker.py
    python scripts/calibrate_reranker.py --dataset data/calibration/other.jsonl --json out.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import Settings, get_settings  # noqa: E402
from app.services.rag.reranker import CrossEncoderReranker, RerankerError  # noqa: E402

DEFAULT_DATASET = Path("data/calibration/reranker_pairs.jsonl")
POOL_SIZE = 8
LATENCY_DOCS = 20
SEED = 20261211


@dataclass
class Sample:
    query: str
    documents: list[str]
    answerable: bool
    positive: str | None = None


@dataclass
class Decision:
    threshold: float
    recall: float
    refusal: float
    balanced: float
    f1: float


def load_samples(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{number}: invalid JSON: {exc}") from exc
        if not row.get("query"):
            raise SystemExit(f"{path}:{number}: query is required")
        if row.get("unanswerable"):
            rows.append(row)
            continue
        if not row.get("positive"):
            raise SystemExit(f"{path}:{number}: positive is required")
        rows.append(row)
    if not rows:
        raise SystemExit(f"{path}: no samples")
    return rows


def build_samples(rows: list[dict[str, Any]], rng: random.Random) -> list[Sample]:
    pool = [row["positive"] for row in rows if row.get("positive")]
    samples: list[Sample] = []
    for row in rows:
        if row.get("unanswerable"):
            documents = rng.sample(pool, min(POOL_SIZE, len(pool)))
            samples.append(Sample(row["query"], documents, answerable=False))
            continue
        own = list(row.get("negatives", []))
        others = [text for text in pool if text != row["positive"]]
        extra = rng.sample(others, min(3, len(others)))
        documents = [row["positive"], *own, *extra]
        rng.shuffle(documents)
        samples.append(
            Sample(row["query"], documents, answerable=True, positive=row["positive"])
        )
    return samples


def auc(positive: list[float], negative: list[float]) -> float:
    """Probability that a relevant passage outranks an irrelevant one."""
    if not positive or not negative:
        return float("nan")
    wins = 0.0
    for high in positive:
        for low in negative:
            if high > low:
                wins += 1.0
            elif high == low:
                wins += 0.5
    return wins / (len(positive) * len(negative))


def sweep(samples: list[Sample], maxima: list[float]) -> list[Decision]:
    decisions: list[Decision] = []
    answerable = [score for score, sample in zip(maxima, samples, strict=True) if sample.answerable]
    unanswerable = [
        score for score, sample in zip(maxima, samples, strict=True) if not sample.answerable
    ]
    for step in range(1, 100):
        threshold = round(step / 100, 2)
        kept = sum(1 for score in answerable if score >= threshold)
        refused = sum(1 for score in unanswerable if score < threshold)
        recall = kept / len(answerable) if answerable else 1.0
        refusal = refused / len(unanswerable) if unanswerable else 1.0
        precision_denominator = kept + (len(unanswerable) - refused)
        precision = kept / precision_denominator if precision_denominator else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        decisions.append(
            Decision(
                threshold=threshold,
                recall=recall,
                refusal=refusal,
                balanced=(recall + refusal) / 2,
                f1=f1,
            )
        )
    return decisions


def recommend(
    decisions: list[Decision],
    observed: list[float] | None = None,
    max_false_refusal: float = 0.10,
) -> Decision:
    """Pick a threshold inside the empty band, not at its edge.

    Several thresholds often score identically (the model is bimodal), so among
    the best ones the script prefers the value farthest from any observed score:
    that is the middle of the gap between relevant and irrelevant passages, and
    it survives small changes in the knowledge base.
    """
    safe = [
        item
        for item in decisions
        if (1 - item.recall) <= max_false_refusal and (1 - item.refusal) <= 0.10
    ]
    candidates = safe or decisions
    best_balanced = max(item.balanced for item in candidates)
    tied = [item for item in candidates if abs(item.balanced - best_balanced) < 1e-9]
    if observed:
        return max(
            tied,
            key=lambda item: min(abs(item.threshold - score) for score in observed),
        )
    return tied[0]


async def measure_latency(
    reranker: CrossEncoderReranker, sample: Sample
) -> tuple[float, float]:
    texts = sample.documents * (LATENCY_DOCS // max(len(sample.documents), 1) + 1)
    texts = texts[:LATENCY_DOCS]
    started = time.perf_counter()
    scores = await reranker.score(sample.query, texts)
    elapsed = time.perf_counter() - started
    per_document = elapsed / max(len(scores), 1)
    return elapsed * 1000, per_document * 1000


async def run(settings: Settings, dataset: Path, json_path: Path | None) -> int:
    rows = load_samples(dataset)
    rng = random.Random(SEED)
    samples = build_samples(rows, rng)
    reranker = CrossEncoderReranker(settings)

    print(f"провайдер:  {settings.reranker_provider}")
    print(f"модель:     {settings.reranker_model}")
    print(f"выборка:    {len(samples)} запросов, "
          f"{sum(s.answerable for s in samples)} с ответом, "
          f"{sum(not s.answerable for s in samples)} без ответа")

    maxima: list[float] = []
    pair_scores: list[tuple[bool, float]] = []
    started = time.perf_counter()
    try:
        for number, sample in enumerate(samples, 1):
            scores = await reranker.score(sample.query, sample.documents)
            maxima.append(max(scores))
            if sample.answerable and sample.positive is not None:
                for text, score in zip(sample.documents, scores, strict=True):
                    pair_scores.append((text == sample.positive, score))
            print(f"\r  {number}/{len(samples)}", end="", flush=True)
    except RerankerError as exc:
        print(f"\nОШИБКА: {exc}")
        return 1
    elapsed = time.perf_counter() - started
    print(f"\n  готово за {elapsed:.1f} с")

    positive_scores = [score for score, sample in zip(maxima, samples, strict=True)
                       if sample.answerable]
    negative_scores = [score for score, sample in zip(maxima, samples, strict=True)
                       if not sample.answerable]
    decisions = sweep(samples, maxima)
    best = recommend(decisions, maxima)
    current = min(decisions, key=lambda item: abs(item.threshold - settings.reranker_threshold))
    pair_auc = auc(
        [score for flag, score in pair_scores if flag],
        [score for flag, score in pair_scores if not flag],
    )
    query_auc = auc(positive_scores, negative_scores)

    print("\n--- распределение максимального балла ---")
    print(f"с ответом:   медиана {statistics.median(positive_scores):.3f}, "
          f"мин {min(positive_scores):.3f}, макс {max(positive_scores):.3f}")
    if negative_scores:
        print(f"без ответа:  медиана {statistics.median(negative_scores):.3f}, "
              f"мин {min(negative_scores):.3f}, макс {max(negative_scores):.3f}")
    print(f"AUC пар:     {pair_auc:.3f}")
    print(f"AUC запросов:{query_auc:.3f}")

    print("\n--- порог ---")
    print("порог  нашли  отказали  balanced   F1")
    for item in decisions:
        if round(item.threshold * 100) % 5 == 0:
            print(f"{item.threshold:5.2f}  {item.recall:5.0%}  {item.refusal:8.0%}  "
                  f"{item.balanced:8.3f}  {item.f1:.3f}")
    print(f"\nсейчас в конфиге: {current.threshold:.2f} "
          f"(находит {current.recall:.0%}, отказывает {current.refusal:.0%})")
    print(f"рекомендация:     {best.threshold:.2f} "
          f"(находит {best.recall:.0%}, отказывает {best.refusal:.0%})")

    latency_ms, per_document_ms = await measure_latency(reranker, samples[0])
    print(f"\nлатентность: {per_document_ms:.0f} мс на пару, "
          f"{latency_ms:.0f} мс на {LATENCY_DOCS} кандидатов")

    print("\nстроки для .env:")
    print(f"RERANKER_THRESHOLD={best.threshold:.2f}")
    print(f"RERANKER_CALIBRATED_MODEL={settings.reranker_model}")

    if json_path is not None:
        payload = {
            "provider": settings.reranker_provider,
            "model": settings.reranker_model,
            "dataset": str(dataset),
            "samples": len(samples),
            "answerable": sum(s.answerable for s in samples),
            "pair_auc": round(pair_auc, 4),
            "query_auc": round(query_auc, 4),
            "median_positive": round(statistics.median(positive_scores), 4),
            "median_unanswerable": (
                round(statistics.median(negative_scores), 4) if negative_scores else None
            ),
            "recommended": best.threshold,
            "recommended_recall": round(best.recall, 4),
            "recommended_refusal": round(best.refusal, 4),
            "per_document_ms": round(per_document_ms, 2),
            "thresholds": [
                {
                    "threshold": item.threshold,
                    "recall": round(item.recall, 4),
                    "refusal": round(item.refusal, 4),
                    "balanced": round(item.balanced, 4),
                    "f1": round(item.f1, 4),
                }
                for item in decisions
            ],
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"отчёт: {json_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Калибровка порога реранкера")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--json", type=Path, default=None, help="сохранить отчёт в JSON")
    parser.add_argument("--model", default="", help="переопределить RERANKER_MODEL")
    parser.add_argument("--provider", default="", help="onnx или sentence_transformers")
    args = parser.parse_args()

    settings = get_settings()
    overrides: dict[str, Any] = {}
    if args.model:
        overrides["reranker_model"] = args.model
    if args.provider:
        overrides["reranker_provider"] = args.provider
    if overrides:
        settings = settings.model_copy(update=overrides)

    if not args.dataset.is_file():
        print(f"нет файла {args.dataset}")
        return 1
    return asyncio.run(run(settings, args.dataset, args.json))


if __name__ == "__main__":
    raise SystemExit(main())
