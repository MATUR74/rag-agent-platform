"""Run the hand-labelled Golden Set through retrieval and reranking.

This evaluates the part that decides whether an answer is possible at all:
embedding, hybrid search, ACL filtering, cross-encoder reranking and the
honesty threshold. It does not call the generative model, so a full run is
cheap and repeatable.

    python scripts/run_golden_eval.py
    python scripts/run_golden_eval.py --limit 20 --concurrency 2
    python scripts/run_golden_eval.py --kind fact,acl

Outputs:
    evals/golden_results.json
    evals/golden_report.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.db.session import dispose_engine, get_session_factory  # noqa: E402
from app.services.ingestion.embedder import build_embedding_provider  # noqa: E402
from app.services.rag.reranker import CrossEncoderReranker  # noqa: E402
from app.services.rag.retriever import RAGRetriever  # noqa: E402

GOLDEN_SET = ROOT / "evals" / "golden_set.json"
STAND = ROOT / "evals" / "demo_stand.json"
RESULTS = ROOT / "evals" / "golden_results.json"
REPORT = ROOT / "evals" / "golden_report.md"


def load_rows(kinds: set[str] | None, limit: int | None) -> list[dict[str, Any]]:
    rows = json.loads(GOLDEN_SET.read_text(encoding="utf-8"))
    if kinds:
        rows = [row for row in rows if row["kind"] in kinds]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise SystemExit("Golden Set is empty after filters")
    return rows


def percentile(values: list[float], part: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(part * (len(ordered) - 1))))
    return ordered[index]


def threshold_report(
    answerable: list[float],
    negative: list[float],
    current: float,
    observed: list[float],
) -> dict[str, Any]:
    decisions: list[dict[str, float]] = []
    for step in range(1, 100):
        threshold = round(step / 100, 2)
        kept = sum(score >= threshold for score in answerable)
        refused = sum(score < threshold for score in negative)
        recall = kept / len(answerable) if answerable else 1.0
        refusal = refused / len(negative) if negative else 1.0
        decisions.append(
            {
                "threshold": threshold,
                "recall": recall,
                "refusal": refusal,
                "balanced": (recall + refusal) / 2,
            }
        )
    safe = [
        item for item in decisions if (1 - item["recall"]) <= 0.10 and (1 - item["refusal"]) <= 0.10
    ]
    candidates = safe or decisions
    best = max(item["balanced"] for item in candidates)
    tied = [item for item in candidates if abs(item["balanced"] - best) < 1e-9]
    recommended = max(
        tied,
        key=lambda item: min(abs(item["threshold"] - score) for score in observed),
    )
    current_kept = sum(score >= current for score in answerable)
    current_refused = sum(score < current for score in negative)
    return {
        "current_threshold": current,
        "current_recall": round(current_kept / len(answerable), 4) if answerable else None,
        "current_refusal": round(current_refused / len(negative), 4) if negative else None,
        "recommended_threshold": recommended["threshold"],
        "recommended_recall": round(recommended["recall"], 4),
        "recommended_refusal": round(recommended["refusal"], 4),
        "positive_min": round(min(answerable), 4) if answerable else None,
        "positive_p10": round(percentile(answerable, 0.10), 4) if answerable else None,
        "positive_median": round(statistics.median(answerable), 4) if answerable else None,
        "negative_p90": round(percentile(negative, 0.90), 4) if negative else None,
        "negative_max": round(max(negative), 4) if negative else None,
    }


def summarize(
    results: list[dict[str, Any]], current_threshold: float
) -> tuple[dict[str, Any], dict[str, dict[str, int]], dict[str, Any]]:
    by_kind: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    for result in results:
        bucket = by_kind[str(result["kind"])]
        bucket["total"] += 1
        bucket["passed"] += int(bool(result["passed"]))

    answerable_scores = [float(item["max_score"]) for item in results if item["answerable"]]
    negative_scores = [float(item["max_score"]) for item in results if not item["answerable"]]
    observed = [float(item["max_score"]) for item in results]
    sweep = threshold_report(answerable_scores, negative_scores, current_threshold, observed)
    latencies = [float(item["latency_ms"]) for item in results]
    leaks = [item for item in results if item["leaks"]]
    answerable_results = [item for item in results if item["answerable"]]
    summary = {
        "total": len(results),
        "passed": sum(int(bool(item["passed"])) for item in results),
        "by_kind": dict(by_kind),
        "expected_hit": sum(int(bool(item["expected_hit"])) for item in answerable_results),
        "content_hit": sum(int(bool(item["content_hit"])) for item in answerable_results),
        "expected_in_candidates": sum(
            int(bool(item["expected_in_candidates"])) for item in answerable_results
        ),
        "answerable": len(answerable_results),
        "leaks": len(leaks),
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else None,
        "p95_latency_ms": round(percentile(latencies, 0.95), 1) if latencies else None,
        "threshold": sweep,
    }
    return summary, by_kind, sweep


def failure_reason(result: dict[str, Any]) -> str:
    if result["leaks"]:
        return "ACL leak: " + ", ".join(str(item) for item in result["leaks"])
    score = float(result["max_score"])
    if not result["answerable"]:
        return f"answered a question the corpus does not cover (score {score:.4f})"
    reasons: list[str] = []
    if not result["expected_hit"]:
        reasons.append("expected document is not in the top-5")
    if not result["content_hit"]:
        reasons.append("expected fragment text is missing from the retrieved chunks")
    if not result["confident"]:
        reasons.append(f"score {score:.4f} is below the threshold")
    return "; ".join(reasons) or "unclassified"


def build_report(
    summary: dict[str, Any],
    by_kind: dict[str, dict[str, int]],
    sweep: dict[str, Any],
    results: list[dict[str, Any]],
) -> str:
    lines = [
        "# Golden Set: retrieval and refusal quality",
        "",
        f"Questions: **{summary['total']}**; passed: **{summary['passed']}/{summary['total']}**.",
        f"Expected document in top-5: **{summary['expected_hit']}/{summary['answerable']}**; "
        f"answer keyword in those chunks: **{summary['content_hit']}/{summary['answerable']}**; "
        f"anywhere in candidates: **{summary['expected_in_candidates']}/{summary['answerable']}**.",
        f"ACL leaks: **{summary['leaks']}**. "
        f"Median retrieval+rerank: **{summary['median_latency_ms']} ms**; "
        f"p95: **{summary['p95_latency_ms']} ms**.",
        "",
        "| Kind | Passed | Total |",
        "|---|---|---|",
    ]
    for kind, bucket in sorted(by_kind.items()):
        lines.append(f"| {kind} | {bucket['passed']} | {bucket['total']} |")
    lines += [
        "",
        "## Threshold",
        "",
        "| Metric | Current | Recommended |",
        "|---|---|---|",
        f"| Threshold | {sweep['current_threshold']} | {sweep['recommended_threshold']} |",
        f"| Recall on answerable | {sweep['current_recall']} | {sweep['recommended_recall']} |",
        f"| Refusal on negative | {sweep['current_refusal']} | {sweep['recommended_refusal']} |",
        "",
        f"Positive scores: min {sweep['positive_min']}, p10 {sweep['positive_p10']}, "
        f"median {sweep['positive_median']}. "
        f"Negative scores: p90 {sweep['negative_p90']}, max {sweep['negative_max']}.",
        "",
        "## Failures",
        "",
    ]
    failed = [item for item in results if not item["passed"]]
    if failed:
        lines += ["| ID | Kind | Score | Question | Reason |", "|---|---|---|---|---|"]
        for item in failed:
            question = str(item["question"]).replace("|", "\\|")
            lines.append(
                f"| `{item['id']}` | {item['kind']} | {float(item['max_score']):.4f} | "
                f"{question} | {failure_reason(item)} |"
            )
    else:
        lines.append("None: every question passed.")
    lines += [
        "",
        "`pass` means: for answerable questions the expected document is in top-5, "
        "the chunk contains an expected keyword, the score is above the threshold and "
        "there is no ACL leak; for unanswerable questions the score is below the "
        "threshold and no forbidden document is retrieved.",
        "",
    ]
    return "\n".join(lines) + "\n"


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--kind", default="", help="comma-separated kinds")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--json", type=Path, default=RESULTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="rebuild the report from an existing results file, without querying the database",
    )
    args = parser.parse_args()

    if args.report_only:
        data = json.loads(args.json.read_text(encoding="utf-8"))
        existing: list[dict[str, Any]] = [dict(item) for item in data["results"]]
        summary, by_kind, sweep = summarize(existing, get_settings().reranker_threshold)
        args.report.write_text(build_report(summary, by_kind, sweep, existing), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["passed"] == summary["total"] else 1

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--kind", default="", help="comma-separated kinds")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--json", type=Path, default=RESULTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()

    kinds = {item.strip() for item in args.kind.split(",") if item.strip()} or None
    rows = load_rows(kinds, args.limit)
    stand = json.loads(STAND.read_text(encoding="utf-8"))
    tenant_id = UUID(stand["tenant_id"])
    settings = get_settings()
    embedder = build_embedding_provider(settings)
    retriever = RAGRetriever(get_session_factory(), settings)
    reranker = CrossEncoderReranker(settings)
    semaphore = asyncio.Semaphore(max(1, args.concurrency))

    async def evaluate(row: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            started = time.perf_counter()
            roles = sorted({str(row.get("role", "support")), "all"})
            embedding = await embedder.embed_query(str(row["question"]))
            candidates = await retriever.search(
                tenant_id=tenant_id,
                user_roles=roles,
                query_text=str(row["question"]),
                query_embedding=embedding,
                top_k=settings.retrieval_top_k,
            )
            if candidates:
                probabilities = await reranker.score(
                    str(row["question"]), [chunk.content for chunk in candidates]
                )
                scored = sorted(
                    zip(candidates, probabilities, strict=True),
                    key=lambda pair: pair[1],
                    reverse=True,
                )
            else:
                scored = []
            top = scored[: settings.rerank_top_k]
            titles = [chunk.document_title for chunk, _ in top]
            top_text = " ".join(chunk.content for chunk, _ in top)
            all_titles = [chunk.document_title for chunk, _ in scored]
            max_score = max((score for _, score in top), default=0.0)
            expected = [str(item) for item in row.get("expected_sources", [])]
            forbidden = [str(item) for item in row.get("forbidden_sources", [])]
            must_any = [str(item) for item in row.get("must_any", [])]
            expected_hit = any(
                any(exp.lower() in title.lower() for title in titles) for exp in expected
            )
            content_hit = (
                any(str(token).lower() in top_text.lower() for token in must_any)
                if must_any
                else expected_hit
            )
            expected_in_candidates = any(
                any(exp.lower() in title.lower() for title in all_titles) for exp in expected
            )
            leaks = [
                title
                for title in all_titles
                if any(item.lower() in title.lower() for item in forbidden)
            ]
            confident = max_score >= settings.reranker_threshold
            if row["answerable"]:
                passed = expected_hit and content_hit and confident and not leaks
            else:
                passed = not confident and not leaks
            return {
                "id": row["id"],
                "kind": row["kind"],
                "role": row["role"],
                "question": row["question"],
                "answerable": bool(row["answerable"]),
                "expected_sources": expected,
                "forbidden_sources": forbidden,
                "top_titles": titles,
                "max_score": round(max_score, 6),
                "confident": confident,
                "expected_hit": expected_hit,
                "content_hit": content_hit,
                "expected_in_candidates": expected_in_candidates,
                "leaks": leaks,
                "passed": passed,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }

    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    tasks = [asyncio.create_task(evaluate(row)) for row in rows]
    for number, task in enumerate(asyncio.as_completed(tasks), 1):
        result = await task
        results.append(result)
        if number % 10 == 0 or number == len(tasks):
            print(f"\r  {number}/{len(tasks)}", end="", flush=True)
    print(f"\n  elapsed {time.perf_counter() - started:.1f} s")

    results.sort(key=lambda item: str(item["id"]))
    summary, by_kind, sweep = summarize(results, settings.reranker_threshold)
    args.json.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.report.write_text(build_report(summary, by_kind, sweep, results), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    await dispose_engine()
    return 0 if summary["passed"] == summary["total"] else 1

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--kind", default="", help="comma-separated kinds")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--json", type=Path, default=RESULTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()

    kinds = {item.strip() for item in args.kind.split(",") if item.strip()} or None
    rows = load_rows(kinds, args.limit)
    stand = json.loads(STAND.read_text(encoding="utf-8"))
    tenant_id = UUID(stand["tenant_id"])
    settings = get_settings()
    embedder = build_embedding_provider(settings)
    retriever = RAGRetriever(get_session_factory(), settings)
    reranker = CrossEncoderReranker(settings)
    semaphore = asyncio.Semaphore(max(1, args.concurrency))

    async def evaluate(row: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            started = time.perf_counter()
            roles = sorted({str(row.get("role", "support")), "all"})
            embedding = await embedder.embed_query(str(row["question"]))
            candidates = await retriever.search(
                tenant_id=tenant_id,
                user_roles=roles,
                query_text=str(row["question"]),
                query_embedding=embedding,
                top_k=settings.retrieval_top_k,
            )
            if candidates:
                probabilities = await reranker.score(
                    str(row["question"]), [chunk.content for chunk in candidates]
                )
                scored = sorted(
                    zip(candidates, probabilities, strict=True),
                    key=lambda pair: pair[1],
                    reverse=True,
                )
            else:
                scored = []
            top = scored[: settings.rerank_top_k]
            titles = [chunk.document_title for chunk, _ in top]
            top_text = " ".join(chunk.content for chunk, _ in top)
            all_titles = [chunk.document_title for chunk, _ in scored]
            max_score = max((score for _, score in top), default=0.0)
            expected = [str(item) for item in row.get("expected_sources", [])]
            forbidden = [str(item) for item in row.get("forbidden_sources", [])]
            must_any = [str(item) for item in row.get("must_any", [])]
            expected_hit = any(
                any(exp.lower() in title.lower() for title in titles) for exp in expected
            )
            content_hit = (
                any(str(token).lower() in top_text.lower() for token in must_any)
                if must_any
                else expected_hit
            )
            expected_in_candidates = any(
                any(exp.lower() in title.lower() for title in all_titles) for exp in expected
            )
            leaks = [
                title
                for title in all_titles
                if any(item.lower() in title.lower() for item in forbidden)
            ]
            confident = max_score >= settings.reranker_threshold
            if row["answerable"]:
                passed = expected_hit and content_hit and confident and not leaks
            else:
                passed = not confident and not leaks
            return {
                "id": row["id"],
                "kind": row["kind"],
                "role": row["role"],
                "question": row["question"],
                "answerable": bool(row["answerable"]),
                "expected_sources": expected,
                "forbidden_sources": forbidden,
                "top_titles": titles,
                "max_score": round(max_score, 6),
                "confident": confident,
                "expected_hit": expected_hit,
                "content_hit": content_hit,
                "expected_in_candidates": expected_in_candidates,
                "leaks": leaks,
                "passed": passed,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            }

    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    tasks = [asyncio.create_task(evaluate(row)) for row in rows]
    for number, task in enumerate(asyncio.as_completed(tasks), 1):
        result = await task
        results.append(result)
        if number % 10 == 0 or number == len(tasks):
            print(f"\r  {number}/{len(tasks)}", end="", flush=True)
    print(f"\n  elapsed {time.perf_counter() - started:.1f} s")

    results.sort(key=lambda item: str(item["id"]))
    by_kind: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    for result in results:
        bucket = by_kind[str(result["kind"])]
        bucket["total"] += 1
        bucket["passed"] += int(bool(result["passed"]))

    answerable_scores = [float(item["max_score"]) for item in results if item["answerable"]]
    negative_scores = [float(item["max_score"]) for item in results if not item["answerable"]]
    observed = [float(item["max_score"]) for item in results]
    sweep = threshold_report(
        answerable_scores,
        negative_scores,
        settings.reranker_threshold,
        observed,
    )
    latencies = [float(item["latency_ms"]) for item in results]
    leaks = [item for item in results if item["leaks"]]
    answerable_results = [item for item in results if item["answerable"]]
    summary = {
        "total": len(results),
        "passed": sum(int(bool(item["passed"])) for item in results),
        "by_kind": dict(by_kind),
        "expected_hit": sum(int(bool(item["expected_hit"])) for item in answerable_results),
        "content_hit": sum(int(bool(item["content_hit"])) for item in answerable_results),
        "expected_in_candidates": sum(
            int(bool(item["expected_in_candidates"])) for item in answerable_results
        ),
        "answerable": len(answerable_results),
        "leaks": len(leaks),
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else None,
        "p95_latency_ms": round(percentile(latencies, 0.95), 1) if latencies else None,
        "threshold": sweep,
    }
    args.json.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Golden Set: retrieval and refusal quality",
        "",
        f"Questions: **{summary['total']}**; passed: **{summary['passed']}/{summary['total']}**.",
        f"Expected document in top-5: **{summary['expected_hit']}/{summary['answerable']}**; "
        f"answer keyword in those chunks: **{summary['content_hit']}/{summary['answerable']}**; "
        f"anywhere in candidates: **{summary['expected_in_candidates']}/{summary['answerable']}**.",
        f"ACL leaks: **{summary['leaks']}**. "
        f"Median retrieval+rerank: **{summary['median_latency_ms']} ms**; "
        f"p95: **{summary['p95_latency_ms']} ms**.",
        "",
        "| Kind | Passed | Total |",
        "|---|---|---|",
    ]
    for kind, bucket in sorted(by_kind.items()):
        lines.append(f"| {kind} | {bucket['passed']} | {bucket['total']} |")
    lines += [
        "",
        "## Threshold",
        "",
        "| Metric | Current | Recommended |",
        "|---|---|---|",
        f"| Threshold | {sweep['current_threshold']} | {sweep['recommended_threshold']} |",
        f"| Recall on answerable | {sweep['current_recall']} | {sweep['recommended_recall']} |",
        f"| Refusal on negative | {sweep['current_refusal']} | {sweep['recommended_refusal']} |",
        "",
        f"Positive scores: min {sweep['positive_min']}, p10 {sweep['positive_p10']}, "
        f"median {sweep['positive_median']}. "
        f"Negative scores: p90 {sweep['negative_p90']}, max {sweep['negative_max']}.",
        "",
        "`pass` means: for answerable questions the expected document is in top-5, "
        "the chunk contains an expected keyword, the score is above the threshold and "
        "there is no ACL leak; for unanswerable questions the score is below the "
        "threshold and no forbidden document is retrieved.",
        "",
    ]
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    await dispose_engine()
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
