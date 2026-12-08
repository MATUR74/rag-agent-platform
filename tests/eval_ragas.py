"""Manual Golden Set evaluation against a running API.

Usage (no CI gate yet):

    $env:RUN_EVAL='1'
    $env:EVAL_AUTH_TOKEN='<jwt>'
    python tests/eval_ragas.py

The API must run with a real Gemini key and loaded documents. The script prints
an ``EvaluationMetricReport`` JSON and writes ``evals/last_report.json``.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import httpx
from app.core.config import get_settings
from app.services.evaluation import (
    AnswerWithContext,
    GeminiRagasJudge,
    GoldenSample,
    RagasEvaluator,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_SET = ROOT / "evals" / "golden_set.json"
REPORT = ROOT / "evals" / "last_report.json"


async def _ask(client: httpx.AsyncClient, question: str) -> AnswerWithContext:
    tokens: list[str] = []
    contexts: list[str] = []
    async with client.stream(
        "POST", "/api/v1/ask", json={"question": question, "use_cache": False}
    ) as response:
        response.raise_for_status()
        event = ""
        async for line in response.aiter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = line.split(":", 1)[1].strip()
                if event == "token" and data:
                    tokens.append(data)
                elif event == "citations" and data:
                    for item in json.loads(data):
                        contexts.append(item.get("quote_snippet", ""))
    return AnswerWithContext(answer="".join(tokens), contexts=contexts)


async def main() -> None:
    if os.environ.get("RUN_EVAL") != "1":
        print("SKIP: set RUN_EVAL=1 to run the Golden Set evaluation")
        return
    token = os.environ.get("EVAL_AUTH_TOKEN")
    if not token:
        raise SystemExit("EVAL_AUTH_TOKEN is required")
    base_url = os.environ.get("EVAL_API_URL", "http://127.0.0.1:8000")

    samples = [GoldenSample(**item) for item in json.loads(GOLDEN_SET.read_text(encoding="utf-8"))]
    settings = get_settings()
    evaluator = RagasEvaluator(
        GeminiRagasJudge(settings),
        faithfulness_threshold=0.9,
        min_samples=5,
    )
    async with httpx.AsyncClient(
        base_url=base_url,
        headers={"Authorization": f"Bearer {token}"},
        timeout=120.0,
    ) as client:
        report = await evaluator.evaluate(samples, lambda question: _ask(client, question))
    payload = report.model_dump(mode="json")
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
