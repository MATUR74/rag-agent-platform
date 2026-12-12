"""Run the demo question set against a live stand and score the answers.

    python scripts/run_demo_eval.py --phase before
    python scripts/load_demo_corpus.py --v2
    python scripts/run_demo_eval.py --phase after

Each question is sent to ``POST /api/v1/ask`` with the role from the dataset.
Cache is disabled so every run exercises retrieval, the reranker and the model.
The script checks the answer, the cited document and, for restricted roles,
that no forbidden document appears in the citations.

Output: ``evals/demo_results_<phase>.json`` plus a compact console table.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402

BASE_URL = "http://127.0.0.1:8000"
QUESTIONS_PATH = ROOT / "evals" / "demo_questions.jsonl"
STATE_PATH = ROOT / "evals" / "demo_stand.json"
REFUSAL = "В базе знаний нет информации по этому вопросу"

FORBIDDEN_TITLES = {
    "support": ("Партнёрский прайс-лист", "Финансовый регламент"),
    "sales": ("Финансовый регламент",),
    "finance": (),
}


def load_state() -> dict[str, Any]:
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def load_questions(phase: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["phase"] == phase:
                rows.append(row)
    return rows


def dev_token(client: httpx.Client, stand: dict[str, Any], role: str) -> str:
    settings = get_settings()
    response = client.post(
        f"{BASE_URL}/api/v1/auth/dev-token",
        headers={"X-Dev-Auth-Key": settings.dev_auth_key or ""},
        json={
            "tenant_id": stand["tenant_id"],
            "user_id": stand["users"][role],
            "roles": [role],
        },
        timeout=30,
    )
    response.raise_for_status()
    return str(response.json()["access_token"])


def _field(line: str, prefix: str) -> str:
    rest = line[len(prefix) :]
    return rest[1:] if rest.startswith(" ") else rest


def ask(client: httpx.Client, token: str, question: str, timeout_s: float = 240) -> dict[str, Any]:
    started = time.perf_counter()
    ttft_ms: float | None = None
    parts: list[str] = []
    citations: list[dict[str, Any]] = []
    event: str | None = None
    data_lines: list[str] = []
    error: str | None = None

    with client.stream(
        "POST",
        f"{BASE_URL}/api/v1/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": question, "top_k": 5, "use_cache": False},
        timeout=timeout_s,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line == "":
                if event:
                    payload = "\n".join(data_lines)
                    if event == "token" and payload:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - started) * 1000
                        parts.append(payload)
                    elif event == "citations":
                        citations = json.loads(payload) if payload else []
                    elif event == "error":
                        error = payload
                event, data_lines = None, []
                continue
            if line.startswith("event:"):
                event = _field(line, "event:").strip()
            elif line.startswith("data:"):
                data_lines.append(_field(line, "data:"))

    return {
        "answer": "".join(parts).strip(),
        "citations": citations,
        "error": error,
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "total_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def score(row: dict[str, Any], response: dict[str, Any], role: str) -> dict[str, Any]:
    answer = response["answer"]
    titles = [str(item.get("document_title", "")) for item in response["citations"]]
    refused = answer.strip().rstrip(". ") == REFUSAL
    keyword_ok = any(word.lower() in answer.lower() for word in row["must_any"])
    expected_title = row["expected_title"]
    source_ok = expected_title.lower() in " | ".join(titles).lower() if expected_title else None
    leaks = [
        title
        for title in titles
        if any(forbidden.lower() in title.lower() for forbidden in FORBIDDEN_TITLES[role])
    ]
    if row["answerable"]:
        passed = not refused and keyword_ok and source_ok is not False and not response["error"]
    else:
        passed = refused and not response["error"]
    return {
        "id": row["id"],
        "kind": row["kind"],
        "role": role,
        "question": row["question"],
        "expected_answerable": row["answerable"],
        "answered": not refused,
        "keyword_ok": keyword_ok,
        "source_ok": source_ok,
        "leaks": leaks,
        "passed": passed,
        "answer": answer,
        "citations": titles,
        "ttft_ms": response["ttft_ms"],
        "total_ms": response["total_ms"],
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_kind: dict[str, dict[str, int]] = {}
    for result in results:
        bucket = by_kind.setdefault(result["kind"], {"passed": 0, "total": 0})
        bucket["total"] += 1
        bucket["passed"] += int(result["passed"])
    ttfts = [item["ttft_ms"] for item in results if item["ttft_ms"] is not None]
    return {
        "by_kind": by_kind,
        "passed": sum(int(item["passed"]) for item in results),
        "total": len(results),
        "leaks": sum(len(item["leaks"]) for item in results),
        "median_ttft_ms": sorted(ttfts)[len(ttfts) // 2] if ttfts else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    parser.add_argument("--only", default="", help="comma-separated question ids")
    args = parser.parse_args()

    stand = load_state()
    questions = load_questions(args.phase)
    if args.only:
        wanted = {item.strip() for item in args.only.split(",") if item.strip()}
        questions = [row for row in questions if row["id"] in wanted]
    if not questions:
        print("no questions for this phase", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    with httpx.Client() as client:
        tokens = {role: dev_token(client, stand, role) for role in ("support", "sales", "finance")}
        for row in questions:
            role = row["roles"][0]
            response = ask(client, tokens[role], row["question"])
            result = score(row, response, role)
            results.append(result)
            mark = "OK  " if result["passed"] else "FAIL"
            preview = result["answer"].replace("\n", " ")[:88]
            print(f"{mark} {result['id']:<4} {role:<7} {result['total_ms']:>7.0f}ms  {preview}")

    summary = summarize(results)
    payload = {
        "phase": args.phase,
        "ran_at": datetime.now(UTC).isoformat(),
        "model": get_settings().llm_primary,
        "summary": summary,
        "results": results,
    }
    output = ROOT / "evals" / f"demo_results_{args.phase}.json"
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\nsummary")
    for kind, bucket in summary["by_kind"].items():
        print(f"  {kind:<12} {bucket['passed']}/{bucket['total']}")
    print(f"  passed       {summary['passed']}/{summary['total']}")
    print(f"  acl leaks    {summary['leaks']}")
    print(f"  median TTFT  {summary['median_ttft_ms']} ms")
    print(f"  results      {output.relative_to(ROOT)}")
    return 0 if summary["passed"] == summary["total"] and summary["leaks"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
