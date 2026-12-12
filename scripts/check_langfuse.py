"""Verify that Langfuse accepts traces from this application.

    python scripts/check_langfuse.py

Reads LANGFUSE_* from ``.env``, emits two spans with a deterministic trace id,
flushes the SDK, then reads the trace back through the Langfuse API. Secrets are
never printed: only key lengths and the resulting trace URL.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.core.telemetry import Telemetry  # noqa: E402
from langfuse import Langfuse  # noqa: E402


async def run() -> int:
    settings = get_settings()
    public_key = settings.langfuse_public_key.strip()
    secret_key = settings.langfuse_secret_key.strip()
    host = settings.langfuse_host.rstrip("/")

    print(f"host:        {host}")
    print(f"public key:  {'есть' if public_key else 'ПУСТО'} ({len(public_key)} символов)")
    print(f"secret key:  {'есть' if secret_key else 'ПУСТО'} ({len(secret_key)} символов)")
    if not public_key or not secret_key:
        print("\nЗаполните LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY в .env")
        return 2

    client = Langfuse(public_key=public_key, secret_key=secret_key, host=host)
    telemetry = Telemetry(settings, client=client)
    seed = uuid4()
    trace_id = client.create_trace_id(seed=str(seed))

    started = time.perf_counter()
    async with telemetry.span(
        "demo.langfuse_check",
        trace_id=seed,
        metadata={"source": "check_langfuse", "step": 1},
    ):
        await asyncio.sleep(0.2)
    async with telemetry.span(
        "demo.langfuse_step",
        trace_id=seed,
        metadata={"source": "check_langfuse", "step": 2},
    ):
        await asyncio.sleep(0.1)
    telemetry.shutdown()
    print(f"spans sent:  2 за {time.perf_counter() - started:.2f} с, flush выполнен")

    observations: list[object] = []
    last_error: str | None = None
    for _attempt in range(15):
        try:
            page = client.api.observations.get_many(trace_id=trace_id, limit=50)
            observations = list(getattr(page, "data", []) or [])
            if observations:
                break
        except Exception as exc:  # noqa: BLE001 - ingestion is asynchronous
            last_error = f"{type(exc).__name__}: {exc}"
        await asyncio.sleep(1)
    if not observations:
        print(f"\nТрейс не появился за 15 с: {last_error or 'наблюдений нет'}")
        print("Проверьте host и права ключей проекта.")
        return 1

    names = [str(getattr(observation, "name", "?")) for observation in observations]
    starts = [
        getattr(observation, "start_time", None) for observation in observations
    ]
    ends = [getattr(observation, "end_time", None) for observation in observations]
    valid_starts = [value for value in starts if value is not None]
    valid_ends = [value for value in ends if value is not None]
    total = None
    if valid_starts and valid_ends:
        total = (max(valid_ends) - min(valid_starts)).total_seconds()
    print(f"\nтрейс:       {trace_id}")
    print(f"спаны:       {', '.join(names)}")
    if total is not None:
        print(f"длительность: {total:.3f} с")
    print(f"ссылка:      {client.get_trace_url(trace_id=trace_id)}")
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(run()))


if __name__ == "__main__":
    main()
