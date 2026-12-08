"""Dev runner: forces the Selector event loop on Windows.

psycopg (used by the LangGraph Postgres checkpointer) cannot run on Windows'
ProactorEventLoop. This runner keeps HITL state in Postgres locally; the plain
``uvicorn`` command still works but falls back to MemorySaver on Windows.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


async def _serve(host: str, port: int) -> None:
    config = uvicorn.Config(
        "app.main:app",
        host=host,
        port=port,
        log_level="info",
    )
    server = uvicorn.Server(config)
    await server.serve()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(_serve(args.host, args.port))


if __name__ == "__main__":
    main()
