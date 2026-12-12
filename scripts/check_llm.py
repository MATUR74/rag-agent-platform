"""One-call diagnostic for the configured LLM provider.

Runs without Postgres, Redis or MinIO: it builds the transport from settings,
streams a short answer and prints time-to-first-token, total time and size of
the reply. Use it before the full stack is up — if this fails, the problem is
the provider, not the platform.

    python scripts/check_llm.py           # real call (spends tokens)
    python scripts/check_llm.py --dry-run # print configuration only
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import Settings, get_settings  # noqa: E402
from app.core.llm import LLMError, build_default_llm  # noqa: E402

PROMPT = (
    "Ответь одним абзацем на русском: чем поиск по ключевым словам отличается "
    "от поиска по смыслу? Не используй списки."
)
SYSTEM = "Ты технический писатель. Отвечай кратко и по делу."


def describe(settings: Settings) -> str:
    key = settings.llm_api_key or settings.gemini_api_key
    key_state = "есть" if key and key != "change-me" else "НЕТ"
    if settings.embedding_provider == "local":
        embeddings = f"local ({settings.local_embedding_model})"
    else:
        embeddings = f"{settings.embedding_provider} ({settings.embedding_model})"
    lines = [
        f"провайдер:        {settings.llm_provider}",
        f"адрес:            {settings.llm_base_url or '(встроенный клиент провайдера)'}",
        f"ключ:             {key_state}",
        f"модель:           {settings.llm_primary}",
        f"резервная модель: {settings.llm_fallback}",
        f"эмбеддинги:       {embeddings}",
        f"окружение:        {settings.app_env}",
    ]
    return "\n".join(lines)


async def run(settings: Settings) -> int:
    llm = build_default_llm(settings)
    started = time.perf_counter()
    first_token_at: float | None = None
    chunks: list[str] = []
    try:
        async for token in llm.stream(prompt=PROMPT, system=SYSTEM, temperature=0.2):
            if first_token_at is None:
                first_token_at = time.perf_counter()
            chunks.append(token)
    except LLMError as exc:
        print(f"\nОШИБКА: {exc}")
        return 1

    finished = time.perf_counter()
    answer = "".join(chunks).strip()
    if not answer:
        print("\nОШИБКА: провайдер вернул пустой ответ")
        return 1

    ttft_ms = ((first_token_at or finished) - started) * 1000
    total_ms = (finished - started) * 1000
    print("\n--- ответ ---")
    print(answer)
    print("\n--- метрики ---")
    print(f"TTFT:            {ttft_ms:.0f} мс")
    print(f"полное время:    {total_ms:.0f} мс")
    print(f"символов:        {len(answer)}")
    print(f"кусков потока:   {len(chunks)}")
    print(f"символов/сек:    {len(answer) / max(finished - started, 1e-6):.0f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Проверка выбранного LLM-провайдера")
    parser.add_argument("--dry-run", action="store_true", help="только показать конфигурацию")
    args = parser.parse_args()

    settings = get_settings()
    print(describe(settings))
    if args.dry_run:
        return 0
    return asyncio.run(run(settings))


if __name__ == "__main__":
    raise SystemExit(main())
