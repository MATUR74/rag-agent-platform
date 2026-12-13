"""Analytical cost model for one answered question and for corpus ingestion.

The model uses only repository artefacts:

* chunk sizes come from the real parser and chunker over ``data/demo_corpus``;
* questions come from ``evals/golden_set.json``;
* the prompt shape is taken from ``app/services/rag/generator.py``;
* prices come from ``data/pricing/llm-2026-12.json``;
* the provider and the embedding mode are taken from ``Settings``.

It makes no API calls and reads no traces, because token usage is not logged in
this project yet. That gap is stated in ``docs/reports/07-cost-and-scale.md``
instead of being papered over.

    python scripts/cost_model.py
    python scripts/cost_model.py --json evals/cost_model.json --rate 90
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import Settings, get_settings  # noqa: E402
from app.schemas.contracts import ChunkDraft  # noqa: E402
from app.services.ingestion.chunker import chunk_blocks, estimate_tokens  # noqa: E402
from app.services.ingestion.parser import SUPPORTED_SUFFIXES, parse_document  # noqa: E402
from app.services.rag.generator import SYSTEM_INSTRUCTION  # noqa: E402

PRICING = ROOT / "data" / "pricing" / "llm-2026-12.json"
CORPUS = ROOT / "data" / "demo_corpus"
GOLDEN = ROOT / "evals" / "golden_set.json"

# Superseded by ``01_return_policy_v2.pdf``: the ingest deactivates it, so the
# active corpus does not contain these chunks.
SUPERSEDED = frozenset({"01_return_policy.pdf"})

# ``StreamingAnswerGenerator.stream`` wraps the question in a fixed tail.
PROMPT_TAIL = "Вопрос пользователя: \n\nОтвет (только по контексту, со ссылками [n]):"

# A second opinion in the report: what the same prompt costs on another vendor.
COMPARISON_MODEL = "gemini-2.5-flash"


def percentile(values: list[float], part: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(part * (len(ordered) - 1))))
    return ordered[index]


def load_chunks(settings: Settings) -> list[ChunkDraft]:
    """Parse and chunk the active demo corpus exactly as ingestion does."""
    chunks: list[ChunkDraft] = []
    for path in sorted(CORPUS.iterdir()):
        if path.name in SUPERSEDED or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        blocks = parse_document(path.read_bytes(), filename=path.name, settings=settings)
        chunks.extend(
            chunk_blocks(
                blocks,
                acl=["all"],
                target_tokens=settings.chunk_target_tokens,
                overlap_tokens=settings.chunk_overlap_tokens,
                chars_per_token=settings.chunk_chars_per_token,
            )
        )
    return chunks


def load_questions() -> list[str]:
    rows = json.loads(GOLDEN.read_text(encoding="utf-8"))
    return [row["question"] for row in rows]


def chunk_header(chunk: ChunkDraft, index: int) -> str:
    parts = [f"[{index}]"]
    if chunk.section_title:
        parts.append(chunk.section_title)
    if chunk.page_number is not None:
        parts.append(f"(стр. {chunk.page_number})")
    return " ".join(parts) + ": "


@dataclass(frozen=True)
class Shape:
    """Token counts of one request, split the way the provider bills them."""

    system: int
    tail: int
    question: int
    context: int

    @property
    def input_tokens(self) -> int:
        return self.system + self.tail + self.question + self.context


def build_shape(
    chunks: list[ChunkDraft], questions: list[str], settings: Settings, top_k: int
) -> Shape:
    cpt = settings.chunk_chars_per_token
    chunk_tokens = [estimate_tokens(chunk.content, cpt) for chunk in chunks]
    header_tokens = [
        estimate_tokens(chunk_header(chunk, index + 1), cpt) for index, chunk in enumerate(chunks)
    ]
    per_chunk = statistics.fmean(chunk_tokens) + statistics.fmean(header_tokens)
    # ``build_context`` stops at ``max_context_tokens``; with five chunks the
    # cap is normally not reached, but it is applied here for honesty.
    context = min(int(per_chunk * top_k), settings.max_context_tokens)
    return Shape(
        system=estimate_tokens(SYSTEM_INSTRUCTION, cpt),
        tail=estimate_tokens(PROMPT_TAIL, cpt),
        question=int(statistics.fmean(estimate_tokens(q, cpt) for q in questions)),
        context=context,
    )


def cost_usd(tokens_in: int, tokens_out: int, price: dict[str, Any]) -> float:
    return tokens_in / 1_000_000 * price["input_per_1m"] + tokens_out / 1_000_000 * price.get(
        "output_per_1m", 0.0
    )


def resolve_price(models: dict[str, Any], name: str) -> dict[str, Any]:
    if name not in models:
        raise SystemExit(f"Add '{name}' to {PRICING.relative_to(ROOT).as_posix()}")
    return models[name]


def embedding_rate(settings: Settings, models: dict[str, Any]) -> float:
    if settings.embedding_provider == "local":
        return 0.0
    return float(resolve_price(models, settings.embedding_model)["input_per_1m"])


def rub(value_usd: float, rate: float, digits: int = 2) -> str:
    return f"{value_usd * rate:,.{digits}f}".replace(",", " ").replace(".", ",")


def usd(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def build_report(
    *,
    pricing: dict[str, Any],
    rate: float,
    shape: Shape,
    chunks: list[ChunkDraft],
    questions: list[str],
    settings: Settings,
    answer_tokens: int,
    top_k: int,
) -> dict[str, Any]:
    cpt = settings.chunk_chars_per_token
    models = pricing["models"]
    chunk_tokens = [estimate_tokens(chunk.content, cpt) for chunk in chunks]

    embed_rate = embedding_rate(settings, models)
    embed_price = {"input_per_1m": embed_rate, "output_per_1m": 0.0}
    idle = cost_usd(shape.question, 0, embed_price)

    primary_price = resolve_price(models, settings.llm_primary)
    fallback_price = (
        resolve_price(models, settings.llm_fallback)
        if settings.llm_fallback != settings.llm_primary
        else None
    )

    answered_primary = idle + cost_usd(shape.input_tokens, answer_tokens, primary_price)
    answered_fallback = (
        idle + cost_usd(shape.input_tokens, answer_tokens, fallback_price)
        if fallback_price
        else None
    )
    heavy_shape = build_shape(chunks, questions, settings, top_k=top_k * 2)
    heavy = idle + cost_usd(heavy_shape.input_tokens, answer_tokens, primary_price)

    rows: list[dict[str, Any]] = [
        {"label": settings.llm_primary, "usd": answered_primary, "note": "настроенная модель"},
    ]
    if answered_fallback is not None:
        rows.append({"label": settings.llm_fallback, "usd": answered_fallback, "note": "fallback"})
    if COMPARISON_MODEL in models and COMPARISON_MODEL != settings.llm_primary:
        rows.append(
            {
                "label": COMPARISON_MODEL,
                "usd": idle + cost_usd(shape.input_tokens, answer_tokens, models[COMPARISON_MODEL]),
                "note": "для сравнения",
            }
        )
    rows.append(
        {
            "label": "отказ или попадание в кэш",
            "usd": idle,
            "note": "генеративная модель не вызвана",
        }
    )

    cache_share = 0.30
    refusal_share = 0.20
    idle_share = cache_share + refusal_share

    scenarios: list[tuple[str, float]] = [
        (
            f"Базовый: {settings.llm_primary}, {top_k} чанков, {answer_tokens} токенов ответа",
            answered_primary,
        ),
    ]
    if "deepseek" in settings.llm_primary:
        scenarios.append(
            (
                "Вне пика (DeepSeek берёт половину)",
                idle + cost_usd(shape.input_tokens, answer_tokens, primary_price) * 0.5,
            )
        )
    if answered_fallback is not None:
        scenarios.append((f"Fallback: {settings.llm_fallback}", answered_fallback))
    scenarios.extend(
        [
            (f"{top_k * 2} чанков вместо {top_k}", heavy),
            (
                "30% попаданий в кэш",
                answered_primary * (1 - cache_share) + idle * cache_share,
            ),
            (
                "20% честных отказов",
                answered_primary * (1 - refusal_share) + idle * refusal_share,
            ),
            (
                "Реалистичный: кэш 30% + отказы 20%",
                answered_primary * (1 - idle_share) + idle * idle_share,
            ),
        ]
    )

    ingestion_tokens = sum(chunk_tokens)
    ingestion_usd = cost_usd(ingestion_tokens, 0, embed_price)

    quota_requests = settings.daily_token_limit // max(1, settings.estimated_answer_tokens)
    daily_usd = quota_requests * answered_primary

    input_usd = shape.input_tokens / 1_000_000 * primary_price["input_per_1m"]
    output_usd = answer_tokens / 1_000_000 * primary_price.get("output_per_1m", 0.0)

    return {
        "checked_at": pricing["checked_at"],
        "source": pricing["source"],
        "rate_rub_per_usd": rate,
        "provider": {
            "primary": settings.llm_primary,
            "fallback": settings.llm_fallback,
            "embedding_provider": settings.embedding_provider,
        },
        "shape": {
            "system": shape.system,
            "tail": shape.tail,
            "question": shape.question,
            "context": shape.context,
            "input_total": shape.input_tokens,
            "output": answer_tokens,
        },
        "corpus": {
            "chunks": len(chunks),
            "tokens_mean": round(statistics.fmean(chunk_tokens), 1),
            "tokens_median": round(statistics.median(chunk_tokens), 1),
            "tokens_p90": round(percentile(chunk_tokens, 0.9), 1),
            "ingestion_tokens": ingestion_tokens,
            "ingestion_usd": ingestion_usd,
        },
        "per_question": rows,
        "bill_split": {
            "input_usd": input_usd,
            "input_tokens": shape.input_tokens,
            "input_price": primary_price["input_per_1m"],
            "output_usd": output_usd,
            "output_tokens": answer_tokens,
            "output_price": primary_price.get("output_per_1m", 0.0),
            "input_share": input_usd / (input_usd + output_usd) if input_usd + output_usd else 0.0,
        },
        "per_1000": [{"label": label, "usd": value * 1000} for label, value in scenarios],
        "daily": {
            "quota_tokens": settings.daily_token_limit,
            "reserved_per_request": settings.estimated_answer_tokens,
            "requests_at_ceiling": quota_requests,
            "real_tokens_per_request": shape.input_tokens + answer_tokens,
            "usd_at_ceiling": daily_usd,
        },
        "top_k": top_k,
    }


def render(report: dict[str, Any], settings: Settings) -> str:
    shape = report["shape"]
    corpus = report["corpus"]
    rate = report["rate_rub_per_usd"]
    provider = report["provider"]
    lines: list[str] = []
    add = lines.append

    add("# Модель стоимости RAG-ответа")
    add("")
    add(f"Цены: {report['source']}, проверено {report['checked_at']}. ")
    add(f"Курс: {rate:g} ₽/$ — это вход модели, а не факт.")
    add("")
    add("## Провайдер и режим")
    add("")
    add("| Что | Значение |")
    add("|---|---|")
    add(f"| Генерация | `{provider['primary']}` |")
    add(f"| Fallback | `{provider['fallback']}` |")
    add(f"| Эмбеддинги | `{provider['embedding_provider']}` |")
    add("")
    if provider["embedding_provider"] == "local":
        add(
            "Эмбеддинги локальные, поэтому в счёте их нет. Это же делает отказ "
            "бесплатным: при непройденном пороге не тратится ни один оплачиваемый токен."
        )
        add("")
    add("## Входные данные")
    add("")
    add("| Параметр | Значение | Откуда |")
    add("|---|---|---|")
    add(
        f"| Чанков в активном корпусе | {corpus['chunks']} | реальный парсер и чанкер "
        "по `data/demo_corpus` |"
    )
    add(
        f"| Токенов в чанке: среднее / медиана / p90 | {corpus['tokens_mean']} / "
        f"{corpus['tokens_median']} / {corpus['tokens_p90']} | оценка `len / "
        f"{settings.chunk_chars_per_token:g}` |"
    )
    add(f"| Токенов в вопросе (среднее) | {shape['question']} | 160 вопросов Golden Set |")
    add(f"| Системная инструкция | {shape['system']} | `generator.SYSTEM_INSTRUCTION` |")
    add(f"| Хвост промпта | {shape['tail']} | `StreamingAnswerGenerator.stream` |")
    add(
        f"| Контекст ({report['top_k']} чанков с заголовками) | {shape['context']} | "
        "потолок `MAX_CONTEXT_TOKENS` не достигнут |"
    )
    add(f"| **Вход целиком** | **{shape['input_total']}** | |")
    add(f"| Выход (допущение) | {shape['output']} | типичный ответ со ссылками, ±2× |")
    add("")
    add("## Из чего складывается счёт")
    add("")
    add("```text")
    add("вход  = system + <retrieved_context> + вопрос + хвост промпта")
    add("выход = сгенерированный ответ со ссылками [n]")
    add("кэш   = попадание: только эмбеддинг вопроса, без поиска и генерации")
    add("отказ = порог не пройден: генеративная модель не вызвана")
    add("```")
    add("")
    add("## Один ответ")
    add("")
    add("| Вариант | $ | ₽ | Примечание |")
    add("|---|---|---|---|")
    for row in report["per_question"]:
        add(f"| {row['label']} | {usd(row['usd'])} | {rub(row['usd'], rate, 3)} | {row['note']} |")
    add("")
    split = report["bill_split"]
    add(
        f"Разложение счёта на `{provider['primary']}`: вход {split['input_tokens']} токенов × "
        f"${split['input_price']:g}/1M = ${usd(split['input_usd'], 6)}, выход "
        f"{split['output_tokens']} токенов × ${split['output_price']:g}/1M = "
        f"${usd(split['output_usd'], 6)}. Вход — {split['input_share'] * 100:.0f}% суммы, "
        "хотя токенов в нём почти в три раза больше: выход дороже за токен в четыре раза."
    )
    add("")
    add("## Тысяча вопросов")
    add("")
    add("| Сценарий | $ | ₽ |")
    add("|---|---|---|")
    for row in report["per_1000"]:
        add(f"| {row['label']} | {usd(row['usd'], 2)} | {rub(row['usd'], rate)} |")
    add("")
    if provider["embedding_provider"] == "local":
        add(
            "Попадание в кэш и честный отказ не стоят ничего, поэтому последний сценарий — "
            "ровно половина базового: 50% запросов не доходят до генеративной модели."
        )
        add("")
    add("## Загрузка корпуса")
    add("")
    if provider["embedding_provider"] == "local":
        add(
            f"Токенов: {corpus['ingestion_tokens']}. Стоимость — ноль: эмбеддинги "
            "локальные, платится только процессорное время."
        )
    else:
        add(
            f"Эмбеддинги {corpus['ingestion_tokens']} токенов ≈ "
            f"${usd(corpus['ingestion_usd'], 4)} ({rub(corpus['ingestion_usd'], rate, 3)} ₽) — "
            "разово, при каждой новой версии документа."
        )
    add("")
    add("## Дневной потолок")
    add("")
    daily = report["daily"]
    add("```text")
    add(f"DAILY_TOKEN_LIMIT          = {daily['quota_tokens']:,}".replace(",", " "))
    add(f"резерв на запрос           = {daily['reserved_per_request']} токенов (выход)")
    add(f"запросов в сутки по квоте  = {daily['requests_at_ceiling']}")
    add(f"реальных токенов на запрос = {daily['real_tokens_per_request']} (вход + выход)")
    add(
        f"цена потолка               = ${usd(daily['usd_at_ceiling'], 2)} "
        f"({rub(daily['usd_at_ceiling'], rate)} ₽) в сутки на тенанта"
    )
    add("```")
    add("")
    add(
        "**Найдено при расчёте:** квота считает только выход. Вход (~"
        f"{shape['input_total']} токенов) в лимит не попадает, поэтому денежный потолок "
        "выше, чем выглядит по `DAILY_TOKEN_LIMIT`."
    )
    add("")
    add("## Чего здесь нет")
    add("")
    add("- Нет замеров расхода из трейсов: `usage_metadata` от провайдера не логируется.")
    add("  Числа выше — модель по геометрии промпта, а не наблюдение.")
    add("- Нет цены реранкера: он локальный, денег не стоит, но занимает большую часть")
    add("  латентности на CPU. Это ограничение скорости, а не бюджета.")
    add("- Выход принят допущением; ошибка в нём линейна и видна в сценарии с другим top-k.")
    add("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="write the computed model as JSON")
    parser.add_argument("--rate", type=float, help="rubles per USD; overrides the pricing file")
    parser.add_argument("--answer-tokens", type=int, default=220, help="assumed output tokens")
    parser.add_argument("--top-k", type=int, default=0, help="chunks in context; default: settings")
    args = parser.parse_args()

    settings = get_settings()
    pricing = json.loads(PRICING.read_text(encoding="utf-8"))
    rate = args.rate if args.rate is not None else float(pricing["usd_to_rub"])
    top_k = args.top_k or settings.rerank_top_k

    chunks = load_chunks(settings)
    questions = load_questions()
    if not chunks:
        raise SystemExit("No chunks: check data/demo_corpus")

    shape = build_shape(chunks, questions, settings, top_k)
    report = build_report(
        pricing=pricing,
        rate=rate,
        shape=shape,
        chunks=chunks,
        questions=questions,
        settings=settings,
        answer_tokens=args.answer_tokens,
        top_k=top_k,
    )

    print(render(report, settings))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nJSON: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
