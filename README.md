**English** | [Русский](README_RU.md)

# RAG + AI-Agent Platform

[![tests](https://github.com/MATUR74/rag-agent-platform/actions/workflows/tests.yml/badge.svg)](https://github.com/MATUR74/rag-agent-platform/actions/workflows/tests.yml)

A corporate **RAG + AI agent** platform: multi-tenancy and ACL, document
ingestion, hybrid retrieval, answers with citations, PII masking, human-in-the-loop
for risky operations, and end-to-end tracing.

[Evidence page](https://matur74.github.io/rag-agent-platform/) — the measured
numbers, the architecture on one page, and the failures that are still open.

## Status

| Stage | Status |
|--------|--------|
| 0. Bootstrap & Auth | ✅ |
| 1. DB & Infra | ✅ |
| 2. Ingestion | ✅ |
| 3. RAG /ask | ✅ |
| 4. Agent / HITL | ✅ |
| 5. LLMOps & QA | ✅ |
| 6. Security audit | ✅ 2 HIGH fixed, 3 risks accepted |

Reports: [`docs/reports/01-platform-and-auth.md`](docs/reports/01-platform-and-auth.md),
[`docs/reports/02-ingestion.md`](docs/reports/02-ingestion.md),
[`docs/reports/03-rag-ask.md`](docs/reports/03-rag-ask.md),
[`docs/reports/04-agent-and-hitl.md`](docs/reports/04-agent-and-hitl.md),
[`docs/reports/05-llmops-and-evals.md`](docs/reports/05-llmops-and-evals.md),
[`docs/reports/07-cost-and-scale.md`](docs/reports/07-cost-and-scale.md).

## How this was built

The requirements, data schema, API contracts, acceptance criteria and security rules are mine.
The code was written with an AI coding agent under my direction: I read each module and accepted
the result. The tests were generated with the code and then reviewed by me — I treat the suite as
an argument to check, not as proof.

## Demo stand: Vektor-Snab

The repository includes a reproducible demo for a fictional wholesale equipment
company: 12 documents, `support` / `sales` / `finance` roles, 25 labelled
questions and a second version of the return policy.

Acceptance result: **25/25** — 9 facts, 5 traps, 4 unanswerable questions,
4 ACL checks, 3 version checks; **0 leaks** of forbidden documents.
See [`evals/demo_report.md`](evals/demo_report.md) and
[`evals/demo_questions.jsonl`](evals/demo_questions.jsonl).

### What an answer looks like

Real response from the running stand, `support` role (the model answers only
from retrieved chunks and cites them):

> Подписанные договоры хранятся в системе электронного документооборота не
> менее пяти лет; оригиналы — в юридическом отделе [1].

Citation: «Договорной регламент», page 1.

The same endpoint on a question the corpus does not cover — no model call, no
citations, a fixed refusal:

> В базе знаний нет информации по этому вопросу

![OpenAPI](docs/screenshots/api-docs.png)

The same stand exposes OpenAPI 3.1: `/ask`, `/agent`, `/documents` behind JWT,
health checks separate from liveness. Screenshot taken from `/docs`.

```powershell
python scripts/build_demo_corpus.py
python scripts/load_demo_corpus.py --reset
python scripts/run_demo_eval.py --phase before
python scripts/load_demo_corpus.py --v2
python scripts/run_demo_eval.py --phase after
```

The demo uses local embeddings and an ONNX reranker, so it needs no external
embedding provider. Generation goes through the OpenAI-compatible adapter; any
`chat/completions` provider works and the key stays in `.env`.

Repository checks: `ruff check` clean, `mypy app` 58 files, full local `pytest`
**253 passed, 1 skipped**. CI runs lint, types and 204 unit/security tests;
integration tests that need PostgreSQL and Redis run locally.

## Quick start (Docker)

Requirements: Python 3.12, Docker Desktop, free ports `8000`, `5432`, `6379`
and `9000`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[all]"
```

`all` includes the heavy ML dependencies. For a lighter set:
`pip install -e ".[dev,local-embeddings,agent,observability]"` plus
`pip install pymupdf python-docx` for PDF/DOCX parsing.

Run everything from the repository root: `docker compose` looks for
`docker-compose.yml`, `alembic` for `alembic.ini`, and `scripts/run_dev.py`
uses relative paths.

```powershell
Copy-Item .env.example .env      # only if .env does not exist yet
docker compose up -d db redis s3
python -m alembic upgrade head
python scripts/run_dev.py
```

`.env` is your local copy and is ignored by Git; `.env.example` is the template.
Do not overwrite an existing `.env`.

`scripts/run_dev.py` uses the Selector event loop on Windows: this is required
for `psycopg` and the LangGraph Postgres checkpointer locally. Plain
`python -m uvicorn app.main:app` also starts, but on Windows it falls back to
`MemorySaver`, so HITL state does not survive a restart.

Local S3 is LocalStack (MinIO no longer publishes images on Docker Hub). The code
works with any S3: in production, change `S3_ENDPOINT`. The host port stays
`9000` so the configuration does not change.

Health checks:

```powershell
curl.exe http://127.0.0.1:8000/healthz
curl.exe http://127.0.0.1:8000/readyz
```

`/readyz` returns `503` until PostgreSQL and Redis are up.

### Restart

| Command | What it does | Data |
|---------|--------------|------|
| `Ctrl+C` in the app window | stops the API | kept |
| `docker compose stop` | stops containers | kept in volumes |
| `docker compose down` | removes containers | kept in volumes |
| `docker compose down -v` | removes containers and volumes | **erased** |

After a reboot, repeat:

```powershell
docker compose up -d db redis s3
python -m alembic upgrade head
python scripts/run_dev.py
```

`alembic upgrade head` is idempotent. Documents, the queue and agent state live
in volumes and survive a restart.

### Dev token (development only)

The endpoint works only when `APP_ENV=dev` (or `test`) and `DEV_AUTH_KEY` is set
in `.env`. It is disabled in production.

`tenant_id` and `user_id` must exist in the database: `documents.tenant_id`
references `tenants.id`. Read the real IDs:

```powershell
docker compose exec -T db psql -U rag_owner -d rag -c "select t.id as tenant_id, u.id as user_id, u.email from tenants t join users u on u.tenant_id = t.id;"
```

Issue a token:

```powershell
$body = @{
    tenant_id = "<tenant_id>"
    user_id   = "<user_id>"
    roles     = @("support")
} | ConvertTo-Json

$resp = Invoke-RestMethod -Method Post `
    -Uri http://127.0.0.1:8000/api/v1/auth/dev-token `
    -Headers @{ "X-Dev-Auth-Key" = "dev-only-key-change-me" } `
    -ContentType "application/json" `
    -Body $body
```

## Upload and workers

Upload a document:

```powershell
curl.exe -s -w " HTTP %{http_code}" -X POST http://127.0.0.1:8000/api/v1/documents `
  -H "Authorization: Bearer $token" `
  -F "file=@$env:TEMP\policy.txt" `
  -F "acl=all" -F "acl=support"
```

`202` means accepted and queued, not processed. The worker does ingestion:

```powershell
python -m app.workers.ingestion_worker
```

## What full retrieval needs

| Component | Requirement | Without it |
|-----------|-------------|------------|
| Embeddings | `EMBEDDING_PROVIDER=local` + `pip install -e ".[local-embeddings]"`, or `EMBEDDING_PROVIDER=gemini` + `GEMINI_API_KEY` | the document stays `queued`; the worker reaches the DLQ after 3 attempts |
| Generation | `LLM_PROVIDER=openai_compatible` + `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_PRIMARY`, or `LLM_PROVIDER=gemini` + `GEMINI_API_KEY` | `/ask` cannot generate an answer |
| Reranker | `pip install -e ".[local-embeddings]"` + `RERANKER_PROVIDER=onnx`; `BAAI/bge-reranker-v2-m3` (~2 GB) is downloaded on first use | `/ask` cannot apply the honesty threshold |
| Traces | `pip install -e ".[observability]"` + `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | the system works, spans are no-ops |

Providers are abstracted: Gemini is the default, `openai_compatible` covers
DeepSeek and other compatible APIs. Keys are read only from `.env`.

Check tracing:

```powershell
python scripts/check_langfuse.py
```

The script sends two spans and prints a trace URL. For Langfuse Cloud use
`LANGFUSE_HOST=https://cloud.langfuse.com` (EU) or
`https://us.cloud.langfuse.com` (US); for self-hosted, use your server address.
SDK: `pip install -e ".[observability]"`.

One question is one trace. The root span `rag.answer` carries the total duration
and the outcome: `grounded`, `refused`, chunk count and the best reranker score.
Children are `rag.embed`, `rag.search`, `rag.rerank` and `rag.generate`. When the
honesty threshold fires, `rag.generate` is absent and the root says
`refused=true`, so it is obvious that the model was not called.

## What is guaranteed

- `tenant_id`, `user_id` and `roles` come only from a signed JWT.
- RLS `ENABLE + FORCE` on every multi-tenant table; the app runs as `rag_app`,
  not as the owner.
- ACL and `is_active` are filtered **before** vector distance and `ts_rank_cd`.
- `chunks` is hash-partitioned by `tenant_id` (ADR-0016): each bucket has its own
  HNSW graph, so a search never walks other tenants' rows. Measured before/after
  in `docs/reports/07-cost-and-scale.md`.
- A new document version is activated as a whole (blue/green); old chunks are
  disabled in the same transaction.
- `audit_logs` is append-only at the database level.
- Money uses `Decimal`; refunds and tickets are idempotent per tenant.
- Upload validates size, extension, signature and ACL before writing; the S3 key
  is built from UUIDs and the filename is sanitised.
- Redelivery does not duplicate chunks; repeated text does not spend embeddings
  again (SHA-256 dedupe).
- A broken document goes to the DLQ after 3 attempts; stuck messages are
  reclaimed with `XAUTOCLAIM`.
- `/ask`: the honesty threshold is based on reranker probability; below it, a
  fixed refusal is returned **without calling the LLM**. The value is measured by
  `scripts/calibrate_reranker.py` (`0.05` for the ONNX model, not the `0.35`
  constant from an earlier spec — see ADR-0010). The cache is isolated by
  `tenant_id`, `acl_hash` and `kb_version`.
- PII (phones, cards, email) is masked before the LLM call and restored in the
  stream; answers with PII are not cached. The replacement map is Fernet-encrypted
  in both `/ask` and `/agent`; without a secret, no masker is created.
- The agent runs read-only tools itself; refunds and tickets require `interrupt()`
  and human approval. The PII map is encrypted and stored in Redis.
- A repeated `approve` does not create a second refund: the idempotency key is
  derived from `thread_id` and the arguments.
- Someone else's `thread_id` returns `403`; `recursion_limit=8` bounds loops.
- The LangGraph checkpointer runs under a runtime role: tables are created by the
  owner and privileges are granted explicitly; the app never uses a superuser.
- The parser limits PDF pages, DOCX uncompressed size and extracted text; parsing
  and chunking run in a worker thread so the event loop is not blocked.
- Rate limit and daily quota are separate; the quota uses atomic reserve/settle,
  so a check-then-charge race is impossible.
- LLM calls use retry/backoff/jitter, a fallback model and a circuit breaker;
  every degradation is logged.
- Langfuse traces are fail-open and contain no document content or PII.
- A 160-question Golden Set is measured on the demo stand: 157/160, 0 leaks.
  The release gate is still a dashboard, because 3 misses are known and one of
  them (`u15`) is a threshold limitation, not a regression.
- `X-Trace-ID` on every request and in JSON logs.
- One error format: `{"error":{"code","message","trace_id","details"}}`.

## Structure

```text
app/
  api/            HTTP routing, JWT dependencies, document upload
  core/           config, security, logging, middleware, Redis
  db/             models, sessions, repositories
  schemas/        contracts.py — the single source of DTOs
  services/       RAG, ingestion, agent, quota, PII
  workers/        Redis Streams consumer, retry/DLQ
alembic/          migrations
docker/           Postgres init scripts
scripts/          dev runner, demo loader, evaluation, calibration
docs/             ADRs, reports and plain-language explanations
tests/            unit + integration
```

## Diagrams

Two one-page A4 diagrams (vector PDF, printable and zoomable; the drawings are in
Russian, the code and reports are in English):

- [`docs/diagrams/RAG_Platform_Technical.pdf`](docs/diagrams/RAG_Platform_Technical.pdf)
  — technical architecture: document path, question path, agent, storage.
- [`docs/diagrams/RAG_Platform_Plain.pdf`](docs/diagrams/RAG_Platform_Plain.pdf)
  — the same system in plain language.

One A3 landscape page answers a different question — where a path leads and who
owns the outcome:

- [`docs/diagrams/RAG_Platform_Flow.pdf`](docs/diagrams/RAG_Platform_Flow.pdf) —
  inputs, five steps, six outcomes, responsibilities and failure scenarios;
- [`flow.html`](docs/diagrams/flow.html) / [`flow-en.html`](docs/diagrams/flow-en.html) —
  the same page as HTML with a RU/EN switch.

<a href="docs/diagrams/RAG_Platform_Technical.pdf"><img src="docs/diagrams/preview_technical.png" width="620" alt="Technical architecture"></a>
<a href="docs/diagrams/RAG_Platform_Plain.pdf"><img src="docs/diagrams/preview_plain.png" width="620" alt="Plain-language architecture"></a>

Diagram sources are HTML files next to the PDFs; edit and reprint with
`msedge --headless --print-to-pdf`.

## Tests

```powershell
python -m ruff check .
python -m ruff format --check .
python -m mypy app
python -m pytest
```

- Integration tests start PostgreSQL 16 + pgvector through `pgserver`.
- Ingestion and `/ask` tests use real Redis; without it they are skipped.
- The live S3 roundtrip is enabled with
  `$env:S3_INTEGRATION='1'; python -m pytest tests/integration/test_storage_s3.py`.

CI runs lint, types and the unit/security suite on every push; integration tests
that need PostgreSQL and Redis run locally.

### Golden Set

160 labelled questions over the demo corpus check retrieval, ACL and the honesty
threshold without calling the generative model:

```powershell
python scripts/build_golden_set.py
python scripts/run_golden_eval.py
```

Composition and definitions: [`docs/GOLDEN_SET.md`](docs/GOLDEN_SET.md).
Results: [`evals/golden_report.md`](evals/golden_report.md).

Full run on the demo stand: **157/160** — 119/120 facts, 7/8 traps,
14/15 unanswerable, 12/12 ACL, 5/5 version; **0 leaks**. The expected document
was in the top-5 for all 140 answerable questions, the expected fragment text for
all 140. Median retrieval+rerank 12.2 s, p95 15.5 s on CPU.

The three misses are documented, not hidden: one borderline reranker score on an
answerable question (`sf09`, 0.0323, just below the 0.05 threshold), one clear
rerank miss (`t04`, 0.0132 — the right document was found but scored near zero)
and one false answer the threshold cannot separate (`u15`, 0.2722 — see ADR-0010).

## Documentation

- [`docs/adr/`](docs/adr/) — why the key decisions were made.
- [`docs/GOLDEN_SET.md`](docs/GOLDEN_SET.md) — composition, results and how to
  run the 160-question Golden Set.
- [`docs/reports/01-platform-and-auth.md`](docs/reports/01-platform-and-auth.md) — stages 0–1.
- [`docs/reports/02-ingestion.md`](docs/reports/02-ingestion.md) — ingestion.
- [`docs/reports/03-rag-ask.md`](docs/reports/03-rag-ask.md) — RAG `/ask`.
- [`docs/reports/04-agent-and-hitl.md`](docs/reports/04-agent-and-hitl.md) — agent and HITL.
- [`docs/reports/05-llmops-and-evals.md`](docs/reports/05-llmops-and-evals.md) — LLMOps/QA.
- [`docs/reports/06-security-review.md`](docs/reports/06-security-review.md) — self-audit against
  the auditor checklist.
- [`docs/reports/07-cost-and-scale.md`](docs/reports/07-cost-and-scale.md) — cost of one
  answer and a 100k-chunk retrieval probe with recall.
- [`docs/reports/audit-brief.md`](docs/reports/audit-brief.md) — independent audit brief for
  stages 0–5.
- [`docs/reports/audit-report.md`](docs/reports/audit-report.md) — independent audit
  report (2 HIGH, 4 MEDIUM, 1 LOW).
- [`docs/reports/audit-fixes.md`](docs/reports/audit-fixes.md) — what
  was fixed, how it was verified, and which risks were accepted.

## License

MIT. See [`LICENSE`](LICENSE).

Security issues: see [`SECURITY.md`](SECURITY.md).
