"""HNSW scale probe: latency and recall of the filtered retrieval query.

The probe rebuilds the vector branch of ``ChunkRepository.hybrid_search`` on a
synthetic corpus of 10k / 50k / 100k chunks:

* the same ``WHERE tenant_id = ... AND acl && ... AND is_active = TRUE`` before
  the distance operator;
* the same partial HNSW index (``m=16, ef_construction=64, vector_cosine_ops``)
  and the same ``hnsw.ef_search``;
* recall is measured against the exact answer (sequential scan) on the same
  filtered set, so the number shows what the index loses, not how fast the
  machine is.

Vectors are clustered by default (500 centroids plus noise), because a uniform
random corpus is a hostile control where the exact answer is not reachable at
all: ``--vectors uniform`` reproduces that and is kept as a negative control.

    python scripts/scale_probe.py
    python scripts/scale_probe.py --sizes 10000,50000 --queries 10 --keep
    python scripts/scale_probe.py --vectors uniform --sizes 100000
    python scripts/scale_probe.py --partitions 32 --sizes 100000
    python scripts/scale_probe.py --json evals/scale_probe.json

The table lives next to the real one (``scale_probe_chunks``) and is dropped at
the end unless ``--keep`` is passed.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.db.repositories.chunk_repo import _vector_literal  # noqa: E402

TABLE = "scale_probe_chunks"
CENTERS = "scale_probe_centers"
EMBED_DIM = 768
TENANTS = 20
ACTIVE_SHARE = 0.9
LIMIT_K = 20
# Leaf nodes of an EXPLAIN plan that mean "this is where the rows come from".
RECOGNISED_NODES = frozenset(
    {"Seq Scan", "Index Scan", "Index Only Scan", "Bitmap Heap Scan", "Bitmap Index Scan"}
)
# Clustered corpus: real embeddings of one domain sit in tight groups, and a
# uniform random corpus is a hostile special case where the exact answer cannot
# be found at all (see ``--vectors uniform`` and the report).
CLUSTERS = 500
NOISE = 0.15

# The synthetic generator keys tenants by ``md5(index)`` with
# ``index = mod(g, tenants)``, so tenant N exists whenever ``tenants > N``.
# Which tenant is queried matters: with hash partitioning two tenants may share
# a bucket, so the probe can measure an isolated tenant and a colliding one.
TENANT_ID = uuid.UUID(hashlib.md5(b"0").hexdigest())

DDL = f"""
CREATE TABLE {TABLE} (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id uuid NOT NULL,
    is_active boolean NOT NULL DEFAULT FALSE,
    content text NOT NULL,
    acl text[] NOT NULL,
    embedding vector({EMBED_DIM}) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('russian', content)) STORED
)
"""

# Hash partitioning by tenant: a tenant's rows land in one bucket, so the query
# prunes to one partition and its HNSW graph contains no foreign tenants. The
# primary key must include the partition key, as PostgreSQL requires.
PARTITIONED_DDL = f"""
CREATE TABLE {TABLE} (
    id uuid NOT NULL DEFAULT gen_random_uuid(),
    tenant_id uuid NOT NULL,
    is_active boolean NOT NULL DEFAULT FALSE,
    content text NOT NULL,
    acl text[] NOT NULL,
    embedding vector({EMBED_DIM}) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('russian', content)) STORED,
    PRIMARY KEY (tenant_id, id)
) PARTITION BY HASH (tenant_id)
"""


def partition_statements(partitions: int) -> list[str]:
    return [
        f"CREATE TABLE {TABLE}_p{index:02d} PARTITION OF {TABLE} "
        f"FOR VALUES WITH (MODULUS {partitions}, REMAINDER {index})"
        for index in range(partitions)
    ]


# Mirrors idx_chunks_emb / idx_chunks_acl / idx_chunks_tsv from migration 0001.
INDEXES = [
    f"""
    CREATE INDEX probe_idx_emb ON {TABLE}
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE is_active = TRUE
    """,
    f"""
    CREATE INDEX probe_idx_acl ON {TABLE} (tenant_id) INCLUDE (acl)
    WHERE is_active = TRUE
    """,
    f"""
    CREATE INDEX probe_idx_tsv ON {TABLE} USING gin (tsv)
    WHERE is_active = TRUE
    """,
]

# Same predicate order as ChunkRepository.hybrid_search: filters go before the
# distance operator, so the index is used on an already narrowed set.
SEARCH_SQL = f"""
SELECT id
FROM {TABLE}
WHERE tenant_id = CAST(:tid AS uuid)
  AND acl && CAST(:roles AS text[])
  AND is_active = TRUE
ORDER BY embedding <=> CAST(:emb AS vector)
LIMIT :k
"""

COUNT_SQL = f"""
SELECT count(*)
FROM {TABLE}
WHERE tenant_id = CAST(:tid AS uuid)
  AND acl && CAST(:roles AS text[])
  AND is_active = TRUE
"""

# ``mod()`` instead of ``%``: the text() construct keeps the SQL verbatim and a
# literal percent sign is too easy to get wrong across drivers.
INSERT_CLUSTERED = f"""
INSERT INTO {TABLE} (tenant_id, is_active, content, acl, embedding)
SELECT
    md5(mod(g, :tenants)::text)::uuid,
    random() < :active_share,
    'Пункт ' || g || ': сроки возврата, скидки и условия раздела ' || mod(g, 97),
    CASE WHEN mod(g, 7) = 0
         THEN ARRAY['all','finance']
         ELSE ARRAY['all','support']
    END,
    array_agg((ct.center[s] + :noise * (random() * 2 - 1))::real)::vector
FROM generate_series(CAST(:start AS int), CAST(:stop AS int)) AS g
JOIN {CENTERS} ct ON ct.id = mod(g, :clusters)
CROSS JOIN generate_series(1, {EMBED_DIM}) AS s
GROUP BY g
"""

INSERT_UNIFORM = f"""
INSERT INTO {TABLE} (tenant_id, is_active, content, acl, embedding)
SELECT
    md5(mod(g, :tenants)::text)::uuid,
    random() < :active_share,
    'Пункт ' || g || ': сроки возврата, скидки и условия раздела ' || mod(g, 97),
    CASE WHEN mod(g, 7) = 0
         THEN ARRAY['all','finance']
         ELSE ARRAY['all','support']
    END,
    array_agg((random() * 2 - 1)::real)::vector
FROM generate_series(CAST(:start AS int), CAST(:stop AS int)) AS g
CROSS JOIN generate_series(1, {EMBED_DIM}) AS s
GROUP BY g
"""

CENTERS_DDL = f"""
CREATE UNLOGGED TABLE {CENTERS} (id int PRIMARY KEY, center real[] NOT NULL)
"""

# ``real[]`` and not ``vector``: slicing a float array is cheap, while casting a
# 768-dimension vector to an array on every joined row made the insert ~20x slower.
CENTERS_SQL = f"""
INSERT INTO {CENTERS} (id, center)
SELECT c, array_agg((random() * 2 - 1)::real)
FROM generate_series(0, :clusters - 1) AS c
CROSS JOIN generate_series(1, {EMBED_DIM}) AS s
GROUP BY c
"""


@dataclass
class Case:
    label: str
    roles: list[str]
    ef_search: int
    iterative: bool = False


@dataclass
class Measurement:
    chunks: int
    case: str
    ef_search: int
    filtered_rows: int
    p50_ms: float
    p95_ms: float
    recall_mean: float
    recall_min: float
    plan: str
    exact_p50_ms: float = 0.0
    exact_p95_ms: float = 0.0
    iterative: bool = False
    vectors: str = ""
    partitions: int = 0
    query_tenant: int = 0
    query_source: str = "center"
    returned_mean: float = 0.0
    returned_min: int = 0


def percentile(values: list[float], part: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(part * (len(ordered) - 1))))
    return ordered[index]


def fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def query_vector(rng: np.random.Generator, centers: np.ndarray | None = None) -> list[float]:
    if centers is None:
        return rng.normal(size=EMBED_DIM).astype(np.float32).tolist()
    center = centers[rng.integers(len(centers))]
    return (center + NOISE * rng.normal(size=EMBED_DIM)).astype(np.float32).tolist()


async def prepare(session: AsyncSession, *, clustered: bool, partitions: int = 0) -> None:
    await session.execute(text(f"DROP TABLE IF EXISTS {TABLE}"))
    if partitions:
        await session.execute(text(PARTITIONED_DDL))
        for statement in partition_statements(partitions):
            await session.execute(text(statement))
    else:
        await session.execute(text(DDL))
    if clustered:
        await session.execute(text(f"DROP TABLE IF EXISTS {CENTERS}"))
        await session.execute(text(CENTERS_DDL))
    await session.commit()


async def build_centers(session: AsyncSession, *, clusters: int) -> None:
    await session.execute(text(CENTERS_SQL), {"clusters": clusters})
    await session.commit()


async def load_centers(factory: async_sessionmaker[AsyncSession]) -> np.ndarray:
    async with factory() as session:
        rows = (
            await session.execute(
                text(f"SELECT id, array_to_string(center, ',') FROM {CENTERS} ORDER BY id")
            )
        ).all()
    # pgvector comes back as text through asyncpg: ``[0.1,-0.2,...]``.
    centers = [np.fromstring(row[1], sep=",", dtype=np.float32) for row in rows]
    return np.vstack(centers)


async def load_query_vectors(
    factory: async_sessionmaker[AsyncSession], count: int
) -> list[list[float]]:
    """Real corpus rows as queries: the standard ANN benchmark.

    A user's question is not a chunk, but this control separates index quality
    from the synthetic "centroid plus noise" query, whose true neighbours are
    often near-ties.
    """
    async with factory() as session:
        rows = (
            await session.execute(
                text(
                    f"SELECT embedding::text FROM {TABLE} "
                    "WHERE tenant_id = CAST(:tid AS uuid) AND is_active = TRUE "
                    "ORDER BY random() LIMIT :n"
                ),
                {"tid": str(TENANT_ID), "n": count},
            )
        ).scalars().all()
    return [
        [float(value) for value in row.strip("[]").split(",")]
        for row in rows
    ]


async def fill(
    session: AsyncSession,
    *,
    start: int,
    stop: int,
    batch: int,
    tenants: int,
    clustered: bool,
    clusters: int = CLUSTERS,
) -> None:
    statement = INSERT_CLUSTERED if clustered else INSERT_UNIFORM
    cursor = start
    while cursor <= stop:
        chunk_end = min(cursor + batch - 1, stop)
        await session.execute(
            text(statement),
            {
                "start": cursor,
                "stop": chunk_end,
                "tenants": tenants,
                "active_share": ACTIVE_SHARE,
                "clusters": clusters,
                "noise": NOISE,
            },
        )
        await session.commit()
        cursor = chunk_end + 1


async def drop_indexes(session: AsyncSession) -> None:
    for name in ("probe_idx_emb", "probe_idx_acl", "probe_idx_tsv"):
        await session.execute(text(f"DROP INDEX IF EXISTS {name}"))
    await session.commit()


async def build_indexes(session: AsyncSession) -> None:
    # Indexes are global names, and each size step rebuilds them on more rows.
    await drop_indexes(session)
    # The default 64 MB maintenance_work_mem forces a disk-based HNSW build and
    # several passes over the table. This is a per-session setting, so it does
    # not change the container configuration.
    #
    # Parallel build is off on purpose: the compose service keeps the default
    # 64 MB ``/dev/shm``, and a parallel HNSW build fails with
    # ``could not resize shared memory segment`` before it can finish.
    await session.execute(text("SET maintenance_work_mem = '512MB'"))
    await session.execute(text("SET max_parallel_maintenance_workers = 0"))
    for statement in INDEXES:
        started = time.perf_counter()
        await session.execute(text(statement))
        await session.commit()
        print(f"  index built in {time.perf_counter() - started:.1f}s", flush=True)
    await session.execute(text(f"ANALYZE {TABLE}"))
    await session.commit()


async def plan_of(
    factory: async_sessionmaker[AsyncSession],
    params: dict[str, Any],
    *,
    ef_search: int,
    iterative: bool,
) -> str:
    """Name the plan that actually runs for this case.

    Reading the plan once at the default ``ef_search`` is misleading: at 200 the
    planner abandons HNSW for a bitmap scan on the tenant index, and the recall
    "improvement" is the exact answer, not a better graph search.
    """
    async with factory() as session:
        async with session.begin():
            await session.execute(text(f"SET LOCAL hnsw.ef_search = {ef_search}"))
            if iterative:
                await session.execute(text("SET LOCAL hnsw.iterative_scan = 'relaxed_order'"))
            result = await session.execute(
                text(f"EXPLAIN (FORMAT JSON) {SEARCH_SQL}"), {**params, "k": LIMIT_K}
            )
            payload = result.scalar()
    plan = payload[0]["Plan"] if isinstance(payload, list) else payload
    node = plan
    while True:
        if node.get("Node Type") in RECOGNISED_NODES:
            break
        children = node.get("Plans") or []
        if not children:
            break
        node = children[0]
    label = str(node.get("Node Type"))
    index_name = node.get("Index Name")
    return f"{label} {index_name}".strip() if index_name else label


async def run_query(
    factory: async_sessionmaker[AsyncSession],
    *,
    params: dict[str, Any],
    ef_search: int,
    exact: bool,
    iterative: bool = False,
) -> tuple[list[str], float]:
    async with factory() as session:
        async with session.begin():
            if exact:
                # The exact answer must come from the heap, not from HNSW.
                await session.execute(text("SET LOCAL enable_indexscan = off"))
                await session.execute(text("SET LOCAL enable_bitmapscan = off"))
            else:
                await session.execute(text(f"SET LOCAL hnsw.ef_search = {ef_search}"))
                if iterative:
                    # pgvector 0.8 keeps scanning the graph after the filter
                    # rejects a candidate, instead of returning an empty page.
                    await session.execute(text("SET LOCAL hnsw.iterative_scan = 'relaxed_order'"))
            started = time.perf_counter()
            rows = (
                (await session.execute(text(SEARCH_SQL), {**params, "k": LIMIT_K})).scalars().all()
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
    return [str(row) for row in rows], elapsed_ms


async def measure(
    factory: async_sessionmaker[AsyncSession],
    *,
    chunks: int,
    case: Case,
    vectors: list[list[float]],
) -> Measurement:
    params_base = {"tid": str(TENANT_ID), "roles": case.roles}
    async with factory() as session:
        filtered = (await session.execute(text(COUNT_SQL), params_base)).scalar_one()

    plan = await plan_of(
        factory,
        {**params_base, "emb": _vector_literal(vectors[0])},
        ef_search=case.ef_search,
        iterative=case.iterative,
    )

    latencies: list[float] = []
    exact_latencies: list[float] = []
    recalls: list[float] = []
    returned: list[int] = []
    for vector in vectors:
        params = {**params_base, "emb": _vector_literal(vector)}
        ann, elapsed = await run_query(
            factory,
            params=params,
            ef_search=case.ef_search,
            exact=False,
            iterative=case.iterative,
        )
        latencies.append(elapsed)
        returned.append(len(ann))
        exact_ids, exact_elapsed = await run_query(
            factory, params=params, ef_search=case.ef_search, exact=True
        )
        exact_latencies.append(exact_elapsed)
        recalls.append(1.0 if not exact_ids else len(set(ann) & set(exact_ids)) / len(exact_ids))

    return Measurement(
        chunks=chunks,
        case=case.label,
        ef_search=case.ef_search,
        filtered_rows=int(filtered),
        p50_ms=round(statistics.median(latencies), 1),
        p95_ms=round(percentile(latencies, 0.95), 1),
        exact_p50_ms=round(statistics.median(exact_latencies), 1),
        exact_p95_ms=round(percentile(exact_latencies, 0.95), 1),
        returned_mean=round(statistics.fmean(returned), 2),
        returned_min=min(returned),
        recall_mean=round(statistics.fmean(recalls), 3),
        recall_min=round(min(recalls), 3),
        plan=plan,
        iterative=case.iterative,
    )


def render(
    rows: list[Measurement],
    *,
    tenants: int,
    queries: int,
    vectors: str,
    partitions: int = 0,
    clusters: int = CLUSTERS,
) -> str:
    corpus = (
        f"{clusters} центроидов + шум {NOISE}"
        if vectors == "cluster"
        else "равномерные независимые"
    )
    layout = (
        f"Таблица HASH-партиционирована по `tenant_id` на {partitions} buckets: "
        "запрос обрезает её до одной партиции."
        if partitions
        else "Одна таблица и один HNSW-граф на всех тенантов."
    )
    lines = [
        "# Замер HNSW на синтетическом корпусе",
        "",
        f"Тенантов: {tenants}. Запросов на точку: {queries}. Векторы: {EMBED_DIM} измерений, "
        f"{corpus}. Запрошенный тенант: {rows[0].query_tenant if rows else 0}. "
        "Запросы: "
        + (
            "реальные строки корпуса. "
            if rows and rows[0].query_source == "corpus"
            else "центроид + шум. "
        )
        + f"{layout} "
        "Индекс: m=16, ef_construction=64, частичный "
        "(`is_active = TRUE`).",
        "",
        "| Чанков | Выборка | ef_search | Строк под фильтром | Строк в ответе | p50, мс | "
        "p95, мс | точный p50, мс | recall@20 | min recall | План |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {fmt_int(row.chunks)} | {row.case} | {row.ef_search} | "
            f"{fmt_int(row.filtered_rows)} | {row.returned_mean} | {row.p50_ms} | "
            f"{row.p95_ms} | {row.exact_p50_ms} | {row.recall_mean} | {row.recall_min} | "
            f"{row.plan} |"
        )
    lines.append("")
    return "\n".join(lines)


def dump(path: Path, rows: list[Measurement]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [row.__dict__ for row in rows]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="10000,50000,100000")
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--batch", type=int, default=2000)
    parser.add_argument("--tenants", type=int, default=TENANTS, help="tenants in the corpus")
    parser.add_argument(
        "--query-tenant",
        type=int,
        default=0,
        help="synthetic tenant under test (some share a hash bucket)",
    )
    parser.add_argument(
        "--query-source",
        choices=("center", "corpus"),
        default="center",
        help="center: centroid plus noise, nearest neighbours are near-ties; "
        "corpus: real rows, the standard ANN benchmark",
    )
    parser.add_argument(
        "--vectors",
        choices=("cluster", "uniform"),
        default="cluster",
        help="cluster: query near a centroid, like real embeddings; "
        "uniform: hostile control where ANN cannot find the exact answer",
    )
    parser.add_argument("--keep", action="store_true", help="keep the probe table")
    parser.add_argument(
        "--clusters",
        type=int,
        default=CLUSTERS,
        help="topic clusters in the synthetic corpus; keep rows-per-cluster "
        "per tenant above the LIMIT, otherwise the true neighbours are ties",
    )
    parser.add_argument(
        "--partitions",
        type=int,
        default=0,
        help="hash-partition the probe table by tenant into this many buckets",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="measure the existing table at --sizes[-1] without refilling it",
    )
    parser.add_argument("--json", type=Path, help="write measurements as JSON")
    args = parser.parse_args()

    sizes = sorted(int(value) for value in args.sizes.split(",") if value.strip())
    if not sizes:
        raise SystemExit("No sizes given")

    global TENANT_ID
    TENANT_ID = uuid.UUID(hashlib.md5(str(args.query_tenant).encode()).hexdigest())

    settings = get_settings()
    engine = create_async_engine(settings.resolved_migration_database_url)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    rng = np.random.default_rng(2026)

    wide = Case(label="tenant + support (широкая)", roles=["support"], ef_search=40)
    narrow = Case(label="tenant + finance (узкая)", roles=["finance"], ef_search=40)

    results: list[Measurement] = []

    def record(measurement: Measurement) -> None:
        measurement.vectors = args.vectors
        measurement.partitions = args.partitions
        measurement.query_tenant = args.query_tenant
        measurement.query_source = args.query_source
        results.append(measurement)
        print(
            f"  {fmt_int(measurement.chunks)} {measurement.case} ef={measurement.ef_search}: "
            f"p50={measurement.p50_ms}ms p95={measurement.p95_ms}ms "
            f"exact_p50={measurement.exact_p50_ms}ms recall={measurement.recall_mean} "
            f"returned={measurement.returned_mean} plan={measurement.plan}",
            flush=True,
        )
        # Written after every point: a killed run keeps everything measured so far.
        if args.json:
            dump(args.json, results)

    try:
        clustered = args.vectors == "cluster"
        if args.reuse:
            centers = await load_centers(factory) if clustered else None
            sizes = [sizes[-1]]
        else:
            async with factory() as session:
                await prepare(session, clustered=clustered, partitions=args.partitions)
                if clustered:
                    await build_centers(session, clusters=args.clusters)
            centers = await load_centers(factory) if clustered else None

        inserted = 0
        query_vectors: list[list[float]] | None = None
        for size in sizes:
            if size <= inserted:
                continue
            if not args.reuse:
                started = time.perf_counter()
                async with factory() as session:
                    # Loading into a live HNSW index costs ~10-40s per 2000 rows:
                    # the index is maintained row by row. Bulk build is far cheaper.
                    await drop_indexes(session)
                    await fill(
                        session,
                        start=inserted + 1,
                        stop=size,
                        batch=args.batch,
                        tenants=args.tenants,
                        clustered=clustered,
                        clusters=args.clusters,
                    )
                inserted = size
                print(
                    f"filled {fmt_int(size)} rows in {time.perf_counter() - started:.1f}s",
                    flush=True,
                )

                async with factory() as session:
                    started = time.perf_counter()
                    await build_indexes(session)
                print(f"indexes built in {time.perf_counter() - started:.1f}s", flush=True)

            if query_vectors is None:
                # One set of queries for every case: otherwise each ef_search is
                # measured on different questions and the difference is noise.
                query_vectors = (
                    await load_query_vectors(factory, args.queries)
                    if args.query_source == "corpus"
                    else [query_vector(rng, centers) for _ in range(args.queries)]
                )

            for case in (wide, narrow):
                record(
                    await measure(
                        factory,
                        chunks=size,
                        case=case,
                        vectors=query_vectors,
                    )
                )

        # Does more ef_search buy the recall back on the largest size?
        for ef in (100, 200):
            record(
                await measure(
                    factory,
                    chunks=sizes[-1],
                    case=Case(label="tenant + support (широкая)", roles=["support"], ef_search=ef),
                    vectors=query_vectors,
                )
            )

        # Does an iterative scan help when the filter rejects most candidates?
        for ef in (40, 100):
            record(
                await measure(
                    factory,
                    chunks=sizes[-1],
                    case=Case(
                        label="tenant + support, iterative scan",
                        roles=["support"],
                        ef_search=ef,
                        iterative=True,
                    ),
                    vectors=query_vectors,
                )
            )
    finally:
        if not args.keep:
            async with factory() as session:
                await session.execute(text(f"DROP TABLE IF EXISTS {TABLE}"))
                await session.execute(text(f"DROP TABLE IF EXISTS {CENTERS}"))
                await session.commit()
        await engine.dispose()

    print()
    print(
        render(
            results,
            tenants=args.tenants,
            queries=args.queries,
            vectors=args.vectors,
            partitions=args.partitions,
            clusters=args.clusters,
        )
    )
    if args.json:
        dump(args.json, results)
        print(f"JSON: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
