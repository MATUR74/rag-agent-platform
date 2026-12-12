"""Load the demo corpus through the real HTTP API and wait for ingestion.

    python scripts/load_demo_corpus.py            # 12 documents, version 1
    python scripts/load_demo_corpus.py --v2       # add return policy v2
    python scripts/load_demo_corpus.py --reset    # wipe demo tenant first

The script talks to a running API (``scripts/run_dev.py``) and a running worker
(``python -m app.workers.ingestion_worker``). It creates the demo tenant and
three role users if they are missing, uploads files with their ACLs, then polls
PostgreSQL until every document leaves the queued/parsing/embedding states.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import asyncpg
import httpx
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402

BASE_URL = "http://127.0.0.1:8000"
CORPUS_DIR = ROOT / "data" / "demo_corpus"
STATE_PATH = ROOT / "evals" / "demo_stand.json"
TENANT_NAME = "vektor-snab"
USERS = {
    "support": "support@vektor.local",
    "sales": "sales@vektor.local",
    "finance": "finance@vektor.local",
}
PENDING = ("queued", "parsing", "embedding")

DOCUMENTS: list[dict[str, Any]] = [
    {"file": "01_return_policy.pdf", "title": "Политика возврата и обмена", "acl": ["all"]},
    {"file": "02_warranty.pdf", "title": "Гарантийные обязательства", "acl": ["all"]},
    {"file": "03_discounts.docx", "title": "Регламент скидок", "acl": ["all"]},
    {
        "file": "04_partner_price.docx",
        "title": "Партнёрский прайс-лист",
        "acl": ["sales", "finance"],
    },
    {"file": "05_contracts.pdf", "title": "Договорной регламент", "acl": ["all"]},
    {"file": "06_sla.docx", "title": "SLA службы поддержки", "acl": ["all"]},
    {"file": "07_procurement.docx", "title": "Регламент закупок", "acl": ["all"]},
    {"file": "08_finance.pdf", "title": "Финансовый регламент", "acl": ["finance"]},
    {"file": "09_hr.pdf", "title": "Кадровый регламент", "acl": ["all"]},
    {"file": "10_remote_work.txt", "title": "Удалённая работа и гибридный график", "acl": ["all"]},
    {"file": "11_security.txt", "title": "Информационная безопасность", "acl": ["all"]},
    {"file": "12_safety.docx", "title": "Охрана труда и пожарная безопасность", "acl": ["all"]},
]
V2 = {
    "file": "01_return_policy_v2.pdf",
    "title": "Политика возврата и обмена",
    "acl": ["all"],
    "group_of": "01_return_policy.pdf",
}

MIME = {
    ".pdf": "application/pdf",
    ".docx": (
        "application/vnd.openxmlformats-officedocument"
        ".wordprocessingml.document"
    ),
    ".txt": "text/plain",
}


def owner_dsn() -> str:
    settings = get_settings()
    url = make_url(settings.resolved_migration_database_url)
    return url.set(drivername="postgresql").render_as_string(hide_password=False)


async def provision_tenant(conn: asyncpg.Connection) -> dict[str, Any]:
    tenant_id = await conn.fetchval(
        "select id from tenants where name = $1 limit 1", TENANT_NAME
    )
    if tenant_id is None:
        tenant_id = await conn.fetchval(
            "insert into tenants (name) values ($1) returning id", TENANT_NAME
        )
    users: dict[str, str] = {}
    for role, email in USERS.items():
        user_id = await conn.fetchval(
            "select id from users where tenant_id = $1 and email = $2",
            tenant_id,
            email,
        )
        if user_id is None:
            user_id = await conn.fetchval(
                "insert into users (tenant_id, email) values ($1, $2) returning id",
                tenant_id,
                email,
            )
        users[role] = str(user_id)
    return {"tenant_id": str(tenant_id), "users": users}


def load_state() -> dict[str, Any]:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {}


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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


def upload(
    client: httpx.Client, token: str, doc: dict[str, Any], group_id: str | None
) -> dict[str, Any]:
    path = CORPUS_DIR / doc["file"]
    data: dict[str, Any] = {"acl": doc["acl"], "title": doc["title"]}
    if group_id:
        data["document_group_id"] = group_id
    with path.open("rb") as handle:
        response = client.post(
            f"{BASE_URL}/api/v1/documents",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": (path.name, handle, MIME[path.suffix.lower()])},
            data=data,
            timeout=120,
        )
    if response.status_code >= 400:
        raise RuntimeError(f"{path.name}: HTTP {response.status_code} {response.text[:300]}")
    return dict(response.json())


async def wait_ready(
    conn: asyncpg.Connection,
    tenant_id: str,
    expected: int,
    timeout_s: int = 1800,
) -> list[dict[str, Any]]:
    started = time.monotonic()
    last_note = 0.0
    while True:
        rows = await conn.fetch(
            "select id, title, version, status, created_at from documents"
            " where tenant_id = $1 order by created_at",
            tenant_id,
        )
        pending = [row for row in rows if row["status"] in PENDING]
        failed = [row for row in rows if row["status"] == "failed"]
        elapsed = time.monotonic() - started
        if failed:
            details = ", ".join(f"{row['title']} v{row['version']}" for row in failed)
            raise RuntimeError(f"ingestion failed: {details}")
        if not pending and len(rows) >= expected:
            return [dict(row) for row in rows]
        if elapsed > timeout_s:
            details = ", ".join(
                f"{row['title']} v{row['version']}:{row['status']}" for row in pending
            )
            raise TimeoutError(f"ingestion did not finish in {timeout_s}s: {details}")
        if elapsed - last_note >= 5:
            last_note = elapsed
            print(f"  ... {len(rows) - len(pending)}/{expected} ready, {len(pending)} in progress")
        await asyncio.sleep(1)


async def active_chunks(conn: asyncpg.Connection, tenant_id: str) -> list[dict[str, Any]]:
    rows = await conn.fetch(
        "select d.title, d.version,"
        " count(c.id) filter (where c.is_active) as active,"
        " count(c.id) filter (where not c.is_active) as inactive"
        " from documents d left join chunks c on c.document_id = d.id"
        " where d.tenant_id = $1 group by d.title, d.version order by d.title, d.version",
        tenant_id,
    )
    return [dict(row) for row in rows]


async def run(args: argparse.Namespace) -> int:
    if not CORPUS_DIR.exists():
        print("corpus missing: run scripts/build_demo_corpus.py first", file=sys.stderr)
        return 1
    state = load_state()
    conn = await asyncpg.connect(owner_dsn())
    try:
        stand = await provision_tenant(conn)
        if args.reset:
            await conn.execute(
                "delete from chunks where tenant_id = $1", stand["tenant_id"]
            )
            await conn.execute(
                "delete from documents where tenant_id = $1", stand["tenant_id"]
            )
            state.pop("groups", None)
            state.pop("documents", None)
            print("demo tenant cleared")
        state.update(stand)
        state.setdefault("groups", {})
        state.setdefault("documents", {})
        save_state(state)

        with httpx.Client() as client:
            if not args.v2:
                token = dev_token(client, state, "support")
                print(f"uploading {len(DOCUMENTS)} documents")
                for doc in DOCUMENTS:
                    result = upload(client, token, doc, None)
                    state["documents"][doc["file"]] = result["document_id"]
                    state["groups"][doc["file"]] = result["document_group_id"]
                    save_state(state)
                    print(f"  {doc['file']:<28} v{result['version']} {result['status']}")
                rows = await wait_ready(conn, stand["tenant_id"], len(DOCUMENTS))
            else:
                source = V2["group_of"]
                group_id = state["groups"].get(source)
                if not group_id:
                    print(f"group for {source} is unknown: load version 1 first", file=sys.stderr)
                    return 1
                token = dev_token(client, state, "support")
                print(f"uploading {V2['file']} into the group of {source}")
                result = upload(client, token, V2, group_id)
                state["documents"][V2["file"]] = result["document_id"]
                save_state(state)
                print(f"  {V2['file']:<28} v{result['version']} {result['status']}")
                rows = await wait_ready(conn, stand["tenant_id"], len(DOCUMENTS) + 1)

        print("\ndocuments:")
        for row in rows:
            print(f"  {row['title']:<42} v{row['version']}  {row['status']}")
        print("\nchunks per version:")
        for row in await active_chunks(conn, stand["tenant_id"]):
            print(
                f"  {row['title']:<42} v{row['version']}"
                f"  active={row['active']} inactive={row['inactive']}"
            )
        print(f"\nstate: {STATE_PATH.relative_to(ROOT)}")
        return 0
    finally:
        await conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", action="store_true", help="upload return policy version 2")
    parser.add_argument(
        "--reset", action="store_true", help="delete demo documents and chunks first"
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
