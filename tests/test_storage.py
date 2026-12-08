"""Filename sanitisation and object-key construction."""

from __future__ import annotations

from uuid import uuid4

from app.services.ingestion.storage import build_object_key, sanitize_filename


def test_traversal_is_removed() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename(r"..\..\windows\system32\config") == "config"


def test_control_characters_are_removed() -> None:
    assert sanitize_filename("по\u0000ли\u001fтика.pdf") == "политика.pdf"


def test_empty_name_gets_a_fallback() -> None:
    assert sanitize_filename("") == "document"
    assert sanitize_filename("...") == "document"


def test_long_name_keeps_its_suffix() -> None:
    name = sanitize_filename("a" * 300 + ".pdf")
    assert len(name) <= 120
    assert name.endswith(".pdf")


def test_object_key_uses_uuids_not_user_paths() -> None:
    tenant_id, group_id = uuid4(), uuid4()
    key = build_object_key(
        tenant_id=tenant_id,
        document_group_id=group_id,
        version=3,
        filename="../../policy final.pdf",
    )
    assert key == f"{tenant_id}/{group_id}/v3/policy_final.pdf"
    assert ".." not in key
    assert " " not in key
