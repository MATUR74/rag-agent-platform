"""The Golden Set is a dataset, so its shape must be tested like one."""

from __future__ import annotations

import json
from pathlib import Path

from app.services.evaluation import GoldenSample

GOLDEN_SET = Path(__file__).resolve().parents[1] / "evals" / "golden_set.json"
KINDS = {"fact", "trap", "unanswerable", "acl", "version"}
ROLES = {"support", "sales", "finance"}


def _rows() -> list[dict]:
    return json.loads(GOLDEN_SET.read_text(encoding="utf-8"))


def test_golden_set_has_the_expected_size_and_unique_ids() -> None:
    rows = _rows()
    assert 150 <= len(rows) <= 200
    ids = [str(row["id"]) for row in rows]
    assert len(ids) == len(set(ids))


def test_every_row_has_valid_contract_fields() -> None:
    for row in _rows():
        assert row["kind"] in KINDS, row["id"]
        assert row["role"] in ROLES, row["id"]
        assert str(row["question"]).strip(), row["id"]
        assert str(row["reference_answer"]).strip(), row["id"]
        if row["kind"] in {"fact", "trap", "version"}:
            assert row["answerable"] is True, row["id"]
            assert row["expected_sources"], row["id"]
        if row["kind"] in {"unanswerable", "acl"} and not row["answerable"]:
            assert not row["expected_sources"], row["id"]
        if row["kind"] == "acl":
            if not row["answerable"]:
                assert row["forbidden_sources"], row["id"]
            else:
                assert row["expected_sources"], row["id"]


def test_rows_load_as_golden_samples() -> None:
    samples = [GoldenSample(**row) for row in _rows()]
    assert len(samples) == len(_rows())
    assert any(sample.kind == "acl" for sample in samples)
    assert any(sample.kind == "unanswerable" for sample in samples)
