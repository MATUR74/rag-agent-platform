"""Upload validation: signatures, ACL whitelist and title normalisation."""

from __future__ import annotations

import pytest
from app.api.v1.documents import (
    _normalize_acl,
    _normalize_title,
    _validate_signature,
)
from app.core.config import Settings
from app.core.errors import UnsupportedMediaTypeError, ValidationFailedError


def _settings() -> Settings:
    return Settings(_env_file=None, app_env="test", gemini_api_key="test")


def test_pdf_signature_is_checked() -> None:
    _validate_signature(".pdf", b"%PDF-1.7 ...")
    with pytest.raises(UnsupportedMediaTypeError):
        _validate_signature(".pdf", b"just text")


def test_docx_signature_is_checked() -> None:
    _validate_signature(".docx", b"PK\x03\x04rest")
    with pytest.raises(UnsupportedMediaTypeError):
        _validate_signature(".docx", b"%PDF-1.7")


def test_binary_txt_is_rejected() -> None:
    with pytest.raises(UnsupportedMediaTypeError):
        _validate_signature(".txt", b"abc\x00def")


def test_acl_is_normalised_and_unknown_roles_are_rejected() -> None:
    settings = _settings()
    assert _normalize_acl([" support ", "support", ""], settings) == ["support"]
    with pytest.raises(ValidationFailedError):
        _normalize_acl([], settings)
    with pytest.raises(ValidationFailedError):
        _normalize_acl(["root"], settings)


def test_title_falls_back_to_filename_and_is_limited() -> None:
    assert _normalize_title(None, "policy.pdf") == "policy"
    assert _normalize_title("  Много   пробелов ", "policy.pdf") == "Много пробелов"
    assert len(_normalize_title("x" * 500, "policy.pdf")) == 300
