"""Configuration validation tests (fail fast at startup)."""

from __future__ import annotations

import pytest
from app.core.config import Settings
from pydantic import ValidationError


def test_defaults_are_valid() -> None:
    cfg = Settings(_env_file=None, app_env="dev")
    assert cfg.embedding_dim == 768
    assert 0.0 < cfg.reranker_threshold < 1.0


def test_embedding_dim_is_pinned() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_dim=512)


@pytest.mark.parametrize("bad_threshold", [0.0, 1.0, -0.1, 1.1])
def test_reranker_threshold_must_be_probability(bad_threshold: float) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, reranker_threshold=bad_threshold)


def test_production_requires_real_jwt_secret() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            app_env="prod",
            jwt_secret="change-me-in-production",
        )


def test_production_forbids_dev_auth_key() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            app_env="prod",
            jwt_secret="a-real-production-secret-0123456789",
            dev_auth_key="should-not-exist",
        )


def test_passwords_are_url_encoded() -> None:
    cfg = Settings(
        _env_file=None,
        database_url=None,
        migration_database_url=None,
        postgres_password="p@ss word",
        postgres_owner_password="own@er word",
    )
    assert "p%40ss+word" in cfg.resolved_database_url
    assert "own%40er+word" in cfg.resolved_migration_database_url
