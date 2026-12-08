"""Configuration validation tests (fail fast at startup)."""

from __future__ import annotations

from urllib.parse import urlparse

import pytest
from app.core.config import Settings
from pydantic import ValidationError

PROD_BASELINE = {
    "app_env": "prod",
    "jwt_secret": "prod-secret-0123456789-abcdefghijklmnop",
    "dev_auth_key": "",
    "postgres_user": "rag_app",
    "postgres_password": "prod-app-password",
    "postgres_owner": "rag_owner",
    "postgres_owner_password": "prod-owner-password",
    "gemini_api_key": "prod-gemini-key",
}


def prod_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **{**PROD_BASELINE, **overrides})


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


def test_production_baseline_is_accepted() -> None:
    cfg = prod_settings()
    assert cfg.app_env == "prod"
    assert cfg.dev_auth_key == ""


def test_production_requires_real_jwt_secret() -> None:
    with pytest.raises(ValidationError):
        prod_settings(jwt_secret="change-me-in-production")


def test_production_requires_long_jwt_secret() -> None:
    with pytest.raises(ValidationError):
        prod_settings(jwt_secret="short-secret")


def test_production_forbids_dev_auth_key() -> None:
    with pytest.raises(ValidationError):
        prod_settings(dev_auth_key="should-not-exist")


def test_production_forbids_shared_runtime_and_owner_role() -> None:
    with pytest.raises(ValidationError):
        prod_settings(postgres_owner="rag_app")


def test_production_forbids_default_app_password() -> None:
    with pytest.raises(ValidationError):
        prod_settings(postgres_password="change-me-app")


def test_production_forbids_default_owner_password() -> None:
    with pytest.raises(ValidationError):
        prod_settings(postgres_owner_password="change-me-owner")


def test_production_requires_gemini_key() -> None:
    with pytest.raises(ValidationError):
        prod_settings(gemini_api_key="change-me")


def test_passwords_are_url_encoded() -> None:
    cfg = Settings(
        _env_file=None,
        database_url=None,
        migration_database_url=None,
        postgres_password="p@ss word",
        postgres_owner_password="own@er word",
    )
    # ``+`` would be a literal plus in userinfo, so it must be percent-encoded.
    assert "p%40ss%20word" in cfg.resolved_database_url
    assert "own%40er%20word" in cfg.resolved_migration_database_url


def test_checkpoint_runtime_dsn_never_uses_the_owner_role() -> None:
    cfg = Settings(_env_file=None)
    assert urlparse(cfg.resolved_checkpoint_dsn).username == cfg.postgres_user
    assert urlparse(cfg.resolved_checkpoint_setup_dsn).username == cfg.postgres_owner
    assert cfg.checkpoint_uses_separate_roles is True


def test_checkpoint_reuses_one_role_when_runtime_and_owner_match() -> None:
    url = "postgresql+asyncpg://rag_app:secret@127.0.0.1:5432/rag"
    cfg = Settings(_env_file=None, database_url=url, migration_database_url=url)
    assert cfg.checkpoint_uses_separate_roles is False
    assert cfg.resolved_checkpoint_dsn == "postgresql://rag_app:secret@127.0.0.1:5432/rag"
    assert cfg.resolved_checkpoint_setup_dsn == cfg.resolved_checkpoint_dsn
