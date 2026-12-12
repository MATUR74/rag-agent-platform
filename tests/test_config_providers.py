"""Provider selection must fail at startup, never as a 401 during a request."""

from __future__ import annotations

import pytest
from app.core.config import Settings
from pydantic import ValidationError

PROD = {
    "app_env": "prod",
    "jwt_secret": "prod-secret-0123456789-abcdefghijklmnop",
    "dev_auth_key": "",
    "postgres_user": "rag_app",
    "postgres_password": "prod-app-password",
    "postgres_owner": "rag_owner",
    "postgres_owner_password": "prod-owner-password",
}


def settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


def prod_settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **{**PROD, **overrides})


def test_defaults_stay_on_the_remote_provider() -> None:
    cfg = settings()
    assert cfg.llm_provider == "gemini"
    assert cfg.embedding_provider == "gemini"
    assert cfg.embedding_dim == 768


def test_openai_compatible_requires_base_url() -> None:
    with pytest.raises(ValidationError, match="LLM_BASE_URL"):
        settings(llm_provider="openai_compatible", llm_api_key="key")


def test_openai_compatible_requires_api_key() -> None:
    with pytest.raises(ValidationError, match="LLM_API_KEY"):
        settings(llm_provider="openai_compatible", llm_base_url="https://llm.example/v1")


def test_openai_compatible_rejects_relative_base_url() -> None:
    with pytest.raises(ValidationError, match="http"):
        settings(
            llm_provider="openai_compatible",
            llm_base_url="llm.example/v1",
            llm_api_key="key",
        )


def test_openai_compatible_accepts_a_full_configuration() -> None:
    cfg = settings(
        llm_provider="openai_compatible",
        llm_base_url="https://llm.example/v1",
        llm_api_key="key",
        llm_primary="model-a",
        llm_fallback="model-b",
    )
    assert cfg.llm_primary == "model-a"
    assert cfg.llm_base_url == "https://llm.example/v1"


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        settings(llm_provider="some_other_vendor")


def test_local_embeddings_accept_a_model_name() -> None:
    cfg = settings(embedding_provider="local", local_embedding_model="custom/e5-base")
    assert cfg.local_embedding_model == "custom/e5-base"


def test_local_embeddings_reject_an_empty_model_name() -> None:
    with pytest.raises(ValidationError, match="LOCAL_EMBEDDING_MODEL"):
        settings(embedding_provider="local", local_embedding_model="   ")


def test_production_openai_compatible_does_not_require_the_remote_api_key() -> None:
    cfg = prod_settings(
        llm_provider="openai_compatible",
        llm_base_url="https://llm.example/v1",
        llm_api_key="prod-key",
    )
    assert cfg.app_env == "prod"


def test_production_local_embeddings_do_not_require_the_remote_api_key() -> None:
    cfg = prod_settings(embedding_provider="local", gemini_api_key="prod-key")
    assert cfg.embedding_provider == "local"


def test_production_remote_provider_still_requires_a_real_key() -> None:
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        prod_settings(gemini_api_key="change-me")
