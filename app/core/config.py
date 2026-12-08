"""Application settings loaded from environment variables.

Every value is validated at startup (fail fast). Secrets are never hardcoded:
the defaults exist only so the service can boot in ``dev``; production requires
explicit values (see :meth:`Settings._validate_production_secrets`).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal
from urllib.parse import quote

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_env: Literal["dev", "test", "prod"] = "dev"
    app_host: str = "0.0.0.0"
    app_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"

    # Security
    jwt_secret: str = Field(default="change-me-in-production", min_length=8)
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(default=60, ge=1, le=60 * 24 * 30)
    # Dev-only token minting. Empty means the endpoint is disabled (and it is
    # always disabled outside dev/test).
    dev_auth_key: str = ""

    # Postgres: runtime role (rag_app) and owner role (rag_owner).
    postgres_host: str = Field(default="localhost", min_length=1)
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = Field(default="rag", min_length=1)
    postgres_user: str = Field(default="rag_app", min_length=1)
    postgres_password: str = Field(default="change-me-app", min_length=1)
    postgres_owner: str = Field(default="rag_owner", min_length=1)
    postgres_owner_password: str = Field(default="change-me-owner", min_length=1)
    database_url: str | None = None
    migration_database_url: str | None = None

    # Connection pool
    db_pool_size: int = Field(default=10, ge=1, le=100)
    db_max_overflow: int = Field(default=20, ge=0, le=100)
    db_echo: bool = False

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # S3 / MinIO
    s3_endpoint: str = "http://localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_bucket: str = Field(default="rag-documents", min_length=3)
    s3_region: str = "us-east-1"

    # AI
    gemini_api_key: str = "change-me"
    embedding_model: str = "text-embedding-004"
    embedding_dim: int = Field(default=768, ge=1)
    llm_primary: str = "gemini-2.5-pro"
    llm_fallback: str = "gemini-2.5-flash"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # Limits
    reranker_threshold: float = Field(default=0.35, gt=0.0, lt=1.0)
    recursion_limit: int = Field(default=8, ge=2, le=64)
    daily_token_limit: int = Field(default=1_000_000, ge=0)
    max_upload_mb: int = Field(default=50, ge=1, le=1024)

    # Observability
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    @field_validator("embedding_dim")
    @classmethod
    def _validate_embedding_dim(cls, value: int) -> int:
        if value != 768:
            raise ValueError("EMBEDDING_DIM must be 768 for the pinned text-embedding-004 model")
        return value

    @field_validator("jwt_algorithm")
    @classmethod
    def _validate_jwt_algorithm(cls, value: str) -> str:
        allowed = {"HS256", "HS384", "HS512", "RS256", "RS384", "RS512"}
        if value not in allowed:
            raise ValueError(f"JWT_ALGORITHM must be one of {sorted(allowed)}")
        return value

    @model_validator(mode="after")
    def _validate_production_secrets(self) -> Settings:
        if self.app_env != "prod":
            return self
        if self.jwt_secret == "change-me-in-production" or len(self.jwt_secret) < 32:
            raise ValueError(
                "JWT_SECRET must be a random value of at least 32 characters in production"
            )
        if self.dev_auth_key:
            raise ValueError("DEV_AUTH_KEY must be empty in production")
        if self.postgres_user == self.postgres_owner:
            raise ValueError("Runtime and owner database roles must differ")
        if self.postgres_password == "change-me-app":
            raise ValueError("POSTGRES_PASSWORD must be changed in production")
        if self.postgres_owner_password == "change-me-owner":
            raise ValueError("POSTGRES_OWNER_PASSWORD must be changed in production")
        if self.gemini_api_key == "change-me":
            raise ValueError("GEMINI_API_KEY must be set in production")
        return self

    @property
    def resolved_database_url(self) -> str:
        """Runtime URL: the non-owner application role (RLS applies)."""
        if self.database_url:
            return self.database_url
        user = quote(self.postgres_user, safe="")
        password = quote(self.postgres_password, safe="")
        return (
            f"postgresql+asyncpg://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def resolved_migration_database_url(self) -> str:
        """Migration URL: the table owner (DDL and role grants)."""
        if self.migration_database_url:
            return self.migration_database_url
        user = quote(self.postgres_owner, safe="")
        password = quote(self.postgres_owner_password, safe="")
        return (
            f"postgresql+asyncpg://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
