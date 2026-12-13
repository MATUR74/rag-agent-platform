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
from sqlalchemy.engine import make_url


def _psycopg_dsn(url: str) -> str:
    """Convert an ``asyncpg`` URL into a psycopg-compatible DSN."""
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)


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
    postgres_host: str = Field(default="127.0.0.1", min_length=1)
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
    redis_url: str = "redis://127.0.0.1:6379/0"

    # S3 / MinIO
    s3_endpoint: str = "http://127.0.0.1:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_bucket: str = Field(default="rag-documents", min_length=3)
    s3_region: str = "us-east-1"

    # AI. Model names live only in the environment: code, logs and documents
    # stay provider-neutral, so a provider swap never touches the codebase.
    llm_provider: Literal["gemini", "openai_compatible"] = "gemini"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_connect_timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)
    llm_read_timeout_seconds: float = Field(default=90.0, gt=0.0, le=600.0)
    embedding_provider: Literal["gemini", "local"] = "gemini"
    gemini_api_key: str = "change-me"
    embedding_model: str = "text-embedding-004"
    embedding_dim: int = Field(default=768, ge=1)
    # Local (ONNX) embeddings: no API key, no torch, works offline.
    # 768 dims keeps the schema (vector(768)) unchanged. e5-family models expect
    # "query: "/"passage: " prefixes; symmetric models (the default) need none.
    # The cache path is relative to the working directory on purpose: the default
    # fastembed location lives in %TEMP%, where Windows may delete a 1 GB model.
    local_embedding_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    local_embedding_cache_dir: str = ".cache/fastembed"
    local_embedding_query_prefix: str = ""
    local_embedding_passage_prefix: str = ""
    llm_primary: str = "gemini-2.5-pro"
    llm_fallback: str = "gemini-2.5-flash"
    # Reranker: "onnx" (onnxruntime, no torch, default) or "sentence_transformers".
    # The threshold is a property of the model, not of the architecture: it must
    # be re-measured with scripts/calibrate_reranker.py after a model change.
    reranker_provider: Literal["sentence_transformers", "onnx"] = "onnx"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_cache_dir: str = ".cache/fastembed"
    reranker_calibrated_model: str = ""

    # Limits
    # Measured, not assumed: scripts/calibrate_reranker.py on the default model
    # puts relevant passages at p>=0.11 and irrelevant ones at p<=0.001, so 0.05
    # sits inside the empty band. Re-measure after any model change; the 0.35
    # constant 0.35 was calibrated for a different score scale.
    reranker_threshold: float = Field(default=0.05, gt=0.0, lt=1.0)
    recursion_limit: int = Field(default=8, ge=2, le=64)
    daily_token_limit: int = Field(default=1_000_000, ge=0)
    max_upload_mb: int = Field(default=50, ge=1, le=1024)
    allowed_acl_roles: str = "all,support,admin,finance"

    # Ingestion / Redis Streams
    ingestion_stream: str = "stream:ingestion"
    ingestion_dlq_stream: str = "stream:ingestion:dlq"
    ingestion_consumer_group: str = "ingestion-workers"
    ingestion_batch_size: int = Field(default=10, ge=1, le=1000)
    ingestion_block_ms: int = Field(default=1500, ge=0, le=60_000)
    ingestion_claim_idle_ms: int = Field(default=60_000, ge=1000)
    ingestion_max_attempts: int = Field(default=3, ge=1, le=20)

    # Chunking / embeddings
    chunk_target_tokens: int = Field(default=800, ge=200, le=4000)
    chunk_overlap_tokens: int = Field(default=120, ge=0, le=1000)
    chunk_chars_per_token: float = Field(default=3.2, gt=0.0)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    embedding_max_retries: int = Field(default=3, ge=1, le=10)
    ocr_enabled: bool = False

    # Parser hardening: bounds checked before a document is expanded in memory.
    max_pdf_pages: int = Field(default=500, ge=1, le=50_000)
    max_docx_uncompressed_bytes: int = Field(default=200_000_000, ge=1_000_000)
    max_extracted_chars: int = Field(default=5_000_000, ge=10_000)

    # RAG / semantic cache
    cache_ttl_seconds: int = Field(default=3600, ge=60, le=86_400)
    max_context_tokens: int = Field(default=6000, ge=500, le=32_000)
    retrieval_top_k: int = Field(default=20, ge=5, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=20)
    # HNSW is searched after the tenant/ACL filter, so a small candidate list
    # returns fewer rows than ``LIMIT`` once the filter rejects most of the
    # graph (docs/reports/07-cost-and-scale.md). 40 is pgvector's default and
    # is kept as the explicit baseline; iterative scan keeps walking until the
    # filter yields a full page, at the cost of latency.
    hnsw_ef_search: int = Field(default=40, ge=1, le=1000)
    hnsw_iterative_scan: bool = False
    hnsw_max_scan_tuples: int = Field(default=20_000, ge=1)

    # Rate limit / quota / LLM resilience
    rate_limit_capacity: int = Field(default=30, ge=1, le=10_000)
    rate_limit_refill_per_second: float = Field(default=0.5, gt=0.0)
    estimated_answer_tokens: int = Field(default=800, ge=1, le=8000)
    llm_max_retries: int = Field(default=3, ge=1, le=10)
    llm_retry_base_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    # Ask an OpenAI-compatible endpoint for token counts in the final stream
    # chunk (``stream_options.include_usage``). OpenAI, DeepSeek and vLLM
    # support it; a server that rejects unknown fields needs this turned off.
    llm_stream_usage: bool = True
    circuit_breaker_threshold: int = Field(default=3, ge=1, le=100)
    circuit_breaker_seconds: int = Field(default=30, ge=1, le=3600)

    # Observability
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    @field_validator("embedding_dim")
    @classmethod
    def _validate_embedding_dim(cls, value: int) -> int:
        if value != 768:
            raise ValueError("EMBEDDING_DIM must be 768 to match vector(768) in the schema")
        return value

    @field_validator("jwt_algorithm")
    @classmethod
    def _validate_jwt_algorithm(cls, value: str) -> str:
        allowed = {"HS256", "HS384", "HS512", "RS256", "RS384", "RS512"}
        if value not in allowed:
            raise ValueError(f"JWT_ALGORITHM must be one of {sorted(allowed)}")
        return value

    @model_validator(mode="after")
    def _validate_providers(self) -> Settings:
        """Fail fast when the selected provider has no address or no key."""
        if self.llm_provider == "openai_compatible":
            if not self.llm_base_url.strip():
                raise ValueError(
                    "LLM_BASE_URL is required when LLM_PROVIDER=openai_compatible"
                )
            if not self.llm_api_key.strip():
                raise ValueError(
                    "LLM_API_KEY is required when LLM_PROVIDER=openai_compatible"
                )
            if not self.llm_base_url.startswith(("http://", "https://")):
                raise ValueError("LLM_BASE_URL must start with http:// or https://")
        if self.embedding_provider == "local" and not self.local_embedding_model.strip():
            raise ValueError("LOCAL_EMBEDDING_MODEL must not be empty")
        return self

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
        if self.llm_provider == "gemini" and self.gemini_api_key == "change-me":
            raise ValueError("GEMINI_API_KEY must be set in production")
        return self

    @model_validator(mode="after")
    def _validate_chunking(self) -> Settings:
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_TARGET_TOKENS")
        return self

    @property
    def allowed_acl_role_set(self) -> frozenset[str]:
        roles = {role.strip() for role in self.allowed_acl_roles.split(",") if role.strip()}
        return frozenset(roles | {"all"})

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

    @property
    def resolved_runtime_role(self) -> str:
        """Role the application uses at runtime (RLS applies, never the owner)."""
        return make_url(self.resolved_database_url).username or self.postgres_user

    @property
    def resolved_owner_role(self) -> str:
        """Role that owns the tables; used only for DDL and grants."""
        return make_url(self.resolved_migration_database_url).username or self.postgres_owner

    @property
    def checkpoint_uses_separate_roles(self) -> bool:
        """True when checkpointer tables must be granted to the runtime role."""
        return self.resolved_runtime_role != self.resolved_owner_role

    @property
    def resolved_checkpoint_dsn(self) -> str:
        """Runtime checkpointer DSN: least-privilege role, never the owner."""
        return _psycopg_dsn(self.resolved_database_url)

    @property
    def resolved_checkpoint_setup_dsn(self) -> str:
        """Owner DSN used only to create and grant the checkpointer tables."""
        return _psycopg_dsn(self.resolved_migration_database_url)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
