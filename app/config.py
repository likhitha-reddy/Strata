import re
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TenantRateLimits(BaseModel):
    requests_per_minute: int = Field(gt=0, le=2**31 - 1, strict=True)
    tokens_per_minute: int = Field(gt=0, le=2**31 - 1, strict=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- provider selection (the whole point: swap via env var, no code change) ---
    llm_provider: Literal["mock", "anthropic", "openai", "ollama"] = "mock"
    fallback_llm_provider: Literal["ollama", "mock"] | None = None
    embedding_provider: Literal["local", "openai"] = "local"
    vector_store_provider: Literal["chroma", "qdrant", "pinecone", "pgvector"] = "chroma"

    # --- cache behavior ---
    semantic_similarity_threshold: float = 0.85
    l1_ttl_seconds: int = 86400
    l2_stale_after_seconds: int = 604800
    coalesce_lock_ttl_ms: int = 20_000
    coalesce_poll_interval_ms: int = 100
    coalesce_wait_timeout_seconds: float = 15.0

    # --- redis (L1 cache, stats, coalescing, rate limiting) ---
    redis_url: str = "redis://127.0.0.1:6379/0"

    # --- chroma ---
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection: str = "semantic_cache"

    # --- qdrant ---
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "semantic_cache"

    # --- pinecone ---
    pinecone_api_key: str | None = None
    pinecone_index_name: str = "semantic-cache"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # --- pgvector ---
    pg_dsn: str = "postgresql://postgres:postgres@127.0.0.1:5432/semantic_cache"
    pgvector_table: str = "semantic_cache"

    # --- embeddings ---
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_api_key: str | None = None

    # --- llm ---
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-5"
    openai_llm_model: str = "gpt-4o-mini"
    # Set to route LLM_PROVIDER=openai through an OpenAI-compatible gateway
    # instead of api.openai.com -- e.g. https://openrouter.ai/api/v1
    openai_base_url: str | None = None
    mock_llm_latency_ms: int = 400
    mock_llm_fail_times: int = 0
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2"

    # --- rate limiting ---
    rate_limit_requests_per_minute: int = Field(default=120, gt=0, le=2**31 - 1)
    rate_limit_tokens_per_minute: int = Field(default=60000, gt=0, le=2**31 - 1)
    rate_limit_default_max_tokens: int = Field(default=1024, gt=0, le=2**31 - 1)
    tenant_api_key_hashes: dict[str, str] = Field(default_factory=dict)
    tenant_rate_limits: dict[str, TenantRateLimits] = Field(default_factory=dict)

    @field_validator("tenant_api_key_hashes")
    @classmethod
    def validate_api_key_hashes(cls, value: dict[str, str]) -> dict[str, str]:
        for key_hash, tenant in value.items():
            if re.fullmatch(r"[0-9a-f]{64}", key_hash) is None:
                raise ValueError("TENANT_API_KEY_HASHES keys must be lowercase SHA-256 hex digests")
            if tenant == "public" or re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", tenant) is None:
                raise ValueError("API keys require a non-public tenant ID of 1-64 safe characters")
        return value

    @field_validator("tenant_rate_limits")
    @classmethod
    def validate_tenant_limits(
        cls, value: dict[str, TenantRateLimits]
    ) -> dict[str, TenantRateLimits]:
        if any(re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", tenant) is None for tenant in value):
            raise ValueError("Tenant IDs must contain 1-64 letters, digits, dots, underscores or hyphens")
        return value

    # --- app ---
    app_name: str = "Strata"
    log_level: str = "INFO"
    environment: Literal["development", "production", "test"] = "development"
    # Only consumed by run.py -- the uvicorn CLI has no way to read .env for
    # its own --port, so `uvicorn app.main:app` ignores this and uses 8000.
    port: int = 8010


@lru_cache
def get_settings() -> Settings:
    return Settings()
