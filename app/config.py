"""Typed application settings loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    app_name: str = "rag-pdf-service"
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = False
    data_dir: Path = Path("data")

    # Providers
    llm_provider: Literal["openai", "extractive"] = "extractive"
    embedding_provider: Literal["openai", "hashing"] = "hashing"
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("OPENAI_API_KEY", "RAG_OPENAI_API_KEY")
    )
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    hashing_embedding_dim: int = Field(default=512, ge=64)

    # Chunking and retrieval
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=150, ge=0)
    default_top_k: int = Field(default=4, ge=1, le=20)
    min_relevance_score: float = Field(default=0.05, ge=-1.0, le=1.0)

    # Resilience and cost control
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    cache_ttl_seconds: float = Field(default=3600.0, gt=0)
    cache_max_entries: int = Field(default=1024, ge=1)

    # Upload limits
    max_upload_mb: float = Field(default=20.0, gt=0)
    max_files_per_request: int = Field(default=10, ge=1)
    ingest_concurrency: int = Field(default=4, ge=1)

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        uses_openai = "openai" in (self.llm_provider, self.embedding_provider)
        if uses_openai and self.openai_api_key is None:
            raise ValueError("OPENAI_API_KEY is required when an OpenAI provider is selected")
        return self

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "registry.json"

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    return Settings()
