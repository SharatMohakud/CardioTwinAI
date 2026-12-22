"""Application settings for CardioTwin AI.

Values are read from environment variables, then from a `.env` file in the
project root. `.env` is never committed; `.env.example` lists every variable.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed, validated project settings."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CardioTwin AI"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    # Paths (relative paths are resolved against the project root)
    data_dir: Path = Path("data")
    model_dir: Path = Path("models")
    log_dir: Path = Path("logs")

    # Database (used from Phase 2)
    database_url: str = "postgresql+psycopg://cardiotwin:change_me@localhost:5432/cardiotwin"

    # API (used from Phase 8)
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_key: str = "change_me"

    # Dashboard (Phase 9): where the Streamlit app finds the API
    api_url: str = "http://127.0.0.1:8000"
    api_timeout_s: float = Field(default=60, gt=0, le=600)

    # Optional language model for the assistant (decided in Phase 7)
    llm_provider: Literal["none", "anthropic", "openai"] = "none"
    llm_api_key: str = ""

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = value.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}, got {value!r}")
        return upper

    @field_validator("data_dir", "model_dir", "log_dir")
    @classmethod
    def resolve_path(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings object (one instance per process)."""
    return Settings()
