"""
Centralized application configuration.

All environment-driven settings are declared here using pydantic-settings.
No module in the application should read `os.environ` directly; everything
must flow through the singleton `settings` object exported at the bottom
of this file.
"""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, PostgresDsn, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- General ---
    PROJECT_NAME: str = "Enterprise Predictive Customer Intelligence Platform"
    ENVIRONMENT: str = Field(default="development")
    API_V1_PREFIX: str = "/api/v1"
    DEBUG: bool = Field(default=True)

    # --- Security ---
    SECRET_KEY: str = Field(..., description="JWT signing secret")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 8
    REFRESH_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7

    # --- Database ---
    POSTGRES_USER: str = Field(...)
    POSTGRES_PASSWORD: str = Field(...)
    POSTGRES_HOST: str = Field(default="localhost")
    POSTGRES_PORT: int = Field(default=5432)
    POSTGRES_DB: str = Field(...)
    DATABASE_URL: PostgresDsn | None = None

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def assemble_db_url(cls, v, info):
        if isinstance(v, str) and v:
            return v
        data = info.data
        return (
            f"postgresql+psycopg2://{data.get('POSTGRES_USER')}:"
            f"{data.get('POSTGRES_PASSWORD')}@{data.get('POSTGRES_HOST')}:"
            f"{data.get('POSTGRES_PORT')}/{data.get('POSTGRES_DB')}"
        )

    # --- CORS ---
    CORS_ORIGINS: List[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    # --- ML Artifacts ---
    # Anchored to the project root (parent of `backend/`) so these paths
    # resolve correctly regardless of the process's current working
    # directory (e.g. running `uvicorn` from `backend/` vs. running
    # `pytest` from the repo root).
    ML_ARTIFACTS_DIR: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "ml_artifacts"
    )
    DATASETS_DIR: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[3] / "datasets"
    )

    # --- Speech-to-Text ---
    STT_MODEL_NAME: str = Field(default="openai/whisper-base")
    STT_DEVICE: str = Field(default="cpu")

    # --- Logging ---
    LOG_LEVEL: str = Field(default="INFO")
    LOG_JSON: bool = Field(default=True)


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()


settings = get_settings()
