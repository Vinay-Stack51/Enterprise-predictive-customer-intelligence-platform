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

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application-wide configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- General ---
    PROJECT_NAME: str = "Enterprise Predictive Customer Intelligence Platform"
    ENVIRONMENT: str = Field(default="development")
    API_V1_PREFIX: str = "/api/v1"
    DEBUG: bool = Field(default=False)

    # --- Security ---
    SECRET_KEY: str = Field(
        default="dev-only-change-me-to-a-64-char-random-secret-key-before-prod",
        description="JWT signing secret — must be overridden in production",
    )
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 8
    REFRESH_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7

    # --- Database (PostgreSQL primary, optional SQLite fallback for local demos/tests) ---
    POSTGRES_USER: str = Field(default="cx_platform")
    POSTGRES_PASSWORD: str = Field(default="change-me")
    POSTGRES_HOST: str = Field(default="localhost")
    POSTGRES_PORT: int = Field(default=5432)
    POSTGRES_DB: str = Field(default="cx_platform_db")
    USE_SQLITE_FALLBACK: bool = Field(default=False)
    SQLITE_DB_PATH: Path = Field(default=PROJECT_ROOT / "data" / "cx_platform.db")
    DATABASE_URL: str | None = None

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def assemble_db_url(cls, v, info):
        if isinstance(v, str) and v.strip():
            return v.strip()
        data = info.data
        if data.get("USE_SQLITE_FALLBACK"):
            sqlite_path = Path(data.get("SQLITE_DB_PATH") or (PROJECT_ROOT / "data" / "cx_platform.db"))
            if not sqlite_path.is_absolute():
                sqlite_path = PROJECT_ROOT / sqlite_path
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{sqlite_path.as_posix()}"
        return (
            f"postgresql+psycopg2://{data.get('POSTGRES_USER')}:"
            f"{data.get('POSTGRES_PASSWORD')}@{data.get('POSTGRES_HOST')}:"
            f"{data.get('POSTGRES_PORT')}/{data.get('POSTGRES_DB')}"
        )

    @property
    def is_sqlite(self) -> bool:
        return bool(self.DATABASE_URL and self.DATABASE_URL.startswith("sqlite"))

    # --- CORS ---
    CORS_ORIGINS: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8501",
            "http://127.0.0.1:8501",
            "https://enterprise-predictive-customer-frontend.onrender.com",
        ]
    )

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, v):
        if isinstance(v, str):
            raw = v.strip()
            if not raw:
                return []
            if raw.startswith("["):
                import json

                items = json.loads(raw)
            else:
                items = raw.split(",")
        elif isinstance(v, list):
            items = v
        else:
            return v
        return [str(origin).strip().rstrip("/") for origin in items if str(origin).strip()]

    # --- ML Artifacts & Data ---
    ML_ARTIFACTS_DIR: Path = Field(default_factory=lambda: PROJECT_ROOT / "ml_artifacts")
    DATASETS_DIR: Path = Field(default_factory=lambda: PROJECT_ROOT / "datasets")
    AUDIO_UPLOAD_DIR: Path = Field(default_factory=lambda: PROJECT_ROOT / "call_audio_uploads")

    @field_validator("ML_ARTIFACTS_DIR", "DATASETS_DIR", "AUDIO_UPLOAD_DIR", mode="after")
    @classmethod
    def anchor_relative_paths(cls, v: Path) -> Path:
        if not v.is_absolute():
            return (PROJECT_ROOT / v).resolve()
        return v

    # --- Upload Limits ---
    MAX_AUDIO_UPLOAD_MB: int = Field(default=25, ge=1, le=200)
    ALLOWED_AUDIO_EXTENSIONS: List[str] = Field(
        default_factory=lambda: [".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm"]
    )

    # --- Speech-to-Text & External AI ---
    STT_MODEL_NAME: str = Field(default="openai/whisper-base")
    STT_DEVICE: str = Field(default="cpu")
    OPENAI_API_KEY: str | None = Field(default=None)

    # --- Logging ---
    LOG_LEVEL: str = Field(default="INFO")
    LOG_JSON: bool = Field(default=True)


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()


settings = get_settings()
