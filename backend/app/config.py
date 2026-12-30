"""Application settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "ChurnInsight AI"
    APP_ENV: str = "development"
    APP_DEBUG: bool = False
    API_PREFIX: str = "/api"

    JWT_SECRET_KEY: str = "dev-only-change-me-use-strong-random-secret-in-production-churninsight-ai"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    DATABASE_URL: str = f"sqlite:///{(PROJECT_ROOT / 'churninsight.db').as_posix()}"
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000"

    DATA_DIR: str = str(PROJECT_ROOT / "data")
    ARTIFACTS_DIR: str = str(PROJECT_ROOT / "artifacts")
    REPORTS_DIR: str = str(PROJECT_ROOT / "reports")

    SEED_ADMIN_EMAIL: str = "admin@churninsight.ai"
    SEED_ADMIN_PASSWORD: str = "ChangeMe!Admin2026"
    SEED_ANALYST_EMAIL: str = "analyst@churninsight.ai"
    SEED_ANALYST_PASSWORD: str = "ChangeMe!Analyst2026"

    DEFAULT_DATASET: str = "telecom"
    MAX_UPLOAD_SIZE_MB: int = 25
    BATCH_CHUNK_SIZE: int = 500

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
