from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def parse_int_env(name: str, default: int, *, minimum: int | None = None) -> int:
    """Read an integer environment variable with fallback and optional lower bound."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = int(raw.strip())
        except ValueError:
            logger.warning("Invalid integer for %s=%r; defaulting to %d", name, raw, default)
            value = default
    if minimum is not None:
        return max(minimum, value)
    return value


_DEFAULT_ENVIRONMENT = os.getenv("ENVIRONMENT", "development").strip().lower()


@dataclass(frozen=True)
class Settings:
    environment: str = _DEFAULT_ENVIRONMENT
    database_url: str = os.getenv("DATABASE_URL", "")
    jwt_secret: str = os.getenv("JWT_SECRET", "tanaw-local-development-secret-key-32-chars")
    jwt_algorithm: str = os.getenv("JWT_ALGORITHM", "HS256")
    jwt_expire_minutes: int = int(os.getenv("JWT_EXPIRE_MINUTES", "480"))
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS", "http://localhost:4200,http://127.0.0.1:4200"
        ).split(",")
        if origin.strip()
    )
    enable_mock_ml: bool = _bool("ENABLE_MOCK_ML")
    raster_storage_root: str = os.getenv("RASTER_STORAGE_ROOT", "").strip()
    raster_retention_days: int = parse_int_env("RASTER_RETENTION_DAYS", 90, minimum=0)
    scan_interval_days: int = parse_int_env("SCAN_INTERVAL_DAYS", 4, minimum=1)
    job_stale_timeout_minutes: int = parse_int_env("JOB_STALE_TIMEOUT_MINUTES", 30, minimum=1)
    worker_poll_seconds: int = parse_int_env("WORKER_POLL_SECONDS", 15, minimum=1)
    auth_rate_limit_max_attempts: int = parse_int_env("AUTH_RATE_LIMIT_MAX_ATTEMPTS", 10, minimum=0)
    auth_rate_limit_window_seconds: int = parse_int_env(
        "AUTH_RATE_LIMIT_WINDOW_SECONDS", 300, minimum=1
    )
    enable_pagasa_poller: bool = _bool(
        "ENABLE_PAGASA_POLLER", _DEFAULT_ENVIRONMENT == "production"
    )
    pagasa_poll_interval_minutes: int = parse_int_env(
        "PAGASA_POLL_INTERVAL_MINUTES", 360, minimum=1
    )
    log_format: str = (
        os.getenv(
            "LOG_FORMAT",
            "json" if _DEFAULT_ENVIRONMENT == "production" else "text",
        )
        .strip()
        .lower()
        or ("json" if _DEFAULT_ENVIRONMENT == "production" else "text")
    )

    def validate(self) -> None:
        if self.jwt_expire_minutes <= 0:
            raise RuntimeError("JWT_EXPIRE_MINUTES must be positive")
        if self.environment != "production":
            return
        if len(self.jwt_secret) < 32:
            raise RuntimeError("JWT_SECRET must contain at least 32 characters in production")
        if not self.database_url or self.database_url.startswith("sqlite"):
            raise RuntimeError("A production DATABASE_URL must use PostgreSQL")
        if not self.cors_origins or "*" in self.cors_origins:
            raise RuntimeError("Production CORS_ORIGINS must be an explicit allowlist")
        if self.enable_mock_ml:
            raise RuntimeError("ENABLE_MOCK_ML must be false in production")


settings = Settings()
settings.validate()