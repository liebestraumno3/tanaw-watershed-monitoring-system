from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    environment: str = os.getenv("ENVIRONMENT", "development").lower()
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