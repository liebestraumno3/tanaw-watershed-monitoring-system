from datetime import datetime, timezone
import math
from typing import Optional

from pydantic import BaseModel, ConfigDict, field_validator


class DamLevelOut(BaseModel):
    id: int
    dam_name: str
    reading_date: datetime
    level_m: float
    source_url: str

    model_config = ConfigDict(from_attributes=True)


class DamLevelCreate(BaseModel):
    dam_name: str
    reading_date: datetime
    level_m: float
    source_url: str

    @field_validator("dam_name", "source_url")
    @classmethod
    def require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty")
        return cleaned

    @field_validator("level_m")
    @classmethod
    def validate_positive_finite_level(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("level_m must be a finite positive number")
        return float(value)

    @field_validator("reading_date")
    @classmethod
    def normalize_reading_date(cls, value: datetime) -> datetime:
        if value.tzinfo is not None:
            return value.astimezone(timezone.utc).replace(tzinfo=None)
        return value


class DamSyncResultOut(BaseModel):
    status: str
    inserted: int
    skipped: int
    dams: list[str] = []
    error: Optional[str] = None

