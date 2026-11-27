from datetime import datetime, timezone
import math
from typing import Optional

from pydantic import BaseModel, ConfigDict, field_validator

from app.core.enums import Municipality


class FloodReportOut(BaseModel):
    id: int
    barangay: str
    municipality: str
    report_date: datetime
    flood_depth_ft: Optional[float] = None
    source_url: str

    model_config = ConfigDict(from_attributes=True)


class FloodReportCreate(BaseModel):
    barangay: str
    municipality: Municipality
    report_date: datetime
    flood_depth_ft: Optional[float] = None
    source_url: str

    @field_validator("barangay", "source_url")
    @classmethod
    def require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty")
        return cleaned

    @field_validator("flood_depth_ft")
    @classmethod
    def validate_non_negative_depth(cls, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("flood_depth_ft must be finite and non-negative")
        return float(value)

    @field_validator("report_date")
    @classmethod
    def normalize_report_date(cls, value: datetime) -> datetime:
        if value.tzinfo is not None:
            return value.astimezone(timezone.utc).replace(tzinfo=None)
        return value

