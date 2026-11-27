from pydantic import BaseModel, ConfigDict
from typing import List, Optional, Literal
from datetime import datetime


class SeverityBreakdown(BaseModel):
    normal: int
    watch: int
    elevated: int


class DashboardDamLevel(BaseModel):
    dam_name: str
    level_m: float
    reading_date: datetime

    model_config = ConfigDict(from_attributes=True)


class DashboardSummaryOut(BaseModel):
    active_alerts_count: int
    severity_breakdown: SeverityBreakdown
    hectares_lost_this_month: float
    dam_levels: List[DashboardDamLevel]
    overall_severity: Literal["normal", "watch", "elevated"]


class DashboardMapPin(BaseModel):
    id: int
    event_id: int
    latitude: float
    longitude: float
    severity: Literal["normal", "watch", "elevated"]
    hectares: float
    ndvi_delta: float
    confidence_score: float
    reviewed: bool
    municipality: Optional[str] = None
