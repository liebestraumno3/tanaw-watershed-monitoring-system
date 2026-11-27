from pydantic import BaseModel, ConfigDict
from typing import List
from datetime import datetime


class DamLevelSummary(BaseModel):
    dam_name: str
    level_m: float
    reading_date: datetime

    model_config = ConfigDict(from_attributes=True)


class SeverityBreakdown(BaseModel):
    normal: int
    watch: int
    elevated: int


class AlertsSummaryOut(BaseModel):
    active_alerts_count: int
    severity_breakdown: SeverityBreakdown
    hectares_lost_this_month: float
    dam_levels: List[DamLevelSummary]
