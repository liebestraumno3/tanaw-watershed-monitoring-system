from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


class DamLevelSummary(BaseModel):
    dam_name: str
    level_m: float
    reading_date: datetime

    class Config:
        from_attributes = True


class AlertsSummaryOut(BaseModel):
    active_alerts_count: int
    hectares_lost_this_month: float
    dam_levels: List[DamLevelSummary]
