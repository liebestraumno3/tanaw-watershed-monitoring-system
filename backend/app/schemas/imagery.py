from pydantic import BaseModel
from typing import List, Optional
from datetime import date, datetime


class BeforeAfterOut(BaseModel):
    event_id: int
    before_image_url: str
    after_image_url: str
    cloud_cover_pct: float
    ndvi_delta: float
    hectares_affected: float


class TimelineNdviPoint(BaseModel):
    date: date
    ndvi_mean: Optional[float] = None
    scene_id: Optional[int] = None


class TimelineDamPoint(BaseModel):
    date: date
    dam_name: str
    level_m: Optional[float] = None
    source_url: Optional[str] = None


class TimelineFloodTick(BaseModel):
    report_date: date
    municipality: str
    barangay: str
    flood_depth_ft: Optional[float] = None
    source_url: str


class TimelineOut(BaseModel):
    municipality: Optional[str] = None
    from_date: date
    to_date: date
    ndvi_series: List[TimelineNdviPoint]
    dam_series: List[TimelineDamPoint]
    flood_ticks: List[TimelineFloodTick]
