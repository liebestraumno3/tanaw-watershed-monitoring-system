from pydantic import BaseModel
from typing import Any, List, Optional, Literal
from datetime import datetime


class EventListItem(BaseModel):
    id: int
    scene_id: int
    geometry: Optional[dict[str, Any]] = None
    hectares_lost: float
    ndvi_delta: float
    detector_layer: str
    confidence_score: float
    status: str
    reviewed: bool

    class Config:
        from_attributes = True


class CorrelatedAlert(BaseModel):
    id: int
    municipality: str
    severity: str
    generated_at: datetime
    correlated_dam_ids: List[int]
    correlated_flood_ids: List[int]
    status: str

    class Config:
        from_attributes = True


class DamCorrelationItem(BaseModel):
    label: Literal["co-occurrence"] = "co-occurrence"
    dam_reading_id: int
    dam_name: str
    level_m: float
    reading_date: datetime
    source_url: str


class FloodCorrelationItem(BaseModel):
    label: Literal["co-occurrence"] = "co-occurrence"
    flood_report_id: int
    municipality: str
    barangay: str
    report_date: datetime
    flood_depth_ft: Optional[float] = None
    source_url: str


class EventDetail(BaseModel):
    id: int
    scene_id: int
    geometry: Optional[dict[str, Any]] = None
    hectares_lost: float
    ndvi_delta: float
    detector_layer: str
    confidence_score: float
    status: str
    reviewed: bool
    alerts: List[CorrelatedAlert]
    dam_correlations: List[DamCorrelationItem]
    flood_correlations: List[FloodCorrelationItem]

    class Config:
        from_attributes = True


class EventStatusUpdate(BaseModel):
    status: Optional[str] = None
    reviewed: Optional[bool] = None
