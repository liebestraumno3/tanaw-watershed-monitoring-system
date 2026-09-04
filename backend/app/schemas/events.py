from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


class EventListItem(BaseModel):
    id: int
    scene_id: int
    hectares_lost: float
    ndvi_delta: float
    detector_layer: str
    confidence_score: float
    status: str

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


class EventDetail(BaseModel):
    id: int
    scene_id: int
    hectares_lost: float
    ndvi_delta: float
    detector_layer: str
    confidence_score: float
    status: str
    alerts: List[CorrelatedAlert]

    class Config:
        from_attributes = True


class EventStatusUpdate(BaseModel):
    status: str
