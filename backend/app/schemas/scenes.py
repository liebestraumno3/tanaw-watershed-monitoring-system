from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class SceneOut(BaseModel):
    id: int
    capture_date: datetime
    source: str
    cloud_cover_pct: float
    processing_status: str

    class Config:
        from_attributes = True


class SceneImageOut(BaseModel):
    scene_id: int
    image_url: str
    capture_date: datetime
