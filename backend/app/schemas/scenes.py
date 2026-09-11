from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class SceneOut(BaseModel):
    id: int
    capture_date: datetime
    source: str
    cloud_cover_pct: float
    raster_ref: str
    processing_status: str

    class Config:
        from_attributes = True


class SceneImageOut(BaseModel):
    scene_id: int
    image_url: str
    capture_date: datetime


class MockProcessOut(BaseModel):
    scene_id: int
    event_count: int
    source: str
    raster_ref: str


class RealProcessOut(MockProcessOut):
    date_start: str
    date_end: str
    scene_count: int


class ProcessingJobOut(BaseModel):
    job_id: str
    status: str
    scene_id: Optional[int] = None
    error_message: Optional[str] = None

    class Config:
        from_attributes = True
