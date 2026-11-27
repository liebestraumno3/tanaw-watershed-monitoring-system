from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class SceneOut(BaseModel):
    id: int
    capture_date: datetime
    source: str
    cloud_cover_pct: float
    raster_ref: str
    processing_status: str
    fallback_used: bool = False
    imagery_mode: Optional[str] = None
    usable_coverage_pct: Optional[float] = None
    low_usable_coverage: bool = False
    quality_warnings: list[str] = Field(default_factory=list)
    processing_metadata: Optional[dict[str, Any]] = None

    model_config = ConfigDict(from_attributes=True)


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
    fallback_used: bool = False
    quality_warnings: list[str] = Field(default_factory=list)
    retry_count: int = 0
    max_retries: int = 3
    trigger_source: str = "manual"

    model_config = ConfigDict(from_attributes=True)
