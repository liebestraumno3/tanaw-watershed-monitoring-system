from datetime import datetime
import json
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, field_validator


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
    compound_hazard_score: Optional[float] = None
    thermal_hotspot_detected: Optional[bool] = None
    evidence_image_path: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class CorrelatedAlert(BaseModel):
    id: int
    municipality: str
    severity: str
    generated_at: datetime
    correlated_dam_ids: List[int] = []
    correlated_flood_ids: List[int] = []
    status: str

    @field_validator("correlated_dam_ids", "correlated_flood_ids", mode="before")
    @classmethod
    def parse_json_list(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception:
                return []
        return v or []

    @field_validator("municipality", "severity", "status", mode="before")
    @classmethod
    def parse_enum_str(cls, v):
        return v.value if hasattr(v, "value") else str(v)

    model_config = ConfigDict(from_attributes=True)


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
    slope_deg: Optional[float] = None
    elevation_m: Optional[float] = None
    rainfall_7d_mm: Optional[float] = None
    rainfall_30d_mm: Optional[float] = None
    compound_hazard_score: Optional[float] = None
    thermal_hotspot_detected: Optional[bool] = None
    embedding_drift_score: Optional[float] = None
    evidence_image_path: Optional[str] = None
    feature_snapshot: Optional[dict[str, Any]] = None
    alerts: List[CorrelatedAlert]
    dam_correlations: List[DamCorrelationItem]
    flood_correlations: List[FloodCorrelationItem]

    model_config = ConfigDict(from_attributes=True)


class EventStatusUpdate(BaseModel):
    status: Optional[str] = None
    reviewed: Optional[bool] = None
