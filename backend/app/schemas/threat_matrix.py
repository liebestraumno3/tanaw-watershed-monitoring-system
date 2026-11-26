"""Pydantic v2 schemas for Predictive Illegal Logging Threat Matrix endpoints."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import ThreatTier


class ThreatCentroid(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    lat: float
    lng: float


class ThreatFactors(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    road_proximity: float
    clearing_proximity: float
    slope_accessibility: float
    edge_thinning: float


class ThreatMetrics(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    distance_to_road_m: Optional[float] = None
    distance_to_clearing_m: Optional[float] = None
    slope_deg: Optional[float] = None


class ThreatCellProperties(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    cell_id: str
    municipality: Optional[str] = None
    threat_score: float
    threat_score_100: float
    threat_tier: ThreatTier
    is_imminent: bool
    dominant_driver: str
    factors: ThreatFactors
    metrics: ThreatMetrics
    centroid: ThreatCentroid


class ThreatFeature(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    type: Literal["Feature"] = "Feature"
    id: str
    geometry: dict[str, Any]
    properties: ThreatCellProperties


class ThreatHeatmapMetadata(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    generated_at: datetime
    model_version: str
    cell_size_m: int
    lookback_days: int
    total_cells_evaluated: int
    returned_cells: int
    imminent_zone_count: int
    high_zone_count: int
    road_layer_source: str
    slope_source: str
    bbox: list[float]
    disclaimer: str


class ThreatHeatmapFeatureCollection(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[ThreatFeature]
    metadata: ThreatHeatmapMetadata


class ThreatMunicipalitySummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    municipality: str
    total_cells: int
    imminent_count: int
    high_count: int
    moderate_count: int
    low_count: int
    max_threat_score: float
    mean_threat_score: float


class ThreatSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    generated_at: datetime
    model_version: str
    cell_size_m: int
    lookback_days: int
    total_cells: int
    imminent_count: int
    high_count: int
    moderate_count: int
    low_count: int
    max_threat_score: float
    mean_threat_score: float
    road_layer_source: str
    slope_source: str
    by_municipality: list[ThreatMunicipalitySummary]
    top_hotspots: list[ThreatCellProperties]
    disclaimer: str


class ThreatRecomputeRequest(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    cell_size_m: int = Field(default=500, ge=250, le=2000)
    lookback_days: int = Field(default=90, ge=30, le=365)


class ThreatRecomputeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    status: str
    model_version: str
    cell_size_m: int
    lookback_days: int
    persisted_cells: int
    imminent_zone_count: int
    high_zone_count: int
    moderate_zone_count: int
    low_zone_count: int
    road_layer_source: str
    slope_source: str
    computed_at: datetime
    disclaimer: str


class CorridorProperties(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    corridor_type: str
    municipality: Optional[str] = None
    access_weight: float
    source: str


class CorridorFeature(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    type: Literal["Feature"] = "Feature"
    id: int
    geometry: dict[str, Any]
    properties: CorridorProperties


class CorridorFeatureCollection(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[CorridorFeature]
    count: int
