"""Pydantic v2 schemas for Dynamic Hydrological Runoff Simulator endpoints."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HydrologyCentroid(BaseModel):
    """Geographic centroid coordinates for a simulated watershed patch."""

    lat: float
    lng: float


class HydrographPoint(BaseModel):
    """Single time-step sample on the 15-point NRCS triangular hydrograph."""

    time_hr: float
    time_min: float
    discharge_pre_m3s: float
    discharge_post_m3s: float
    discharge_delta_m3s: float


class HydrologyHydraulicsOut(BaseModel):
    """Full Manning's n, kinematic-wave, SCS-CN, and NRCS peak-discharge output."""

    model_config = ConfigDict(from_attributes=True)

    scenario_name: str
    scenario_label: str
    rainfall_mm: float
    duration_hours: float
    antecedent_rain_7d_mm: float | None = None
    amc_condition: str
    slope_deg: float
    slope_estimated: bool
    hectares_affected: float
    ndvi_pre: float
    ndvi_post: float
    canopy_cover_pre: float
    canopy_cover_post: float
    mannings_n_pre: float
    mannings_n_post: float
    mannings_n_reduction_pct: float
    curve_number_pre: float
    curve_number_post: float
    runoff_depth_pre_mm: float
    runoff_depth_post_mm: float
    velocity_pre_ms: float
    velocity_post_ms: float
    time_of_concentration_pre_min: float
    time_of_concentration_post_min: float
    time_to_peak_pre_hr: float
    time_to_peak_post_hr: float
    runoff_volume_pre_m3: float
    runoff_volume_post_m3: float
    flood_volume_delta_m3: float
    peak_discharge_pre_m3s: float
    peak_discharge_post_m3s: float
    peak_discharge_delta_m3s: float
    risk_tier: str
    downstream_dam: str
    distance_to_dam_km: float
    downstream_barangays: list[str] = Field(default_factory=list)
    downstream_flow_line: dict[str, Any] | None = None
    centroid: HydrologyCentroid


class HydrologySimulationProperties(BaseModel):
    """GeoJSON Feature properties for a runoff simulation record."""

    model_config = ConfigDict(from_attributes=True)

    simulation_id: int | None = None
    event_id: int | None = None
    municipality: str
    scenario_name: str
    scenario_label: str | None = None
    rainfall_mm: float
    duration_hours: float
    antecedent_rain_7d_mm: float | None = None
    amc_condition: str
    slope_deg: float
    slope_estimated: bool
    hectares_affected: float
    canopy_cover_pre: float
    canopy_cover_post: float
    mannings_n_pre: float
    mannings_n_post: float
    mannings_n_reduction_pct: float
    curve_number_pre: float
    curve_number_post: float
    velocity_pre_ms: float
    velocity_post_ms: float
    time_of_concentration_pre_min: float
    time_of_concentration_post_min: float
    runoff_volume_pre_m3: float
    runoff_volume_post_m3: float
    flood_volume_delta_m3: float
    peak_discharge_pre_m3s: float
    peak_discharge_post_m3s: float
    peak_discharge_delta_m3s: float
    risk_tier: str
    downstream_dam: str
    distance_to_dam_km: float
    downstream_barangays: list[str] = Field(default_factory=list)
    downstream_flow_line: dict[str, Any] | None = None
    centroid: HydrologyCentroid
    triggered_by: str
    computed_at: datetime | None = None


class HydrologyFeature(BaseModel):
    """GeoJSON Feature representing a simulated degradation patch."""

    type: Literal["Feature"] = "Feature"
    id: int | str | None = None
    geometry: dict[str, Any]
    properties: HydrologySimulationProperties


class HydrologyFeatureCollectionMetadata(BaseModel):
    """Metadata block attached to the /hydrology/simulations GeoJSON collection."""

    generated_at: datetime
    total_simulations: int
    returned_simulations: int
    municipality_filter: str | None = None
    scenario_filter: str | None = None
    risk_tier_filter: str | None = None
    disclaimer: str


class HydrologyFeatureCollection(BaseModel):
    """GeoJSON FeatureCollection of hydrological runoff simulations."""

    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[HydrologyFeature]
    metadata: HydrologyFeatureCollectionMetadata


class HydrologyEventDossierOut(BaseModel):
    """Detailed runoff dossier for a single event with all 3 monsoon presets."""

    event_id: int
    municipality: str
    persisted: bool
    simulation: HydrologyFeature
    hydraulics: HydrologyHydraulicsOut
    presets: dict[str, HydrologyHydraulicsOut]
    hydrograph: list[HydrographPoint]
    preset_hydrographs: dict[str, list[HydrographPoint]]
    disclaimer: str


class RunoffSimulateRequest(BaseModel):
    """Interactive what-if or event-linked hydrological runoff simulation request."""

    event_id: int | None = None
    hectares_lost: float | None = Field(default=None, gt=0.0, le=100000.0)
    slope_deg: float | None = Field(default=None, ge=0.0, le=85.0)
    ndvi_delta: float | None = Field(default=None, ge=-1.5, le=1.5)
    ndvi_pre: float | None = Field(default=None, ge=-1.0, le=1.0)
    geometry: dict[str, Any] | None = None
    municipality: str | None = None
    scenario_name: str = Field(default="custom", min_length=1, max_length=64)
    rainfall_mm: float = Field(default=200.0, ge=10.0, le=1000.0)
    duration_hours: float = Field(default=6.0, ge=0.5, le=72.0)
    antecedent_rain_7d_mm: float | None = Field(default=None, ge=0.0, le=2000.0)
    persist: bool = False


class HydrologySimulationResultOut(BaseModel):
    """Result payload returned by POST /hydrology/simulate."""

    persisted: bool
    simulation_id: int | None = None
    feature: HydrologyFeature
    hydraulics: HydrologyHydraulicsOut
    hydrograph: list[HydrographPoint]
    disclaimer: str


class HydrologyMunicipalityBreakdown(BaseModel):
    """Per-municipality summary metrics for persisted runoff simulations."""

    municipality: str
    simulation_count: int
    total_flood_volume_delta_m3: float
    mean_mannings_n_reduction_pct: float
    critical_count: int
    high_count: int


class HydrologySummaryOut(BaseModel):
    """Aggregate hydrological impact metrics across persisted simulations."""

    total_simulations: int
    total_events_simulated: int
    total_flood_volume_delta_m3: float
    mean_flood_volume_delta_m3: float
    mean_mannings_n_reduction_pct: float
    max_peak_discharge_delta_m3s: float
    by_risk_tier: dict[str, int]
    by_municipality: list[HydrologyMunicipalityBreakdown]
    highest_risk_event: HydrologyFeature | None = None
    disclaimer: str
