"""Pydantic v2 schemas for Automated Micro-Climate & Erosion/Landslide Risk Alerts."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import AlertStatus


class CentroidOut(BaseModel):
    lat: float
    lng: float


class ErosionAlertProperties(BaseModel):
    id: int
    event_id: int
    alert_id: int | None = None
    alert_type: str
    municipality: str
    severity: str
    risk_level: str
    status: str
    slope_deg: float
    hectares_lost: float
    ndvi_delta: float
    rainfall_7d_mm: float | None = None
    landslide_susceptibility_index: float
    soil_loss_t_ha_yr: float
    title: str
    summary: str
    recommended_actions: list[str] = Field(default_factory=list)
    generated_at: datetime
    acknowledged_at: datetime | None = None
    centroid: CentroidOut

    model_config = ConfigDict(from_attributes=True)


class ErosionAlertFeature(BaseModel):
    type: Literal["Feature"] = "Feature"
    id: int
    geometry: dict[str, Any]
    properties: ErosionAlertProperties


class ErosionAlertCollectionMetadata(BaseModel):
    generated_at: datetime
    total_count: int
    returned_count: int
    critical_count: int
    high_count: int
    watch_count: int
    municipality_scope: str | None = None
    model_note: str
    disclaimer: str


class ErosionAlertFeatureCollection(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[ErosionAlertFeature]
    metadata: ErosionAlertCollectionMetadata


class ErosionAlertStatusUpdate(BaseModel):
    status: AlertStatus


class ErosionAlertItemOut(ErosionAlertProperties):
    geometry: dict[str, Any]
    model_note: str
    disclaimer: str

    model_config = ConfigDict(from_attributes=True)


class ErosionEvaluationOut(BaseModel):
    event_id: int
    triggered: bool
    reason: str | None = None
    alert: ErosionAlertItemOut | None = None
    primary_alert_id: int | None = None
    primary_alert_severity: str | None = None
    model_note: str
    disclaimer: str


class MicroclimateReportProperties(BaseModel):
    id: int | None = None
    cluster_hash: str
    municipality: str
    event_ids: list[int]
    event_count: int
    total_hectares_lost: float
    persistence_days: float
    qualification_basis: str
    first_detected_at: datetime
    last_detected_at: datetime
    mean_ndvi_before: float
    mean_ndvi_after: float
    mean_ndvi_delta: float
    emissivity_before: float
    emissivity_after: float
    baseline_lst_c: float
    observed_lst_c: float
    lst_increase_c: float
    thermal_source: str
    fire_thermal_co_occurrence: bool
    severity: str
    degradation_tier: str
    title: str
    summary: str
    metrics: dict[str, Any] | None = None
    generated_at: datetime
    centroid: CentroidOut

    model_config = ConfigDict(from_attributes=True)


class MicroclimateReportFeature(BaseModel):
    type: Literal["Feature"] = "Feature"
    id: int | str
    geometry: dict[str, Any]
    properties: MicroclimateReportProperties


class MicroclimateCollectionMetadata(BaseModel):
    generated_at: datetime
    total_count: int
    returned_count: int
    severe_count: int
    moderate_count: int
    mild_count: int
    persisted: bool | None = None
    municipality_scope: str | None = None
    model_note: str
    disclaimer: str


class MicroclimateReportFeatureCollection(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    features: list[MicroclimateReportFeature]
    metadata: MicroclimateCollectionMetadata


class MicroclimateAnalyzeRequest(BaseModel):
    municipality: str | None = None
    min_patch_hectares: float = Field(5.0, ge=0.1, le=10000.0)
    min_persistence_days: float = Field(30.0, ge=0.0, le=3650.0)
    cluster_eps_m: float = Field(500.0, ge=50.0, le=10000.0)
    landsat_st_b10_dn: float | None = Field(None, gt=0.0)
    reference_st_b10_dn: float | None = Field(None, gt=0.0)
    landsat_b10_dn: float | None = Field(None, gt=0.0)
    reference_b10_dn: float | None = Field(None, gt=0.0)
    sensor: str = "landsat-8"
    persist: bool = True


class MunicipalityEnvironmentalSummary(BaseModel):
    municipality: str
    active_erosion_count: int
    critical_erosion_count: int
    high_erosion_count: int
    watch_erosion_count: int
    microclimate_report_count: int
    severe_microclimate_count: int
    peak_lst_increase_c: float | None = None
    total_degraded_hectares: float = 0.0


class EnvironmentalAlertsSummaryOut(BaseModel):
    active_erosion_count: int
    total_erosion_count: int
    critical_erosion_count: int
    high_erosion_count: int
    watch_erosion_count: int
    max_slope_deg: float | None = None
    max_landslide_susceptibility_index: float | None = None
    max_soil_loss_t_ha_yr: float | None = None
    microclimate_report_count: int
    severe_microclimate_count: int
    moderate_microclimate_count: int
    mild_microclimate_count: int
    peak_lst_increase_c: float | None = None
    total_degraded_hectares: float = 0.0
    by_municipality: list[MunicipalityEnvironmentalSummary]
    model_note: str
    disclaimer: str
