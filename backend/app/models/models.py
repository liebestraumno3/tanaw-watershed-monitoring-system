"""
Matches TANAW_Complete_Documentation §2.2 Data Models exactly.
One table per row in that spec's table — keep this file, the Pydantic
schemas in app/schemas/, and the frontend TS interfaces in lockstep.
"""
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    ForeignKey,
    Enum,
    ARRAY,
    Boolean,
    Text,
    JSON,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship
from geoalchemy2 import Geometry
from datetime import datetime, timezone

from app.db.base import Base
from app.core.enums import (
    Municipality,
    DetectorLayer,
    EventStatus,
    AlertSeverity,
    AlertStatus,
    ProcessingStatus,
    Office,
    ThreatTier,
    CorridorType,
    RunoffRiskTier,
    EnvironmentalAlertType,
)


class WatershedBoundary(Base):
    __tablename__ = "watershed_boundary"
    id = Column(Integer, primary_key=True)
    geometry = Column(Geometry("POLYGON", srid=4326), nullable=False)
    proclamation_ref = Column(String, nullable=False)
    municipality = Column(ARRAY(Enum(Municipality)), nullable=False)


class MunicipalityBoundary(Base):
    __tablename__ = "municipality_boundaries"
    id = Column(Integer, primary_key=True)
    municipality = Column(Enum(Municipality), nullable=False, index=True)
    name = Column(String, nullable=False)
    geometry = Column(Geometry("POLYGON", srid=4326), nullable=False)


class NdviScene(Base):
    __tablename__ = "ndvi_scenes"
    id = Column(Integer, primary_key=True)
    capture_date = Column(DateTime, nullable=False)
    source = Column(String, nullable=False)  # "sentinel-2" | "landsat"
    cloud_cover_pct = Column(Float, nullable=False)
    geometry = Column(Geometry("POLYGON", srid=4326), nullable=False)
    raster_ref = Column(String, nullable=False)
    processing_status = Column(Enum(ProcessingStatus), nullable=False, default=ProcessingStatus.PENDING)

    events = relationship("DegradationEvent", back_populates="scene")


class ProcessingJob(Base):
    __tablename__ = "processing_jobs"
    id = Column(String, primary_key=True)
    idempotency_key = Column(String, nullable=False, unique=True)
    status = Column(Enum(ProcessingStatus), nullable=False, default=ProcessingStatus.PENDING)
    date_start = Column(String, nullable=False)
    date_end = Column(String, nullable=False)
    historical_date_start = Column(String, nullable=True)
    historical_date_end = Column(String, nullable=True)
    cloud_pct = Column(Float, nullable=False)
    min_pixel_area = Column(Integer, nullable=False)
    retry_count = Column(Integer, nullable=False, default=0)
    max_retries = Column(Integer, nullable=False, default=3)
    started_at = Column(DateTime, nullable=True)
    trigger_source = Column(String, nullable=False, default="manual")
    scene_id = Column(Integer, ForeignKey("ndvi_scenes.id"), nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )
    updated_at = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )


class DegradationEvent(Base):
    __tablename__ = "degradation_events"
    id = Column(Integer, primary_key=True)
    scene_id = Column(Integer, ForeignKey("ndvi_scenes.id"), nullable=False)
    geometry = Column(Geometry("POLYGON", srid=4326), nullable=False)
    hectares_lost = Column(Float, nullable=False)
    ndvi_delta = Column(Float, nullable=False)
    detector_layer = Column(Enum(DetectorLayer), nullable=False)
    confidence_score = Column(Float, nullable=False)
    status = Column(Enum(EventStatus), nullable=False, default=EventStatus.NEW)
    reviewed = Column(Boolean, nullable=False, default=False)
    feature_snapshot = Column(JSON, nullable=True)
    slope_deg = Column(Float, nullable=True)
    elevation_m = Column(Float, nullable=True)
    rainfall_7d_mm = Column(Float, nullable=True)
    rainfall_30d_mm = Column(Float, nullable=True)
    compound_hazard_score = Column(Float, nullable=True)
    thermal_hotspot_detected = Column(Boolean, nullable=True)
    embedding_drift_score = Column(Float, nullable=True)
    evidence_image_path = Column(String, nullable=True)

    scene = relationship("NdviScene", back_populates="events")
    alerts = relationship("Alert", back_populates="event")
    notification_logs = relationship("NotificationLog", back_populates="event")
    runoff_simulations = relationship(
        "RunoffSimulation", back_populates="event", passive_deletes=True
    )
    environmental_risk_alerts = relationship(
        "EnvironmentalRiskAlert", back_populates="event", passive_deletes=True
    )


class DamLevel(Base):
    __tablename__ = "dam_levels"
    id = Column(Integer, primary_key=True)
    dam_name = Column(String, nullable=False)
    reading_date = Column(DateTime, nullable=False)
    level_m = Column(Float, nullable=False)
    source_url = Column(String, nullable=False)


class FloodReport(Base):
    __tablename__ = "flood_reports"
    id = Column(Integer, primary_key=True)
    barangay = Column(String, nullable=False)
    municipality = Column(Enum(Municipality), nullable=False)
    report_date = Column(DateTime, nullable=False)
    flood_depth_ft = Column(Float, nullable=True)
    source_url = Column(String, nullable=False)


class Alert(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True)
    event_id = Column(Integer, ForeignKey("degradation_events.id"), nullable=False)
    municipality = Column(Enum(Municipality), nullable=False)
    severity = Column(Enum(AlertSeverity), nullable=False)
    generated_at = Column(DateTime, nullable=False)
    correlated_dam_ids = Column(ARRAY(Integer), nullable=False, default=[])
    correlated_flood_ids = Column(ARRAY(Integer), nullable=False, default=[])
    notified_at = Column(DateTime, nullable=True)
    status = Column(Enum(AlertStatus), nullable=False, default=AlertStatus.PENDING)

    event = relationship("DegradationEvent", back_populates="alerts")


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    office = Column(Enum(Office), nullable=False)
    municipality = Column(Enum(Municipality), nullable=True)  # null = province-wide (PDRRMO/DENR)
    email = Column(String, unique=True, nullable=False)
    phone = Column(String, nullable=True)
    role = Column(String, nullable=False, default="viewer")  # "admin" | "viewer"
    hashed_password = Column(String, nullable=False)


class NotificationLog(Base):
    __tablename__ = "notification_logs"
    id = Column(Integer, primary_key=True)
    event_id = Column(Integer, ForeignKey("degradation_events.id"), nullable=False)
    channel = Column(String, nullable=False)  # "sms" | "email" | "in_app"
    content = Column(Text, nullable=False)
    simulated = Column(Boolean, nullable=False, default=True)
    sent_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    event = relationship("DegradationEvent", back_populates="notification_logs")


class AccessCorridor(Base):
    __tablename__ = "access_corridors"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False, unique=True)
    corridor_type = Column(Enum(CorridorType), nullable=False, index=True)
    municipality = Column(Enum(Municipality), nullable=True, index=True)
    access_weight = Column(Float, nullable=False, default=1.0)
    geometry = Column(Geometry("LINESTRING", srid=4326), nullable=False)
    source = Column(String, nullable=False, default="namria_osm_reference")
    created_at = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )


class ThreatZone(Base):
    __tablename__ = "threat_zones"
    id = Column(Integer, primary_key=True)
    cell_id = Column(String, nullable=False, index=True)
    cell_size_m = Column(Integer, nullable=False, default=500, index=True)
    municipality = Column(Enum(Municipality), nullable=True, index=True)
    geometry = Column(Geometry("POLYGON", srid=4326), nullable=False)
    centroid_lat = Column(Float, nullable=False)
    centroid_lon = Column(Float, nullable=False)
    threat_score = Column(Float, nullable=False, index=True)
    threat_tier = Column(Enum(ThreatTier), nullable=False, index=True)
    road_proximity_score = Column(Float, nullable=False)
    clearing_proximity_score = Column(Float, nullable=False)
    slope_accessibility_score = Column(Float, nullable=False)
    edge_thinning_score = Column(Float, nullable=False)
    distance_to_road_m = Column(Float, nullable=True)
    distance_to_clearing_m = Column(Float, nullable=True)
    slope_deg = Column(Float, nullable=True)
    dominant_driver = Column(String, nullable=False)
    model_version = Column(String, nullable=False, default="threat-matrix-v1")
    computed_at = Column(
        DateTime,
        nullable=False,
        index=True,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )

    __table_args__ = (
        UniqueConstraint("cell_id", "cell_size_m", name="uq_threat_zones_cell_size"),
    )


class RunoffSimulation(Base):
    __tablename__ = "runoff_simulations"
    id = Column(Integer, primary_key=True)
    event_id = Column(
        Integer,
        ForeignKey("degradation_events.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    municipality = Column(Enum(Municipality), nullable=False, index=True)
    scenario_name = Column(String, nullable=False, default="habagat_heavy")
    rainfall_mm = Column(Float, nullable=False)
    duration_hours = Column(Float, nullable=False)
    antecedent_rain_7d_mm = Column(Float, nullable=True)
    slope_deg = Column(Float, nullable=False)
    slope_estimated = Column(Boolean, nullable=False, default=False)
    hectares_affected = Column(Float, nullable=False)
    canopy_cover_pre = Column(Float, nullable=False)
    canopy_cover_post = Column(Float, nullable=False)
    mannings_n_pre = Column(Float, nullable=False)
    mannings_n_post = Column(Float, nullable=False)
    curve_number_pre = Column(Float, nullable=False)
    curve_number_post = Column(Float, nullable=False)
    velocity_pre_ms = Column(Float, nullable=False)
    velocity_post_ms = Column(Float, nullable=False)
    time_of_concentration_pre_min = Column(Float, nullable=False)
    time_of_concentration_post_min = Column(Float, nullable=False)
    runoff_volume_pre_m3 = Column(Float, nullable=False)
    runoff_volume_post_m3 = Column(Float, nullable=False)
    flood_volume_delta_m3 = Column(Float, nullable=False, index=True)
    peak_discharge_pre_m3s = Column(Float, nullable=False)
    peak_discharge_post_m3s = Column(Float, nullable=False)
    peak_discharge_delta_m3s = Column(Float, nullable=False)
    risk_tier = Column(Enum(RunoffRiskTier), nullable=False, index=True)
    downstream_dam = Column(String, nullable=False)
    distance_to_dam_km = Column(Float, nullable=False)
    downstream_barangays = Column(JSON, nullable=False, default=list)
    geometry = Column(Geometry("POLYGON", srid=4326), nullable=False)
    flow_path_geojson = Column(JSON, nullable=True)
    triggered_by = Column(String, nullable=False, default="rf_auto")
    computed_at = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )

    __table_args__ = (
        UniqueConstraint("event_id", "scenario_name", name="uq_runoff_sim_event_scenario"),
    )

    event = relationship("DegradationEvent", back_populates="runoff_simulations")


class EnvironmentalRiskAlert(Base):
    __tablename__ = "environmental_risk_alerts"
    id = Column(Integer, primary_key=True)
    event_id = Column(
        Integer,
        ForeignKey("degradation_events.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    alert_id = Column(
        Integer,
        ForeignKey("alerts.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    alert_type = Column(Enum(EnvironmentalAlertType), nullable=False, index=True)
    municipality = Column(Enum(Municipality), nullable=False, index=True)
    severity = Column(Enum(AlertSeverity), nullable=False, index=True)
    risk_level = Column(String, nullable=False)
    status = Column(Enum(AlertStatus), nullable=False, default=AlertStatus.PENDING, index=True)
    slope_deg = Column(Float, nullable=False)
    hectares_lost = Column(Float, nullable=False)
    ndvi_delta = Column(Float, nullable=False)
    rainfall_7d_mm = Column(Float, nullable=True)
    landslide_susceptibility_index = Column(Float, nullable=False)
    soil_loss_t_ha_yr = Column(Float, nullable=False)
    title = Column(String, nullable=False)
    summary = Column(Text, nullable=False)
    recommended_actions = Column(JSON, nullable=False, default=list)
    geometry = Column(Geometry("POLYGON", srid=4326), nullable=False)
    generated_at = Column(
        DateTime,
        nullable=False,
        index=True,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )
    acknowledged_at = Column(DateTime, nullable=True)

    __table_args__ = (
        UniqueConstraint("event_id", "alert_type", name="uq_env_risk_alert_event_type"),
    )

    event = relationship("DegradationEvent", back_populates="environmental_risk_alerts")


class MicroclimateReport(Base):
    __tablename__ = "microclimate_reports"
    id = Column(Integer, primary_key=True)
    cluster_hash = Column(String, nullable=False, unique=True)
    municipality = Column(Enum(Municipality), nullable=False, index=True)
    geometry = Column(Geometry("GEOMETRY", srid=4326), nullable=False)
    event_ids = Column(JSON, nullable=False)
    event_count = Column(Integer, nullable=False)
    total_hectares_lost = Column(Float, nullable=False)
    persistence_days = Column(Float, nullable=False)
    qualification_basis = Column(String, nullable=False)
    first_detected_at = Column(DateTime, nullable=False)
    last_detected_at = Column(DateTime, nullable=False)
    mean_ndvi_before = Column(Float, nullable=False)
    mean_ndvi_after = Column(Float, nullable=False)
    mean_ndvi_delta = Column(Float, nullable=False)
    emissivity_before = Column(Float, nullable=False)
    emissivity_after = Column(Float, nullable=False)
    baseline_lst_c = Column(Float, nullable=False)
    observed_lst_c = Column(Float, nullable=False)
    lst_increase_c = Column(Float, nullable=False, index=True)
    thermal_source = Column(String, nullable=False)
    fire_thermal_co_occurrence = Column(Boolean, nullable=False, default=False)
    severity = Column(Enum(AlertSeverity), nullable=False, index=True)
    degradation_tier = Column(String, nullable=False)
    title = Column(String, nullable=False)
    summary = Column(Text, nullable=False)
    metrics_json = Column(JSON, nullable=True)
    generated_at = Column(
        DateTime,
        nullable=False,
        index=True,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    )
