"""
Matches TANAW_Complete_Documentation §2.2 Data Models exactly.
One table per row in that spec's table — keep this file, the Pydantic
schemas in app/schemas/, and the frontend TS interfaces in lockstep.
"""
from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Enum, ARRAY, Boolean, Text, JSON
from sqlalchemy.orm import relationship
from geoalchemy2 import Geometry
from datetime import datetime, timezone

from app.db.base import Base
from app.core.enums import (
    Municipality, DetectorLayer, EventStatus, AlertSeverity,
    AlertStatus, ProcessingStatus, Office,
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
