"""
Matches TANAW_Complete_Documentation §2.2 Data Models exactly.
One table per row in that spec's table — keep this file, the Pydantic
schemas in app/schemas/, and the frontend TS interfaces in lockstep.
"""
from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Enum, ARRAY
from sqlalchemy.orm import relationship
from geoalchemy2 import Geometry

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

    scene = relationship("NdviScene", back_populates="events")
    alerts = relationship("Alert", back_populates="event")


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
