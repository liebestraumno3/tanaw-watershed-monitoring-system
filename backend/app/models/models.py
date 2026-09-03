"""
Core tables. Matches Full Paper §3.3 (Data Sources) and the entities
implied by the UI/UX Cheatsheet screens 2, 5, 6, 7.
Uses PostGIS (GeoAlchemy2) for anything with a location.
"""
from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Enum, Boolean
from sqlalchemy.orm import relationship
from geoalchemy2 import Geometry
import enum

from app.db.base import Base


class UserRole(str, enum.Enum):
    PDRRMO = "pdrrmo"
    MUNICIPAL_DRRMO = "municipal_drrmo"
    DENR = "denr"


class Municipality(str, enum.Enum):
    NORZAGARAY = "norzagaray"
    DRT = "drt"
    SAN_JOSE_DEL_MONTE = "san_jose_del_monte"


class DetectorLayer(str, enum.Enum):
    RULE_BASED = "rule_based"
    RANDOM_FOREST = "random_forest"
    BOTH = "both"


class Severity(str, enum.Enum):
    NORMAL = "normal"
    WATCH = "watch"
    ELEVATED = "elevated"


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    email = Column(String, unique=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    role = Column(Enum(UserRole), nullable=False)
    municipality = Column(Enum(Municipality), nullable=True)  # scoped for municipal_drrmo only


class Event(Base):
    """A single flagged vegetation-loss event — Screen 5 (Alert Detail)."""
    __tablename__ = "events"
    id = Column(Integer, primary_key=True)
    municipality = Column(Enum(Municipality), nullable=False)
    geom = Column(Geometry("POLYGON", srid=4326), nullable=False)  # affected patch
    detected_start = Column(DateTime, nullable=False)
    detected_end = Column(DateTime, nullable=False)
    hectares = Column(Float, nullable=False)
    ndvi_delta = Column(Float, nullable=False)
    confidence_score = Column(Float, nullable=False)
    detector_layer = Column(Enum(DetectorLayer), nullable=False)
    severity = Column(Enum(Severity), nullable=False)
    reviewed = Column(Boolean, default=False)
    low_confidence = Column(Boolean, default=False)

    dam_correlations = relationship("DamCorrelation", back_populates="event")
    flood_correlations = relationship("FloodCorrelation", back_populates="event")


class DamReading(Base):
    """PDRRMO-reported dam water level (Full Paper §3.3)."""
    __tablename__ = "dam_readings"
    id = Column(Integer, primary_key=True)
    dam_name = Column(String, nullable=False)  # Angat / Ipo / Bustos
    level_m = Column(Float, nullable=False)
    reading_time = Column(DateTime, nullable=False)
    source_url = Column(String, nullable=False)  # traceability, per §3.3


class FloodReport(Base):
    """Barangay/municipal DRRMO flood incident report (Full Paper §3.3)."""
    __tablename__ = "flood_reports"
    id = Column(Integer, primary_key=True)
    municipality = Column(Enum(Municipality), nullable=False)
    reported_at = Column(DateTime, nullable=False)
    source_url = Column(String, nullable=False)


class DamCorrelation(Base):
    """Links an Event to a DamReading trend — Screen 5 cross-reference panel."""
    __tablename__ = "dam_correlations"
    id = Column(Integer, primary_key=True)
    event_id = Column(Integer, ForeignKey("events.id"), nullable=False)
    dam_reading_id = Column(Integer, ForeignKey("dam_readings.id"), nullable=False)
    delta_m = Column(Float, nullable=False)
    days = Column(Integer, nullable=False)

    event = relationship("Event", back_populates="dam_correlations")


class FloodCorrelation(Base):
    __tablename__ = "flood_correlations"
    id = Column(Integer, primary_key=True)
    event_id = Column(Integer, ForeignKey("events.id"), nullable=False)
    flood_report_id = Column(Integer, ForeignKey("flood_reports.id"), nullable=False)

    event = relationship("Event", back_populates="flood_correlations")


class NotificationLog(Base):
    """Screen 7 — simulation only, never a live send (Full Paper §1.4 Scope)."""
    __tablename__ = "notification_logs"
    id = Column(Integer, primary_key=True)
    event_id = Column(Integer, ForeignKey("events.id"), nullable=False)
    channel = Column(String, nullable=False)  # "sms" | "email"
    sent_at = Column(DateTime, nullable=False)
    simulated = Column(Boolean, default=True, nullable=False)
