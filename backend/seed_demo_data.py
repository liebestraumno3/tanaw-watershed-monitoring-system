"""Seed comprehensive, realistic demo data for TANAW defense and testing.

Populates:
1. Official Angat Proclamation watershed boundary (~62,400 ha polygon, Proc. No. 391/712).
2. Historical 60-day NWRB/PAGASA Angat Dam water level trends (baseline vs. critical drops).
3. Downstream Ipo and Bustos Dam levels.
4. NDRRMC Bulacan flood incident reports across Norzagaray, DRT, and San Jose del Monte.
5. Standard role-scoped demo accounts (pdrrmo, municipal_drrmo, denr).
6. Demo scenes, degradation events (tagged BOTH layer), and correlated alerts.

Idempotent: safe to run multiple times against both SQLite and PostgreSQL.
Usage:
    cd backend
    python seed_demo_data.py
    # or from project root:
    python backend/seed_demo_data.py
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Add backend and ml directories to sys.path
backend_dir = Path(__file__).resolve().parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
for ml_candidate in (Path("/ml"), backend_dir.parent / "ml"):
    if ml_candidate.is_dir() and str(ml_candidate) not in sys.path:
        sys.path.insert(0, str(ml_candidate))
        break

from geoalchemy2.shape import from_shape
from ingestion.angat_watershed import ANGAT_WATERSHED_COORDINATES
from shapely.geometry import Polygon, box

from app.core.enums import (
    AlertSeverity,
    AlertStatus,
    DetectorLayer,
    EventStatus,
    Municipality,
    Office,
    ProcessingStatus,
)
from app.core.security import hash_password
from app.db.base import Base
from app.db.session import SessionLocal, engine
from app.models.models import (
    AccessCorridor,
    Alert,
    DamLevel,
    DegradationEvent,
    FloodReport,
    MunicipalityBoundary,
    NdviScene,
    User,
    WatershedBoundary,
)
from app.services.correlation import compute_compound_hazard_score, correlate_event
from app.services.ml_persistence import (
    bootstrap_reference_boundaries,
    upsert_municipality_boundaries,
    upsert_watershed_boundary,
)
from app.services.spatial_utils import upsert_access_corridors

DEFAULT_PASSWORD = os.getenv("DEMO_PASSWORD", "Tanaw@2026!")


def seed_watershed_boundary(db) -> WatershedBoundary:
    """Seed or update the official Angat Proclamation watershed boundary polygon."""
    return upsert_watershed_boundary(db)


def seed_municipality_boundaries(db) -> list[MunicipalityBoundary]:
    """Seed or update Angat sector polygons for Norzagaray, DRT, and SJDM."""
    return upsert_municipality_boundaries(db)


def seed_reference_boundaries(db) -> tuple[WatershedBoundary, list[MunicipalityBoundary]]:
    """Idempotently seed both watershed_boundary and municipality_boundaries."""
    return bootstrap_reference_boundaries(db)


def seed_access_corridors(db) -> list[AccessCorridor]:
    """Idempotently seed Angat perimeter road and logging access corridors."""
    return upsert_access_corridors(db)


def seed_dam_levels(db) -> int:
    """Seed 60-day historical time-series of dam readings for Angat, Ipo, and Bustos."""
    now = datetime.now(timezone.utc).replace(hour=6, minute=0, second=0, microsecond=0, tzinfo=None)
    source_url = "https://www.pagasa.dost.gov.ph/weather/flood-warning#dam-status"

    # Avoid duplicate daily entries if already seeded
    existing_count = db.query(DamLevel).count()
    if existing_count >= 60:
        return existing_count

    # Angat Dam: Normal High Water Level (NHWL) is 210.0m - 212.0m.
    # We model a realistic 60-day curve:
    # Days -60 to -35: Healthy normal baseline (~212.4m -> ~210.5m)
    # Days -34 to -12: Severe dry/drawdown period dropping to 204.2m with sudden day drops >= 0.5m
    # Days -11 to 0: Recent stabilization / recovery (~205.0m -> ~207.5m)
    readings: list[DamLevel] = []
    current_level = 212.40

    for day_offset in range(60, -1, -1):
        reading_date = now - timedelta(days=day_offset)

        # Skip if reading already exists for this dam on this date
        exists = (
            db.query(DamLevel)
            .filter(DamLevel.dam_name == "Angat", DamLevel.reading_date == reading_date)
            .first()
        )
        if exists is not None:
            continue

        if day_offset > 35:
            # Gentle normal fluctuation
            delta = 0.05 if day_offset % 3 == 0 else -0.08
        elif 12 <= day_offset <= 35:
            # Drawdown period with notable step drops
            if day_offset in (30, 24, 18, 14):
                delta = -0.75  # Trigger drop >= 0.5m for correlation
            else:
                delta = -0.18
        else:
            # Recovery
            delta = 0.22 if day_offset % 2 == 0 else -0.05

        current_level = round(max(198.0, min(214.0, current_level + delta)), 2)
        readings.append(
            DamLevel(
                dam_name="Angat",
                reading_date=reading_date,
                level_m=current_level,
                source_url=source_url,
            )
        )

    # Downstream Ipo and Bustos Dams (last 14 days)
    for day_offset in range(14, -1, -1):
        reading_date = now - timedelta(days=day_offset)

        if not db.query(DamLevel).filter(DamLevel.dam_name == "Ipo", DamLevel.reading_date == reading_date).first():
            ipo_level = round(100.40 + (0.15 if day_offset % 2 == 0 else -0.10), 2)
            readings.append(
                DamLevel(
                    dam_name="Ipo",
                    reading_date=reading_date,
                    level_m=ipo_level,
                    source_url=source_url,
                )
            )

        if not db.query(DamLevel).filter(DamLevel.dam_name == "Bustos", DamLevel.reading_date == reading_date).first():
            bustos_level = round(17.20 + (0.10 if day_offset % 3 == 0 else -0.05), 2)
            readings.append(
                DamLevel(
                    dam_name="Bustos",
                    reading_date=reading_date,
                    level_m=bustos_level,
                    source_url=source_url,
                )
            )

    if readings:
        db.add_all(readings)
        db.commit()

    return db.query(DamLevel).count()


def seed_flood_reports(db) -> int:
    """Seed official NDRRMC Bulacan flood incident reports."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    source_url = "https://ndrrmc.gov.ph/situational-reports/bulacan-flashflood-monitoring"

    incidents = [
        # Norzagaray
        ("Bigte", Municipality.NORZAGARAY, now - timedelta(days=18), 2.5),
        ("San Mateo", Municipality.NORZAGARAY, now - timedelta(days=14), 3.0),
        ("Matictic", Municipality.NORZAGARAY, now - timedelta(days=8), 1.8),
        ("Poblacion", Municipality.NORZAGARAY, now - timedelta(days=4), 1.2),
        # Doña Remedios Trinidad (DRT)
        ("Sapang Bulak", Municipality.DRT, now - timedelta(days=22), 2.0),
        ("Camachin", Municipality.DRT, now - timedelta(days=15), 3.5),
        ("Kalawakan", Municipality.DRT, now - timedelta(days=10), 2.2),
        ("Bayabas", Municipality.DRT, now - timedelta(days=5), 1.5),
        # San Jose del Monte
        ("Kaypian", Municipality.SAN_JOSE_DEL_MONTE, now - timedelta(days=20), 2.0),
        ("Tungkong Mangga", Municipality.SAN_JOSE_DEL_MONTE, now - timedelta(days=13), 2.8),
        ("Muzon", Municipality.SAN_JOSE_DEL_MONTE, now - timedelta(days=7), 3.2),
        ("Graceville", Municipality.SAN_JOSE_DEL_MONTE, now - timedelta(days=2), 1.6),
    ]

    added = 0
    for brgy, mun, report_date, depth in incidents:
        existing = (
            db.query(FloodReport)
            .filter(FloodReport.barangay == brgy, FloodReport.municipality == mun)
            .first()
        )
        if existing is None:
            db.add(
                FloodReport(
                    barangay=brgy,
                    municipality=mun,
                    report_date=report_date,
                    flood_depth_ft=depth,
                    source_url=source_url,
                )
            )
            added += 1

    if added > 0:
        db.commit()

    return db.query(FloodReport).count()


def seed_users(db, password: str = DEFAULT_PASSWORD) -> list[User]:
    """Seed standard role-scoped demo accounts with bcrypt password hashes."""
    hashed = hash_password(password)

    user_specs = [
        {
            "email": "pdrrmo@tanaw.gov.ph",
            "name": "Bulacan PDRRMO Operations Chief",
            "office": Office.PDRRMO,
            "municipality": None,
            "role": "admin",
            "phone": "+63-917-111-2222",
        },
        {
            "email": "drrmo.norzagaray@tanaw.gov.ph",
            "name": "Norzagaray MDRRMO Officer",
            "office": Office.DRRMO,
            "municipality": Municipality.NORZAGARAY,
            "role": "admin",
            "phone": "+63-918-333-4444",
        },
        {
            "email": "drrmo.drt@tanaw.gov.ph",
            "name": "Doña Remedios Trinidad MDRRMO Officer",
            "office": Office.DRRMO,
            "municipality": Municipality.DRT,
            "role": "admin",
            "phone": "+63-919-555-6666",
        },
        {
            "email": "drrmo.sjdm@tanaw.gov.ph",
            "name": "San Jose del Monte CDRRMO Officer",
            "office": Office.DRRMO,
            "municipality": Municipality.SAN_JOSE_DEL_MONTE,
            "role": "admin",
            "phone": "+63-920-777-8888",
        },
        {
            "email": "denr@tanaw.gov.ph",
            "name": "DENR CENRO Protected Area Superintendent",
            "office": Office.DENR,
            "municipality": None,
            "role": "admin",
            "phone": "+63-921-999-0000",
        },
        # General backward-compatible local account
        {
            "email": "demo@tanaw.example.com",
            "name": "TANAW Demo Administrator",
            "office": Office.PDRRMO,
            "municipality": None,
            "role": "admin",
            "phone": "+63-900-000-0000",
        },
    ]

    persisted_users: list[User] = []
    for spec in user_specs:
        user = db.query(User).filter(User.email == spec["email"]).first()
        if user is None:
            user = User(
                email=spec["email"],
                name=spec["name"],
                office=spec["office"],
                municipality=spec["municipality"],
                role=spec["role"],
                phone=spec["phone"],
                hashed_password=hashed,
            )
            db.add(user)
        else:
            user.name = spec["name"]
            user.office = spec["office"]
            user.municipality = spec["municipality"]
            user.role = spec["role"]
            user.phone = spec["phone"]
            user.hashed_password = hashed
        persisted_users.append(user)

    db.commit()
    for u in persisted_users:
        db.refresh(u)
    return persisted_users


def seed_demo_events_and_alerts(db) -> int:
    """Ensure realistic degradation events and correlated alerts exist for defense UI testing."""
    existing_events = db.query(DegradationEvent).count()
    if existing_events >= 5:
        return existing_events

    now = datetime.now(timezone.utc).replace(tzinfo=None)

    # 1. Create or retrieve demo scene
    scene = db.query(NdviScene).filter(NdviScene.source == "sentinel-2-demo").first()
    if scene is None:
        scene = NdviScene(
            capture_date=now - timedelta(days=7),
            source="sentinel-2-demo",
            cloud_cover_pct=2.4,
            geometry=from_shape(Polygon(ANGAT_WATERSHED_COORDINATES), srid=4326),
            raster_ref="s2://demo-angat-scene-2026.tif",
            processing_status=ProcessingStatus.COMPLETE,
        )
        db.add(scene)
        db.commit()
        db.refresh(scene)

    # 2. Add realistic degradation events inside watershed forest zones
    demo_events = [
        {
            "box": (121.050, 14.920, 121.055, 14.924),
            "hectares": 2.45,
            "delta_ndvi": -0.420,
            "layer": DetectorLayer.BOTH,
            "confidence": 0.945,
            "mun": Municipality.NORZAGARAY,
            "slope_deg": 14.5,
            "elevation_m": 185.0,
            "rainfall_7d_mm": 82.0,
            "rainfall_30d_mm": 245.0,
        },
        {
            "box": (121.080, 14.960, 121.086, 14.965),
            "hectares": 3.80,
            "delta_ndvi": -0.510,
            "layer": DetectorLayer.BOTH,
            "confidence": 0.990,
            "mun": Municipality.NORZAGARAY,
            "slope_deg": 22.5,
            "elevation_m": 290.0,
            "rainfall_7d_mm": 96.0,
            "rainfall_30d_mm": 280.0,
        },
        {
            "box": (121.140, 15.020, 121.144, 15.025),
            "hectares": 1.65,
            "delta_ndvi": -0.380,
            "layer": DetectorLayer.BOTH,
            "confidence": 0.885,
            "mun": Municipality.DRT,
            "slope_deg": 31.8,
            "elevation_m": 410.0,
            "rainfall_7d_mm": 78.0,
            "rainfall_30d_mm": 260.0,
        },
        {
            "box": (121.180, 15.040, 121.185, 15.044),
            "hectares": 4.20,
            "delta_ndvi": -0.560,
            "layer": DetectorLayer.BOTH,
            "confidence": 0.975,
            "mun": Municipality.DRT,
            "slope_deg": 36.4,
            "elevation_m": 485.0,
            "rainfall_7d_mm": 128.0,
            "rainfall_30d_mm": 340.0,
        },
        {
            "box": (121.010, 14.860, 121.014, 14.864),
            "hectares": 1.10,
            "delta_ndvi": -0.220,
            "layer": DetectorLayer.RULE_BASED,
            "confidence": 0.720,
            "mun": Municipality.SAN_JOSE_DEL_MONTE,
            "slope_deg": 9.2,
            "elevation_m": 125.0,
            "rainfall_7d_mm": 68.0,
            "rainfall_30d_mm": 210.0,
        },
    ]

    for item in demo_events:
        minx, miny, maxx, maxy = item["box"]
        poly = box(minx, miny, maxx, maxy)
        compound_hazard = compute_compound_hazard_score(
            hectares_lost=item["hectares"],
            slope_deg=item["slope_deg"],
            rainfall_7d_mm=item["rainfall_7d_mm"],
        )
        event = DegradationEvent(
            scene_id=scene.id,
            geometry=from_shape(poly, srid=4326),
            hectares_lost=item["hectares"],
            ndvi_delta=item["delta_ndvi"],
            detector_layer=item["layer"],
            confidence_score=item["confidence"],
            status=EventStatus.NEW,
            reviewed=False,
            slope_deg=item["slope_deg"],
            elevation_m=item["elevation_m"],
            rainfall_7d_mm=item["rainfall_7d_mm"],
            rainfall_30d_mm=item["rainfall_30d_mm"],
            compound_hazard_score=compound_hazard,
        )
        db.add(event)
        db.flush()

        # Run correlation service to link dam drops and flood reports
        try:
            correlate_event(db, event, item["mun"])
        except Exception:
            pass

    db.commit()
    return db.query(DegradationEvent).count()


def main() -> None:
    print("==================================================================")
    print("   TANAW Comprehensive Realistic Demo Seed Script")
    print("==================================================================")

    # 1. Initialize schema
    print("\n[1/5] Ensuring DB schema tables exist...")
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    try:
        # 2. Seed Watershed & Municipality Boundaries
        print("[2/5] Seeding official Angat Watershed & municipality boundaries...")
        boundary, mun_boundaries = seed_reference_boundaries(db)
        print(f"      OK -> {boundary.proclamation_ref}")
        raw_muns = boundary.municipality
        if isinstance(raw_muns, str):
            import json
            try:
                raw_muns = json.loads(raw_muns)
            except Exception:
                raw_muns = [raw_muns]
        print(f"      Municipalities: {[m.value if hasattr(m, 'value') else str(m) for m in raw_muns]}")
        print(
            f"      OK -> {len(mun_boundaries)} MunicipalityBoundary polygons "
            f"({', '.join(mb.name for mb in mun_boundaries)})"
        )
        corridors = seed_access_corridors(db)
        print(f"      OK -> {len(corridors)} AccessCorridor perimeter lines")

        # 3. Seed Dam Levels & Floods
        print("[3/5] Seeding NWRB/PAGASA Dam water levels & NDRRMC Floods...")
        dam_count = seed_dam_levels(db)
        flood_count = seed_flood_reports(db)
        print(f"      OK -> {dam_count} total DamLevel records (Angat 60-day series, Ipo, Bustos)")
        print(f"      OK -> {flood_count} total FloodReport records across Norzagaray, DRT, and SJDM")

        # 4. Seed Demo Users
        print(f"[4/5] Seeding standard role-scoped demo accounts (default password: '{DEFAULT_PASSWORD}')...")
        users = seed_users(db, DEFAULT_PASSWORD)
        for u in users:
            mun_str = u.municipality.value if u.municipality else "Province-wide"
            print(f"      User: {u.email:<32} | Office: {u.office.value:<10} | Scope: {mun_str:<15} | Role: {u.role}")

        # 5. Seed Events & Correlated Alerts
        print("[5/5] Ensuring sample DegradationEvents and correlated Alerts exist...")
        event_count = seed_demo_events_and_alerts(db)
        alert_count = db.query(Alert).count()
        print(f"      OK -> {event_count} DegradationEvents persisted")
        print(f"      OK -> {alert_count} Correlated Alerts generated")

        print("\n==================================================================")
        print("   SEEDING COMPLETED SUCCESSFULLY!")
        print("   Login with any account using password:", DEFAULT_PASSWORD)
        print("==================================================================")

    finally:
        db.close()


if __name__ == "__main__":
    main()
