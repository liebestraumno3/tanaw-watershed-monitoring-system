"""
Seed script — wipes existing data and populates a realistic demo dataset.

Run with: python3 seed_data.py

Covers all 3 municipalities, multiple events at different review stages,
30 days of dam readings (so the sparkline/timeline has real shape), a
few flood reports, and 3 test users (1 province-wide, 1 per office type).

⚠️ Destructive — wipes all rows in these tables. Never run against a
real/production database, only local dev.
"""
import sys
from datetime import datetime, timedelta
sys.path.insert(0, '.')

from app.db.session import SessionLocal
from app.models.models import (
    User, WatershedBoundary, NdviScene, DegradationEvent,
    DamLevel, FloodReport, Alert
)
from app.core.enums import (
    Office, Municipality, ProcessingStatus, DetectorLayer,
    EventStatus, AlertSeverity, AlertStatus
)
from app.core.security import hash_password
from app.services.correlation import correlate_event
from geoalchemy2.shape import from_shape
from shapely.geometry import Polygon

db = SessionLocal()

print("Wiping existing data...")
for model in [Alert, DegradationEvent, NdviScene, DamLevel, FloodReport, User, WatershedBoundary]:
    db.query(model).delete()
db.commit()

print("Seeding users...")
users = [
    User(name='PDRRMO Admin', office=Office.PDRRMO, municipality=None,
         email='pdrrmo@test.com', phone='09171234567', role='admin',
         hashed_password=hash_password('testpass123')),
    User(name='DENR Reviewer', office=Office.DENR, municipality=None,
         email='denr@test.com', phone='09171234569', role='admin',
         hashed_password=hash_password('testpass123')),
    User(name='Norzagaray DRRMO', office=Office.DRRMO, municipality=Municipality.NORZAGARAY,
         email='norzagaray@test.com', phone='09171234568', role='viewer',
         hashed_password=hash_password('testpass123')),
    User(name='DRT DRRMO', office=Office.DRRMO, municipality=Municipality.DRT,
         email='drt@test.com', phone='09171234570', role='viewer',
         hashed_password=hash_password('testpass123')),
]
db.add_all(users)

print("Seeding watershed boundary...")
boundary_poly = Polygon([(121.05, 14.90), (121.20, 14.90), (121.20, 15.05), (121.05, 15.05), (121.05, 14.90)])
db.add(WatershedBoundary(
    geometry=from_shape(boundary_poly, srid=4326),
    proclamation_ref='Proclamation No. 71, s. 1993',
    municipality=[Municipality.NORZAGARAY, Municipality.DRT, Municipality.SAN_JOSE_DEL_MONTE],
))

print("Seeding 30 days of dam readings (Angat + Ipo)...")
base_date = datetime.utcnow() - timedelta(days=30)
for i in range(30):
    reading_date = base_date + timedelta(days=i)
    # gentle downward trend with noise, so the sparkline looks organic
    angat_level = 218 - (i * 0.35) + ((-1) ** i) * 0.4
    ipo_level = 101 - (i * 0.1) + ((-1) ** i) * 0.2
    db.add(DamLevel(dam_name='Angat Dam', reading_date=reading_date, level_m=round(angat_level, 1),
                     source_url='https://pdrrmo.bulacan.gov.ph/dam-bulletin'))
    db.add(DamLevel(dam_name='Ipo Dam', reading_date=reading_date, level_m=round(ipo_level, 1),
                     source_url='https://pdrrmo.bulacan.gov.ph/dam-bulletin'))
db.flush()

print("Seeding flood reports...")
db.add_all([
    FloodReport(barangay='Poblacion', municipality=Municipality.NORZAGARAY,
                report_date=datetime.utcnow() - timedelta(days=5), flood_depth_ft=1.2,
                source_url='https://ndrrmc.gov.ph/reports/norzagaray-1'),
    FloodReport(barangay='Bayabas', municipality=Municipality.DRT,
                report_date=datetime.utcnow() - timedelta(days=12), flood_depth_ft=0.8,
                source_url='https://ndrrmc.gov.ph/reports/drt-1'),
])
db.flush()

print("Seeding NDVI scenes + degradation events + alerts...")
event_specs = [
    # (municipality, days_ago, hectares, ndvi_delta, confidence, status)
    (Municipality.NORZAGARAY, 3, 5.1, -0.31, 0.91, EventStatus.NEW),
    (Municipality.NORZAGARAY, 8, 3.4, -0.22, 0.87, EventStatus.UNDER_REVIEW),
    (Municipality.DRT, 15, 7.8, -0.40, 0.95, EventStatus.CONFIRMED),
    (Municipality.SAN_JOSE_DEL_MONTE, 20, 1.9, -0.15, 0.68, EventStatus.NEW),
    (Municipality.DRT, 25, 2.2, -0.18, 0.73, EventStatus.DISMISSED),
]

for i, (muni, days_ago, hectares, ndvi_delta, confidence, status) in enumerate(event_specs):
    capture_date = datetime.utcnow() - timedelta(days=days_ago)
    poly = Polygon([
        (121.10 + i * 0.01, 14.95 + i * 0.01),
        (121.11 + i * 0.01, 14.95 + i * 0.01),
        (121.11 + i * 0.01, 14.96 + i * 0.01),
        (121.10 + i * 0.01, 14.96 + i * 0.01),
        (121.10 + i * 0.01, 14.95 + i * 0.01),
    ])
    scene = NdviScene(
        capture_date=capture_date, source='sentinel-2', cloud_cover_pct=5.0 + i,
        geometry=from_shape(poly, srid=4326), raster_ref=f's3://placeholder/scene{i+1}.tif',
        processing_status=ProcessingStatus.COMPLETE,
    )
    db.add(scene)
    db.flush()

    event = DegradationEvent(
        scene_id=scene.id, geometry=from_shape(poly, srid=4326),
        hectares_lost=hectares, ndvi_delta=ndvi_delta,
        detector_layer=DetectorLayer.RULE_BASED, confidence_score=confidence,
        status=status,
    )
    db.add(event)
    db.flush()

    correlate_event(db, event, muni)

db.commit()
print("\n✅ Seed complete!")
print("Test users (all password: testpass123):")
print("  pdrrmo@test.com    — PDRRMO admin, province-wide")
print("  denr@test.com      — DENR admin, province-wide")
print("  norzagaray@test.com — Norzagaray DRRMO viewer")
print("  drt@test.com       — DRT DRRMO viewer")
db.close()
