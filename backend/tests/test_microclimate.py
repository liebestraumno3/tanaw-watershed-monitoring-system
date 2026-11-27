"""Tests for Task 3: Automated Micro-Climate (Landsat LST) & Erosion/Landslide Alerts."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds
from shapely.geometry import box, shape

from app.core.enums import (
    AlertSeverity,
    AlertStatus,
    DetectorLayer,
    EnvironmentalAlertType,
    EventStatus,
    Municipality,
    Office,
    ProcessingStatus,
)
from app.core.security import create_access_token, hash_password
from app.db.session import SessionLocal
from app.main import app
from app.models.models import (
    Alert,
    DegradationEvent,
    EnvironmentalRiskAlert,
    MicroclimateReport,
    NdviScene,
    User,
)
from app.services.correlation import correlate_event
from app.services.microclimate import (
    POSTGIS_SUSTAINED_CLUSTERS_SQL,
    analyze_microclimate_degradation,
    brightness_temp_to_lst_c,
    compute_energy_balance_fallback_lst,
    compute_landsat_b10_toa_lst_c,
    compute_landsat_st_b10_lst_c,
    compute_surface_emissivity,
    evaluate_erosion_landslide_risk,
    landsat_b10_toa_dn_to_brightness_temp_k,
    landsat_st_b10_dn_to_brightness_temp_k,
)
from app.services.ml_persistence import persist_scene_result
from app.services.spatial_utils import is_postgis


def _naive_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _auth_headers(user: User) -> dict[str, str]:
    token = create_access_token({"sub": str(user.id)})
    return {"Authorization": f"Bearer {token}"}


def _make_scene(db, *, capture_date: datetime, raster_ref: str = "s2://test-scene.tif") -> NdviScene:
    scene = NdviScene(
        capture_date=capture_date,
        source="sentinel-2",
        cloud_cover_pct=3.0,
        geometry=from_shape(box(121.02, 14.88, 121.22, 15.08), srid=4326),
        raster_ref=raster_ref,
        processing_status=ProcessingStatus.COMPLETE,
    )
    db.add(scene)
    db.flush()
    return scene


def _make_event(
    db,
    scene: NdviScene,
    *,
    bbox: tuple[float, float, float, float] = (121.050, 14.920, 121.053, 14.923),
    hectares_lost: float = 3.5,
    ndvi_delta: float = -0.35,
    slope_deg: float | None = None,
    elevation_m: float | None = 280.0,
    rainfall_7d_mm: float | None = None,
    rainfall_30d_mm: float | None = None,
    status: EventStatus = EventStatus.NEW,
    thermal_hotspot_detected: bool | None = None,
    feature_snapshot: dict | None = None,
) -> DegradationEvent:
    ev = DegradationEvent(
        scene_id=scene.id,
        geometry=from_shape(box(*bbox), srid=4326),
        hectares_lost=hectares_lost,
        ndvi_delta=ndvi_delta,
        detector_layer=DetectorLayer.BOTH,
        confidence_score=0.92,
        status=status,
        reviewed=False,
        slope_deg=slope_deg,
        elevation_m=elevation_m,
        rainfall_7d_mm=rainfall_7d_mm,
        rainfall_30d_mm=rainfall_30d_mm,
        thermal_hotspot_detected=thermal_hotspot_detected,
        feature_snapshot=feature_snapshot,
    )
    db.add(ev)
    db.flush()
    return ev


def _make_viewer_user(db, *, email: str, municipality: Municipality | None = None) -> User:
    user = User(
        name="Test Viewer",
        office=Office.DRRMO if municipality else Office.PDRRMO,
        municipality=municipality,
        email=email,
        role="viewer",
        hashed_password=hash_password("ViewerPass123!"),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


# ---------------------------------------------------------------------------
# 1. Sub-Engine 3A: Erosion & Landslide Risk Alert Engine
# ---------------------------------------------------------------------------


def test_erosion_does_not_trigger_when_slope_at_or_below_30_or_nonnegative_ndvi() -> None:
    db = SessionLocal()
    try:
        scene = _make_scene(db, capture_date=_naive_now() - timedelta(days=2))
        ev_flat = _make_event(db, scene, slope_deg=25.0, ndvi_delta=-0.40)
        ev_boundary = _make_event(db, scene, slope_deg=30.0, ndvi_delta=-0.40)
        ev_none = _make_event(db, scene, slope_deg=None, ndvi_delta=-0.40)
        ev_regrowth = _make_event(db, scene, slope_deg=38.0, ndvi_delta=0.05)

        alert_boundary = Alert(
            event_id=ev_boundary.id,
            municipality=Municipality.NORZAGARAY,
            severity=AlertSeverity.NORMAL,
            generated_at=scene.capture_date,
            correlated_dam_ids=[],
            correlated_flood_ids=[],
            status=AlertStatus.PENDING,
        )
        db.add(alert_boundary)
        db.commit()

        assert evaluate_erosion_landslide_risk(db, ev_flat, Municipality.NORZAGARAY) is None
        assert (
            evaluate_erosion_landslide_risk(
                db, ev_boundary, Municipality.NORZAGARAY, primary_alert=alert_boundary
            )
            is None
        )
        assert evaluate_erosion_landslide_risk(db, ev_none, Municipality.NORZAGARAY) is None
        assert evaluate_erosion_landslide_risk(db, ev_regrowth, Municipality.NORZAGARAY) is None

        db.refresh(alert_boundary)
        assert alert_boundary.severity == AlertSeverity.NORMAL
        assert (
            db.query(EnvironmentalRiskAlert)
            .filter(
                EnvironmentalRiskAlert.event_id.in_(
                    [ev_flat.id, ev_boundary.id, ev_none.id, ev_regrowth.id]
                )
            )
            .count()
            == 0
        )
    finally:
        db.close()


def test_erosion_tiers_monotonic_escalation_and_idempotency() -> None:
    db = SessionLocal()
    try:
        scene = _make_scene(db, capture_date=_naive_now() - timedelta(days=1))

        # Watch tier: 31.5 deg, moderate loss, low area, no rainfall -> LSI < 0.62 -> watch (WATCH)
        ev_watch = _make_event(
            db,
            scene,
            hectares_lost=1.2,
            ndvi_delta=-0.20,
            slope_deg=31.5,
            rainfall_7d_mm=10.0,
        )
        alert_watch = Alert(
            event_id=ev_watch.id,
            municipality=Municipality.NORZAGARAY,
            severity=AlertSeverity.NORMAL,
            generated_at=scene.capture_date,
            correlated_dam_ids=[],
            correlated_flood_ids=[],
            status=AlertStatus.PENDING,
        )
        db.add(alert_watch)
        db.commit()

        era_watch = evaluate_erosion_landslide_risk(
            db, ev_watch, Municipality.NORZAGARAY, primary_alert=alert_watch
        )
        assert era_watch is not None
        assert era_watch.risk_level == "watch"
        assert era_watch.severity == AlertSeverity.WATCH
        assert era_watch.alert_id == alert_watch.id
        assert era_watch.soil_loss_t_ha_yr > 0.0
        assert "31.5° Slope" in era_watch.title
        db.refresh(alert_watch)
        assert alert_watch.severity == AlertSeverity.WATCH

        # High tier: 37.0 deg, moderate rainfall (< 100mm) -> high (ELEVATED)
        ev_high = _make_event(
            db,
            scene,
            hectares_lost=4.0,
            ndvi_delta=-0.35,
            slope_deg=37.0,
            rainfall_7d_mm=40.0,
        )
        alert_high = Alert(
            event_id=ev_high.id,
            municipality=Municipality.DRT,
            severity=AlertSeverity.NORMAL,
            generated_at=scene.capture_date,
            correlated_dam_ids=[],
            correlated_flood_ids=[],
            status=AlertStatus.PENDING,
        )
        db.add(alert_high)
        db.commit()

        era_high = evaluate_erosion_landslide_risk(
            db, ev_high, Municipality.DRT, primary_alert=alert_high
        )
        assert era_high is not None
        assert era_high.risk_level == "high"
        assert era_high.severity == AlertSeverity.ELEVATED
        db.refresh(alert_high)
        assert alert_high.severity == AlertSeverity.ELEVATED

        # Critical tier: >40 deg (or >35 deg with >=100mm 7d rain) -> critical (ELEVATED)
        ev_critical = _make_event(
            db,
            scene,
            hectares_lost=6.5,
            ndvi_delta=-0.48,
            slope_deg=42.5,
            rainfall_7d_mm=140.0,
            rainfall_30d_mm=360.0,
        )
        era_critical = evaluate_erosion_landslide_risk(db, ev_critical, Municipality.DRT)
        assert era_critical is not None
        assert era_critical.risk_level == "critical"
        assert era_critical.severity == AlertSeverity.ELEVATED
        assert era_critical.landslide_susceptibility_index >= 0.78

        # Monotonic guarantee: already ELEVATED primary alert must never downgrade to WATCH
        ev_no_downgrade = _make_event(
            db,
            scene,
            hectares_lost=1.0,
            ndvi_delta=-0.18,
            slope_deg=31.0,
            rainfall_7d_mm=0.0,
        )
        alert_elevated = Alert(
            event_id=ev_no_downgrade.id,
            municipality=Municipality.SAN_JOSE_DEL_MONTE,
            severity=AlertSeverity.ELEVATED,
            generated_at=scene.capture_date,
            correlated_dam_ids=[],
            correlated_flood_ids=[],
            status=AlertStatus.PENDING,
        )
        db.add(alert_elevated)
        db.commit()
        era_nd = evaluate_erosion_landslide_risk(
            db, ev_no_downgrade, Municipality.SAN_JOSE_DEL_MONTE, primary_alert=alert_elevated
        )
        assert era_nd is not None and era_nd.risk_level == "watch"
        db.refresh(alert_elevated)
        assert alert_elevated.severity == AlertSeverity.ELEVATED

        # Idempotent upsert: re-evaluating updates the single EnvironmentalRiskAlert row and adds 0 Alerts
        alert_count_before = db.query(Alert).filter(Alert.event_id == ev_watch.id).count()
        era_watch_again = evaluate_erosion_landslide_risk(
            db, ev_watch, Municipality.NORZAGARAY, primary_alert=alert_watch
        )
        assert era_watch_again is not None
        assert era_watch_again.id == era_watch.id
        assert (
            db.query(EnvironmentalRiskAlert)
            .filter(
                EnvironmentalRiskAlert.event_id == ev_watch.id,
                EnvironmentalRiskAlert.alert_type == EnvironmentalAlertType.EROSION_LANDSLIDE,
            )
            .count()
            == 1
        )
        assert db.query(Alert).filter(Alert.event_id == ev_watch.id).count() == alert_count_before
    finally:
        db.close()


def test_correlate_event_and_persist_scene_result_trigger_erosion_without_duplicate_alerts() -> None:
    db = SessionLocal()
    try:
        scene = _make_scene(db, capture_date=_naive_now() - timedelta(days=2))
        ev = _make_event(
            db,
            scene,
            hectares_lost=3.2,
            ndvi_delta=-0.42,
            slope_deg=36.5,
            rainfall_7d_mm=115.0,
        )
        db.commit()

        primary = correlate_event(db, ev, Municipality.NORZAGARAY)
        assert db.query(Alert).filter(Alert.event_id == ev.id).count() == 1
        assert primary.severity == AlertSeverity.ELEVATED

        risk = (
            db.query(EnvironmentalRiskAlert)
            .filter(EnvironmentalRiskAlert.event_id == ev.id)
            .first()
        )
        assert risk is not None
        assert risk.alert_id == primary.id
        assert risk.risk_level == "critical"

        # Verify ml_persistence fallback hook when correlate_alerts=False
        persisted_scene = persist_scene_result(
            db,
            capture_date=_naive_now() - timedelta(days=1),
            source="sentinel-2",
            cloud_cover_pct=4.0,
            scene_geometry_wkt=box(121.02, 14.88, 121.22, 15.08).wkt,
            raster_ref="s2://hook-test.tif",
            candidates=[
                {
                    "hectares_estimate": 2.8,
                    "delta_ndvi_mean": -0.36,
                    "detector_layer": "rule_based",
                    "confidence_score": 0.89,
                    "slope_deg": 33.5,
                    "elevation_m": 410.0,
                    "rainfall_7d_mm": 45.0,
                }
            ],
            candidate_geometries_wkt=[box(121.132, 15.012, 121.135, 15.015).wkt],
            correlate_alerts=False,
        )
        hook_ev = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == persisted_scene.id)
            .one()
        )
        assert db.query(Alert).filter(Alert.event_id == hook_ev.id).count() == 0
        hook_risk = (
            db.query(EnvironmentalRiskAlert)
            .filter(EnvironmentalRiskAlert.event_id == hook_ev.id)
            .one()
        )
        assert hook_risk.alert_id is None
        assert hook_risk.risk_level == "high"
        assert hook_risk.landslide_susceptibility_index >= 0.62
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 2. Sub-Engine 3B: Landsat Radiometric LST Pipeline & Spatial-Temporal Clustering
# ---------------------------------------------------------------------------


def test_landsat_radiometric_lst_pipeline_and_fallback_math() -> None:
    # Emissivity bounds: bare soil <= 0.15 -> 0.986; dense forest >= 0.80 -> 0.990
    assert compute_surface_emissivity(0.10) == pytest.approx(0.986, abs=1e-6)
    assert compute_surface_emissivity(0.85) == pytest.approx(0.990, abs=1e-6)

    # Landsat C2 L2 ST_B10: DN=44178 -> T_B = 0.00341802 * 44178 + 149.0 ~= 300.001 K
    tb_st = landsat_st_b10_dn_to_brightness_temp_k(44178.0)
    assert tb_st == pytest.approx(0.00341802 * 44178.0 + 149.0, abs=1e-4)
    # Direct Kelvin passthrough when <= 1000
    assert landsat_st_b10_dn_to_brightness_temp_k(301.25) == pytest.approx(301.25, abs=1e-6)

    # Emissivity-corrected LST is warmer than raw Celsius because eps < 1.0 reduces denominator
    lst_c_st = brightness_temp_to_lst_c(tb_st, 0.986)
    assert lst_c_st > (tb_st - 273.15)
    _, eps_clear, lst_clear = compute_landsat_st_b10_lst_c(45800.0, 0.25)
    _, eps_forest, lst_forest = compute_landsat_st_b10_lst_c(44100.0, 0.78)
    assert eps_clear < eps_forest
    assert (lst_clear - lst_forest) > 4.0

    # Landsat 8 & 9 C2 L1 B10 TOA Radiance
    dn_b10 = 28500.0
    l8_rad = 3.3420e-4 * dn_b10 + 0.1
    expected_tb8 = 1321.0789 / math.log(774.8853 / l8_rad + 1.0)
    assert landsat_b10_toa_dn_to_brightness_temp_k(dn_b10, sensor="landsat-8") == pytest.approx(
        expected_tb8, abs=1e-5
    )
    l9_tb, _, l9_lst = compute_landsat_b10_toa_lst_c(dn_b10, 0.30, sensor="landsat-9")
    assert l9_tb != pytest.approx(expected_tb8, abs=1e-2)
    assert l9_lst > 20.0

    # Documented energy-balance fallback
    eps_b, eps_a, base_c, obs_c, delta_c = compute_energy_balance_fallback_lst(
        mean_ndvi_before=0.78,
        mean_ndvi_after=0.28,
        mean_ndvi_delta=-0.50,
        total_hectares_lost=25.0,
        mean_elevation_m=300.0,
    )
    assert eps_b > eps_a
    assert base_c == pytest.approx(26.5 - 0.0065 * 200.0, abs=1e-5)
    assert delta_c > 4.0
    assert obs_c == pytest.approx(base_c + delta_c, abs=1e-5)


def test_wide_patch_union_find_clustering_and_rasterio_inspection(tmp_path: Path) -> None:
    db = SessionLocal()
    try:
        now = _naive_now()
        scene_old = _make_scene(db, capture_date=now - timedelta(days=50))
        scene_new = _make_scene(db, capture_date=now - timedelta(days=5))

        # Two adjacent events (~200 m apart) across 45 days -> multi_scene_sustained
        ev1 = _make_event(
            db,
            scene_old,
            bbox=(121.060, 14.930, 121.063, 14.933),
            hectares_lost=3.2,
            ndvi_delta=-0.42,
            elevation_m=240.0,
            thermal_hotspot_detected=True,
        )
        ev2 = _make_event(
            db,
            scene_new,
            bbox=(121.0635, 14.930, 121.0665, 14.933),
            hectares_lost=3.5,
            ndvi_delta=-0.48,
            elevation_m=260.0,
        )
        # False positive nearby must be ignored
        _make_event(
            db,
            scene_new,
            bbox=(121.061, 14.931, 121.064, 14.934),
            hectares_lost=9.0,
            ndvi_delta=-0.55,
            status=EventStatus.FALSE_POSITIVE,
        )
        # Distant small single event (> 2km away, 2.0 ha) must NOT qualify
        _make_event(
            db,
            scene_new,
            bbox=(121.150, 15.020, 121.152, 15.022),
            hectares_lost=2.0,
            ndvi_delta=-0.30,
        )
        # Single-pass persistent large clearing (>= 10 ha, <= -0.35 ndvi_delta, >= 30 days old)
        # Placed > 2km away from seeded demo events so it stays an isolated single-event cluster
        ev_large = _make_event(
            db,
            scene_old,
            bbox=(121.120, 15.060, 121.126, 15.066),
            hectares_lost=12.5,
            ndvi_delta=-0.46,
            elevation_m=320.0,
        )
        for ev_item, mun in (
            (ev1, Municipality.NORZAGARAY),
            (ev2, Municipality.NORZAGARAY),
            (ev_large, Municipality.DRT),
        ):
            db.add(
                Alert(
                    event_id=ev_item.id,
                    municipality=mun,
                    severity=AlertSeverity.NORMAL,
                    generated_at=scene_old.capture_date,
                    correlated_dam_ids=[],
                    correlated_flood_ids=[],
                    status=AlertStatus.PENDING,
                )
            )
        db.commit()

        features = analyze_microclimate_degradation(db, persist=True, reference_now=now)
        assert len(features) == 2

        by_basis = {f.properties.qualification_basis: f for f in features}
        assert "multi_scene_sustained" in by_basis
        assert "persistent_large_clearing" in by_basis

        multi = by_basis["multi_scene_sustained"]
        assert multi.properties.event_ids == sorted([ev1.id, ev2.id])
        assert multi.properties.event_count == 2
        assert multi.properties.total_hectares_lost == pytest.approx(6.7, abs=1e-3)
        assert multi.properties.persistence_days == pytest.approx(45.0, abs=0.1)
        assert multi.properties.fire_thermal_co_occurrence is True
        assert multi.properties.thermal_source == "ndvi_energy_balance_fallback"
        assert multi.properties.lst_increase_c > 2.0
        assert shape(multi.geometry).is_valid

        large = by_basis["persistent_large_clearing"]
        assert large.properties.event_ids == [ev_large.id]
        assert large.properties.municipality == "drt"
        assert large.properties.persistence_days >= 49.0

        # Idempotent cluster_hash upsert
        features_again = analyze_microclimate_degradation(db, persist=True, reference_now=now)
        assert len(features_again) == 2
        assert db.query(MicroclimateReport).count() == 2

        # Optional lazy rasterio ST_B10 GeoTIFF inspection test
        tif_path = tmp_path / "landsat_test.st-b10.tif"
        arr = np.full((1, 40, 40), 44100.0, dtype=np.float32)  # ~299.7 K intact forest ring
        arr[0, 16:28, 12:32] = 45900.0  # ~305.9 K cleared hotspot covering full cluster
        transform = from_bounds(121.055, 14.925, 121.070, 14.940, 40, 40)
        with rasterio.open(
            tif_path,
            "w",
            driver="GTiff",
            height=40,
            width=40,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
        ) as dst:
            dst.write(arr)

        scene_new.raster_ref = str(tmp_path / "landsat_test.tif")
        db.commit()

        raster_features = analyze_microclimate_degradation(
            db, municipality=Municipality.NORZAGARAY, persist=False, reference_now=now
        )
        assert len(raster_features) == 1
        assert raster_features[0].properties.thermal_source == "landsat_st_b10"
        assert raster_features[0].properties.lst_increase_c > 4.5
        assert raster_features[0].properties.degradation_tier == "severe"
    finally:
        db.close()


def test_postgis_sustained_clusters_sql_and_branch() -> None:
    sql_upper = POSTGIS_SUSTAINED_CLUSTERS_SQL.upper()
    assert "ST_CLUSTERDBSCAN" in sql_upper
    assert "ST_TRANSFORM(DE.GEOMETRY, 32651)" in sql_upper
    assert "EPS := :CLUSTER_EPS_M" in sql_upper
    assert "ST_UNION(GEOMETRY)" in sql_upper
    assert "ST_ASGEOJSON" in sql_upper
    assert "ST_ASEWKT" in sql_upper
    assert "GROUP BY CID" in sql_upper

    pg_db = MagicMock()
    pg_db.bind = MagicMock()
    pg_db.bind.dialect.name = "postgresql"
    assert is_postgis(pg_db) is True

    sqlite_db = MagicMock()
    sqlite_db.bind = MagicMock()
    sqlite_db.bind.dialect.name = "sqlite"
    assert is_postgis(sqlite_db) is False

    # Verify PostGIS execution branch parses SQL rows cleanly without a live Postgres daemon
    now = _naive_now()
    scene = NdviScene(
        id=9001,
        capture_date=now - timedelta(days=40),
        source="landsat",
        cloud_cover_pct=1.0,
        geometry=from_shape(box(121.05, 14.91, 121.08, 14.94), srid=4326),
        raster_ref="landsat://c2-test.tif",
        processing_status=ProcessingStatus.COMPLETE,
    )
    ev1 = DegradationEvent(
        id=9101,
        scene_id=9001,
        geometry=from_shape(box(121.06, 14.92, 121.063, 14.923), srid=4326),
        hectares_lost=3.2,
        ndvi_delta=-0.40,
        detector_layer=DetectorLayer.BOTH,
        confidence_score=0.95,
        status=EventStatus.NEW,
        reviewed=False,
        elevation_m=240.0,
    )
    ev2 = DegradationEvent(
        id=9102,
        scene_id=9001,
        geometry=from_shape(box(121.063, 14.92, 121.066, 14.923), srid=4326),
        hectares_lost=3.4,
        ndvi_delta=-0.44,
        detector_layer=DetectorLayer.BOTH,
        confidence_score=0.95,
        status=EventStatus.NEW,
        reviewed=False,
        elevation_m=260.0,
    )
    union_geojson = json.dumps(
        {
            "type": "Polygon",
            "coordinates": [[[121.06, 14.92], [121.066, 14.92], [121.066, 14.923], [121.06, 14.923], [121.06, 14.92]]],
        }
    )
    pg_row = {
        "cid": 0,
        "event_ids": [9101, 9102],
        "event_count": 2,
        "total_hectares_lost": 6.6,
        "first_detected_at": now - timedelta(days=40),
        "last_detected_at": now - timedelta(days=5),
        "persistence_days": 35.0,
        "mean_ndvi_delta": -0.42,
        "mean_elevation_m": 250.0,
        "fire_co_occurrence": False,
        "union_geojson": union_geojson,
        "union_ewkt": "SRID=4326;POLYGON((121.06 14.92, 121.066 14.92, 121.066 14.923, 121.06 14.923, 121.06 14.92))",
    }
    pg_db.execute.return_value.mappings.return_value.all.return_value = [pg_row]

    alert_mock = Alert(
        id=9201,
        event_id=9101,
        municipality=Municipality.NORZAGARAY,
        severity=AlertSeverity.NORMAL,
        generated_at=now,
        correlated_dam_ids=[],
        correlated_flood_ids=[],
        status=AlertStatus.PENDING,
    )

    def _query_side_effect(model):
        q = MagicMock()
        if model is DegradationEvent:
            q.filter.return_value.all.return_value = [ev1, ev2]
        elif model is NdviScene:
            q.filter.return_value.all.return_value = [scene]
        elif model is Alert:
            q.filter.return_value.all.return_value = [alert_mock]
        else:
            q.filter.return_value.all.return_value = []
        return q

    pg_db.query.side_effect = _query_side_effect
    pg_features = analyze_microclimate_degradation(pg_db, persist=False, reference_now=now)
    assert len(pg_features) == 1
    assert pg_features[0].properties.event_ids == [9101, 9102]
    assert pg_features[0].properties.persistence_days == pytest.approx(35.0, abs=0.1)


# ---------------------------------------------------------------------------
# 3. FastAPI Endpoints, GeoJSON Validity & RBAC Scoping
# ---------------------------------------------------------------------------


def test_all_environmental_alert_endpoints_geojson_and_rbac() -> None:
    db = SessionLocal()
    try:
        base_erosion_rows = db.query(EnvironmentalRiskAlert).filter(
            EnvironmentalRiskAlert.alert_type == EnvironmentalAlertType.EROSION_LANDSLIDE
        ).all()
        base_total = len(base_erosion_rows)
        base_active = sum(1 for r in base_erosion_rows if r.status != AlertStatus.ACKNOWLEDGED)
        base_critical = sum(1 for r in base_erosion_rows if r.risk_level == "critical")
        base_watch = sum(1 for r in base_erosion_rows if r.risk_level == "watch")

        now = _naive_now()
        scene_old = _make_scene(db, capture_date=now - timedelta(days=45))
        scene_new = _make_scene(db, capture_date=now - timedelta(days=5))

        ev_norz_steep = _make_event(
            db,
            scene_old,
            bbox=(121.050, 14.920, 121.054, 14.924),
            hectares_lost=4.2,
            ndvi_delta=-0.45,
            slope_deg=38.5,
            rainfall_7d_mm=110.0,
        )
        ev_norz_pair = _make_event(
            db,
            scene_new,
            bbox=(121.052, 14.921, 121.055, 14.924),
            hectares_lost=3.1,
            ndvi_delta=-0.38,
            slope_deg=24.0,
        )
        ev_drt_steep = _make_event(
            db,
            scene_new,
            bbox=(121.140, 15.020, 121.143, 15.023),
            hectares_lost=2.2,
            ndvi_delta=-0.30,
            slope_deg=32.5,
        )
        ev_drt_flat = _make_event(
            db,
            scene_new,
            bbox=(121.150, 15.025, 121.153, 15.028),
            hectares_lost=1.5,
            ndvi_delta=-0.25,
            slope_deg=18.0,
        )
        db.commit()

        correlate_event(db, ev_norz_steep, Municipality.NORZAGARAY)
        correlate_event(db, ev_norz_pair, Municipality.NORZAGARAY)
        correlate_event(db, ev_drt_steep, Municipality.DRT)
        correlate_event(db, ev_drt_flat, Municipality.DRT)

        pdrrmo = db.query(User).filter(User.email == "pdrrmo@tanaw.gov.ph").one()
        norz_admin = db.query(User).filter(User.email == "drrmo.norzagaray@tanaw.gov.ph").one()
        drt_admin = db.query(User).filter(User.email == "drrmo.drt@tanaw.gov.ph").one()
        viewer = _make_viewer_user(db, email="viewer.norz@tanaw.gov.ph", municipality=Municipality.NORZAGARAY)
        prov_viewer = _make_viewer_user(db, email="viewer.prov@tanaw.gov.ph", municipality=None)

        pdrrmo_headers = _auth_headers(pdrrmo)
        norz_headers = _auth_headers(norz_admin)
        drt_headers = _auth_headers(drt_admin)
        viewer_headers = _auth_headers(viewer)
        prov_viewer_headers = _auth_headers(prov_viewer)
        ev_norz_steep_id = ev_norz_steep.id
        ev_drt_steep_id = ev_drt_steep.id
        ev_drt_flat_id = ev_drt_flat.id
    finally:
        db.close()

    with TestClient(app) as client:
        # 1. GET /environmental-alerts/erosion (province-wide vs municipal scope + invalid filter 422)
        res_all = client.get("/environmental-alerts/erosion", headers=pdrrmo_headers)
        assert res_all.status_code == 200
        fc = res_all.json()
        assert fc["type"] == "FeatureCollection"
        assert fc["metadata"]["total_count"] == base_total + 2
        assert fc["metadata"]["critical_count"] == base_critical + 1
        assert fc["metadata"]["watch_count"] == base_watch + 1
        for feat in fc["features"]:
            assert feat["type"] == "Feature"
            assert feat["geometry"]["type"] in {"Polygon", "MultiPolygon"}
            assert shape(feat["geometry"]).is_valid

        # MDRRMO cannot escape scope by passing ?municipality=drt
        res_norz = client.get("/environmental-alerts/erosion?municipality=drt", headers=norz_headers)
        assert res_norz.status_code == 200
        assert res_norz.json()["metadata"]["municipality_scope"] == "norzagaray"
        assert all(
            f["properties"]["municipality"] == "norzagaray"
            for f in res_norz.json()["features"]
        )

        # Invalid enum filter returns 422
        assert client.get("/environmental-alerts/erosion?severity=bogus", headers=pdrrmo_headers).status_code == 422
        assert client.get("/environmental-alerts/erosion?municipality=invalid", headers=pdrrmo_headers).status_code == 422

        norz_alert_id = [
            f["properties"]["id"]
            for f in res_norz.json()["features"]
            if f["properties"]["event_id"] == ev_norz_steep_id
        ][0]
        drt_alert_id = [
            f["properties"]["id"]
            for f in fc["features"]
            if f["properties"]["event_id"] == ev_drt_steep_id
        ][0]

        # 2. PATCH /environmental-alerts/erosion/{alert_id} (RBAC + municipality isolation)
        assert (
            client.patch(
                f"/environmental-alerts/erosion/{norz_alert_id}",
                json={"status": "acknowledged"},
                headers=viewer_headers,
            ).status_code
            == 403
        )
        assert (
            client.patch(
                f"/environmental-alerts/erosion/{drt_alert_id}",
                json={"status": "acknowledged"},
                headers=norz_headers,
            ).status_code
            == 404
        )
        patch_res = client.patch(
            f"/environmental-alerts/erosion/{norz_alert_id}",
            json={"status": "acknowledged"},
            headers=norz_headers,
        )
        assert patch_res.status_code == 200
        patched = patch_res.json()
        assert patched["status"] == "acknowledged"
        assert patched["acknowledged_at"] is not None

        # 3. POST /environmental-alerts/evaluate-event/{event_id}
        assert (
            client.post(
                f"/environmental-alerts/evaluate-event/{ev_norz_steep_id}",
                headers=viewer_headers,
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/environmental-alerts/evaluate-event/{ev_drt_steep_id}",
                headers=norz_headers,
            ).status_code
            == 404
        )
        eval_flat = client.post(
            f"/environmental-alerts/evaluate-event/{ev_drt_flat_id}",
            headers=drt_headers,
        )
        assert eval_flat.status_code == 200
        assert eval_flat.json()["triggered"] is False

        eval_steep = client.post(
            f"/environmental-alerts/evaluate-event/{ev_drt_steep_id}",
            headers=drt_headers,
        )
        assert eval_steep.status_code == 200
        assert eval_steep.json()["triggered"] is True
        assert eval_steep.json()["alert"]["risk_level"] == "watch"

        # 4. POST /environmental-alerts/microclimate-reports/analyze (persist=False allowed for viewer, persist=True forbidden)
        assert (
            client.post(
                "/environmental-alerts/microclimate-reports/analyze",
                json={"persist": False},
                headers=prov_viewer_headers,
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/environmental-alerts/microclimate-reports/analyze",
                json={"persist": True},
                headers=prov_viewer_headers,
            ).status_code
            == 403
        )

        # Persist with explicit Landsat ST_B10 DN values
        analyze_res = client.post(
            "/environmental-alerts/microclimate-reports/analyze",
            json={
                "landsat_st_b10_dn": 45750.0,
                "reference_st_b10_dn": 44100.0,
                "persist": True,
            },
            headers=pdrrmo_headers,
        )
        assert analyze_res.status_code == 200
        mc_fc = analyze_res.json()
        assert mc_fc["type"] == "FeatureCollection"
        assert mc_fc["metadata"]["persisted"] is True
        assert mc_fc["metadata"]["total_count"] == 1
        mc_feat = mc_fc["features"][0]
        assert mc_feat["properties"]["thermal_source"] == "landsat_st_b10"
        assert mc_feat["properties"]["degradation_tier"] == "severe"
        assert mc_feat["properties"]["lst_increase_c"] > 4.0
        assert shape(mc_feat["geometry"]).is_valid

        # Also test B10 TOA path via persist=False
        toa_res = client.post(
            "/environmental-alerts/microclimate-reports/analyze",
            json={
                "landsat_b10_dn": 29800.0,
                "reference_b10_dn": 27400.0,
                "sensor": "landsat-9",
                "persist": False,
            },
            headers=prov_viewer_headers,
        )
        assert toa_res.status_code == 200
        assert toa_res.json()["features"][0]["properties"]["thermal_source"] == "landsat_b10_toa"

        # 5. GET /environmental-alerts/microclimate-reports
        list_mc = client.get("/environmental-alerts/microclimate-reports", headers=pdrrmo_headers)
        assert list_mc.status_code == 200
        assert list_mc.json()["metadata"]["total_count"] == 1
        assert (
            client.get(
                "/environmental-alerts/microclimate-reports?municipality=norzagaray",
                headers=drt_headers,
            ).json()["metadata"]["total_count"]
            == 0
        )

        # 6. GET /environmental-alerts/summary
        sum_pdrrmo = client.get("/environmental-alerts/summary", headers=pdrrmo_headers)
        assert sum_pdrrmo.status_code == 200
        s_data = sum_pdrrmo.json()
        assert s_data["total_erosion_count"] == base_total + 2
        assert s_data["active_erosion_count"] == base_active + 1  # Norzagaray one was acknowledged
        assert s_data["microclimate_report_count"] == 1
        assert s_data["severe_microclimate_count"] == 1
        assert s_data["peak_lst_increase_c"] > 4.0
        assert s_data["total_degraded_hectares"] >= 7.0

        sum_drt = client.get("/environmental-alerts/summary?municipality=norzagaray", headers=drt_headers)
        assert sum_drt.status_code == 200
        assert len(sum_drt.json()["by_municipality"]) == 1
        assert sum_drt.json()["by_municipality"][0]["municipality"] == "drt"
