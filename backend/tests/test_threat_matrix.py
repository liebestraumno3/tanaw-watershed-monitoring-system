"""Tests for Task 1: Predictive Illegal Logging Threat Matrix."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
from rasterio.transform import from_bounds
from shapely.geometry import box

from app.core.enums import DetectorLayer, EventStatus, Municipality, Office, ThreatTier
from app.core.security import create_access_token, hash_password
from app.db.session import SessionLocal
from app.main import app
from app.models.models import (
    AccessCorridor,
    DegradationEvent,
    NdviScene,
    ThreatZone,
    User,
    WatershedBoundary,
)
from app.services import raster_storage, threat_matrix as tm_svc
from app.services.threat_matrix import (
    POSTGIS_THREAT_MATRIX_SQL,
    classify_threat_tier,
    compute_clearing_contagion_score,
    compute_clearing_impulse,
    compute_composite_vulnerability,
    compute_edge_thinning_intensity,
    compute_road_proximity_score,
    compute_slope_accessibility_score,
)

client = TestClient(app)


def _auth_header(email: str, password: str = "Tanaw@2026!") -> dict[str, str]:
    res = client.post("/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, f"Login failed for {email}: {res.text}"
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _create_viewer_token() -> dict[str, str]:
    db = SessionLocal()
    try:
        viewer = db.query(User).filter(User.email == "viewer.test@tanaw.gov.ph").first()
        if viewer is None:
            viewer = User(
                name="Read-Only Viewer",
                office=Office.PDRRMO,
                municipality=None,
                email="viewer.test@tanaw.gov.ph",
                role="viewer",
                hashed_password=hash_password("Viewer@2026!"),
            )
            db.add(viewer)
            db.commit()
            db.refresh(viewer)
        token = create_access_token({"sub": str(viewer.id)})
        return {"Authorization": f"Bearer {token}"}
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 1. Mathematical Model & Monotonicity Unit Tests
# ---------------------------------------------------------------------------


def test_math_factors_and_monotonicity() -> None:
    # F_road decays monotonically with distance and scales with access_weight
    r_near = compute_road_proximity_score(100.0, access_weight=1.0)
    r_mid = compute_road_proximity_score(1200.0, access_weight=1.0)
    r_far = compute_road_proximity_score(4000.0, access_weight=1.0)
    r_weighted = compute_road_proximity_score(100.0, access_weight=0.75)
    assert 0.0 <= r_far < r_mid < r_near <= 1.0
    assert r_weighted < r_near
    assert pytest.approx(r_mid, rel=1e-4) == pytest.approx(0.367879, rel=1e-3)

    # F_clear saturating Noisy-OR
    assert compute_clearing_contagion_score([]) == 0.0
    imp_close_recent = compute_clearing_impulse(100.0, 5.0, hectares_lost=4.0, confidence_score=0.9)
    imp_far_old = compute_clearing_impulse(2500.0, 300.0, hectares_lost=4.0, confidence_score=0.9)
    assert imp_close_recent > imp_far_old
    f_clear_single = compute_clearing_contagion_score([imp_close_recent])
    f_clear_cluster = compute_clearing_contagion_score([imp_close_recent, imp_close_recent])
    assert 0.0 < f_clear_single < f_clear_cluster <= 1.0

    # F_slope logistic curve reference values & monotonic decrease with slope
    assert pytest.approx(compute_slope_accessibility_score(5.0), abs=0.005) == 0.955
    assert pytest.approx(compute_slope_accessibility_score(15.0), abs=0.005) == 0.779
    assert pytest.approx(compute_slope_accessibility_score(22.0), abs=0.001) == 0.500
    assert pytest.approx(compute_slope_accessibility_score(30.0), abs=0.005) == 0.192
    assert pytest.approx(compute_slope_accessibility_score(40.0), abs=0.005) == 0.038
    assert (
        compute_slope_accessibility_score(8.0)
        > compute_slope_accessibility_score(20.0)
        > compute_slope_accessibility_score(35.0)
    )

    # F_edge NDMI/BSI spectral bonus & monotonicity in negative ndvi_delta
    edge_mild = compute_edge_thinning_intensity(-0.15)
    edge_strong = compute_edge_thinning_intensity(-0.35)
    edge_with_ndmi = compute_edge_thinning_intensity(-0.15, delta_ndmi=-0.12)
    edge_with_bsi = compute_edge_thinning_intensity(-0.15, delta_bsi=0.08)
    assert 0.0 < edge_mild < edge_strong <= 1.0
    assert pytest.approx(edge_with_ndmi - edge_mild, abs=1e-6) == 0.15
    assert pytest.approx(edge_with_bsi - edge_mild, abs=1e-6) == 0.15

    # Composite V(i), tier classification, and dominant driver
    v_low, s_low, t_low, _ = compute_composite_vulnerability(0.1, 0.0, 0.1, 0.0)
    v_high, s_high, t_high, drv_high = compute_composite_vulnerability(0.9, 0.85, 0.8, 0.85)
    assert t_low == ThreatTier.LOW and v_low < 0.35
    assert t_high == ThreatTier.IMMINENT and v_high >= 0.75 and s_high >= 75.0
    assert drv_high in {"road_proximity", "clearing_contagion"}
    assert classify_threat_tier(0.75) == ThreatTier.IMMINENT
    assert classify_threat_tier(0.55) == ThreatTier.HIGH
    assert classify_threat_tier(0.35) == ThreatTier.MODERATE
    assert classify_threat_tier(0.349) == ThreatTier.LOW


def test_spatial_monotonicity_and_false_positive_exclusion() -> None:
    """Adding a recent clearing increases nearby threat score; false positives are excluded."""
    headers = _auth_header("pdrrmo@tanaw.gov.ph")
    before = client.get(
        "/threat-matrix/heatmap?min_score=0.0&cell_size_m=1000&limit=500",
        headers=headers,
    )
    assert before.status_code == 200
    before_scores = {
        f["id"]: f["properties"]["threat_score"] for f in before.json()["features"]
    }
    assert len(before_scores) > 0

    # Pick a cell centroid inside Norzagaray near (121.08, 14.94)
    target_lon, target_lat = 121.08, 14.94
    db = SessionLocal()
    try:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        scene = NdviScene(
            capture_date=now - timedelta(days=3),
            source="sentinel-2",
            cloud_cover_pct=5.0,
            geometry=from_shape(box(121.0, 14.85, 121.2, 15.05), srid=4326),
            raster_ref="test_recent_scene.tif",
        )
        db.add(scene)
        db.flush()

        # First insert a FALSE_POSITIVE event — must NOT change scores
        fp_event = DegradationEvent(
            scene_id=scene.id,
            geometry=from_shape(
                box(target_lon - 0.002, target_lat - 0.002, target_lon + 0.002, target_lat + 0.002),
                srid=4326,
            ),
            hectares_lost=12.0,
            ndvi_delta=-0.45,
            detector_layer=DetectorLayer.BOTH,
            confidence_score=0.99,
            status=EventStatus.FALSE_POSITIVE,
            slope_deg=8.0,
            feature_snapshot={"delta_ndmi": -0.15, "delta_bsi": 0.10},
        )
        db.add(fp_event)
        db.commit()

        after_fp = client.get(
            "/threat-matrix/heatmap?min_score=0.0&cell_size_m=1000&limit=500",
            headers=headers,
        )
        assert after_fp.status_code == 200
        fp_scores = {
            f["id"]: f["properties"]["threat_score"] for f in after_fp.json()["features"]
        }
        assert fp_scores == before_scores

        # Now add a confirmed recent clearing — nearby cell scores must strictly increase
        real_event = DegradationEvent(
            scene_id=scene.id,
            geometry=from_shape(
                box(target_lon - 0.002, target_lat - 0.002, target_lon + 0.002, target_lat + 0.002),
                srid=4326,
            ),
            hectares_lost=8.0,
            ndvi_delta=-0.42,
            detector_layer=DetectorLayer.RANDOM_FOREST,
            confidence_score=0.95,
            status=EventStatus.CONFIRMED,
            slope_deg=8.0,
            feature_snapshot={"delta_ndmi": -0.12, "delta_bsi": 0.09},
        )
        db.add(real_event)
        db.commit()

        after_real = client.get(
            "/threat-matrix/heatmap?min_score=0.0&cell_size_m=1000&limit=500",
            headers=headers,
        )
        assert after_real.status_code == 200
        real_features = after_real.json()["features"]
        nearest = min(
            real_features,
            key=lambda f: (
                (f["properties"]["centroid"]["lng"] - target_lon) ** 2
                + (f["properties"]["centroid"]["lat"] - target_lat) ** 2
            ),
        )
        assert nearest["properties"]["threat_score"] > before_scores[nearest["id"]]
        assert nearest["properties"]["factors"]["edge_thinning"] > 0.5
        assert nearest["properties"]["factors"]["clearing_proximity"] > 0.5
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 2. Missing Road Layer Fallback & Optional GeoTIFF Raster Tests
# ---------------------------------------------------------------------------


def test_missing_road_layer_perimeter_proxy_fallback() -> None:
    db = SessionLocal()
    try:
        db.query(AccessCorridor).delete()
        db.commit()
    finally:
        db.close()

    headers = _auth_header("pdrrmo@tanaw.gov.ph")
    res = client.get(
        "/threat-matrix/heatmap?min_score=0.0&cell_size_m=1000&limit=200",
        headers=headers,
    )
    assert res.status_code == 200
    body = res.json()
    assert body["metadata"]["road_layer_source"] == "watershed_perimeter_proxy"
    assert body["metadata"]["returned_cells"] > 0
    for feat in body["features"]:
        assert 0.0 <= feat["properties"]["factors"]["road_proximity"] <= 0.75 + 1e-4
        assert feat["properties"]["metrics"]["distance_to_road_m"] is not None


def test_optional_dem_and_changemap_rasters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(raster_storage, "get_raster_storage_root", lambda: tmp_path)

    # Create a 2-band Copernicus DEM covering Angat with gentle 6 deg slope in band 2
    wb_bounds = (120.95, 14.80, 121.25, 15.10)
    transform = from_bounds(*wb_bounds, 32, 32)
    dem_data = np.zeros((2, 32, 32), dtype=np.float32)
    dem_data[0, :, :] = 220.0
    dem_data[1, :, :] = 6.0
    dem_path = tmp_path / "angat_copernicus_dem.tif"
    with rasterio.open(
        dem_path,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=2,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(dem_data)

    # Create latest scene + .change-map.tif with sub-threshold thinning (-0.20)
    scene_tif = tmp_path / "angat_latest_demo.tif"
    scene_tif.write_bytes(b"placeholder")
    change_tif = Path(f"{scene_tif}.change-map.tif")
    change_data = np.full((1, 32, 32), -0.20, dtype=np.float32)
    with rasterio.open(
        change_tif,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(change_data)

    db = SessionLocal()
    try:
        scene = NdviScene(
            capture_date=datetime.now(timezone.utc).replace(tzinfo=None),
            source="sentinel-2",
            cloud_cover_pct=2.0,
            geometry=from_shape(box(*wb_bounds), srid=4326),
            raster_ref=str(scene_tif),
        )
        db.add(scene)
        db.commit()
    finally:
        db.close()

    headers = _auth_header("pdrrmo@tanaw.gov.ph")
    res = client.get(
        "/threat-matrix/heatmap?min_score=0.0&cell_size_m=1500&limit=50",
        headers=headers,
    )
    assert res.status_code == 200
    body = res.json()
    assert "copernicus_dem" in body["metadata"]["slope_source"]
    assert body["features"][0]["properties"]["metrics"]["slope_deg"] == pytest.approx(6.0, abs=0.1)
    assert body["features"][0]["properties"]["factors"]["edge_thinning"] >= 0.79


# ---------------------------------------------------------------------------
# 3. Dual-Dialect PostGIS SQL Verification (Mocked Postgres Session)
# ---------------------------------------------------------------------------


def test_postgis_sql_contract_and_branch_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    sql_upper = POSTGIS_THREAT_MATRIX_SQL.upper()
    for required_token in (
        "ST_SQUAREGRID",
        "ST_TRANSFORM",
        "32651",
        "ST_DISTANCE",
        "ST_DWITHIN",
        "::GEOGRAPHY",
        "ST_EXTERIORRING",
        "ST_ASGEOJSON",
        "FALSE_POSITIVE",
        "DISMISSED",
        "DELTA_NDMI",
        "DELTA_BSI",
    ):
        assert required_token in sql_upper

    fake_row: dict[str, Any] = {
        "cell_id": "angat_500m_1_2",
        "municipality": "norzagaray",
        "geojson": (
            '{"type": "Polygon", "coordinates": [[[121.05, 14.90], [121.055, 14.90], '
            '[121.055, 14.905], [121.05, 14.905], [121.05, 14.90]]]}'
        ),
        "centroid_lat": 14.9025,
        "centroid_lon": 121.0525,
        "distance_to_road_m": 120.0,
        "has_road_layer": 1,
        "road_proximity_score": 0.9048,
        "distance_to_clearing_m": 250.0,
        "clearing_proximity_score": 0.82,
        "slope_deg": 10.0,
        "has_idw_slope": 1,
        "slope_accessibility_score": 0.8966,
        "edge_thinning_score": 0.75,
        "threat_score": 0.85,
    }

    fake_db = MagicMock()
    fake_db.bind.dialect.name = "postgresql"
    fake_db.query.return_value.first.return_value = WatershedBoundary(id=1)
    fake_db.query.return_value.order_by.return_value.first.return_value = None
    fake_db.execute.return_value.mappings.return_value.all.return_value = [fake_row]

    monkeypatch.setattr(tm_svc, "_find_dem_path", lambda _db: None)
    monkeypatch.setattr(tm_svc, "_find_latest_change_map_path", lambda _db: None)

    result = tm_svc.get_threat_heatmap(fake_db, min_tier=ThreatTier.MODERATE)
    assert fake_db.execute.called
    executed_sql = str(fake_db.execute.call_args[0][0])
    assert "ST_SquareGrid" in executed_sql
    assert result.type == "FeatureCollection"
    assert len(result.features) == 1
    assert result.features[0].id == "angat_500m_1_2"
    assert result.features[0].properties.threat_tier == ThreatTier.IMMINENT
    assert result.metadata.road_layer_source == "access_corridors"
    assert result.metadata.slope_source == "events_idw_and_topographic_prior"


# ---------------------------------------------------------------------------
# 4. API Endpoints, GeoJSON Validity, RBAC, Municipality Scoping, 422, Persist
# ---------------------------------------------------------------------------


def test_endpoints_auth_geojson_and_validation() -> None:
    # Unauthenticated requests must be rejected
    assert client.get("/threat-matrix/heatmap").status_code in (401, 403)
    assert client.get("/threat-matrix/imminent").status_code in (401, 403)
    assert client.get("/threat-matrix/summary").status_code in (401, 403)
    assert client.get("/threat-matrix/corridors").status_code in (401, 403)
    assert client.post("/threat-matrix/recompute").status_code in (401, 403)

    headers = _auth_header("pdrrmo@tanaw.gov.ph")

    # Heatmap endpoint + GeoJSON polygon validation
    res_heat = client.get(
        "/threat-matrix/heatmap?min_score=0.0&cell_size_m=1000&limit=100",
        headers=headers,
    )
    assert res_heat.status_code == 200
    heat = res_heat.json()
    assert heat["type"] == "FeatureCollection"
    assert heat["metadata"]["cell_size_m"] == 1000
    assert heat["metadata"]["road_layer_source"] == "access_corridors"
    assert "disclaimer" in heat["metadata"] and len(heat["metadata"]["disclaimer"]) > 20
    assert len(heat["metadata"]["bbox"]) == 4
    assert len(heat["features"]) > 0
    first_feat = heat["features"][0]
    assert first_feat["type"] == "Feature"
    assert first_feat["geometry"]["type"] == "Polygon"
    ring = first_feat["geometry"]["coordinates"][0]
    assert len(ring) == 5 and ring[0] == ring[-1]

    # Imminent endpoint locked to >= 0.75
    res_imm = client.get("/threat-matrix/imminent?cell_size_m=1000", headers=headers)
    assert res_imm.status_code == 200
    imm = res_imm.json()
    assert imm["type"] == "FeatureCollection"
    for feat in imm["features"]:
        assert feat["properties"]["threat_tier"] == "imminent"
        assert feat["properties"]["threat_score"] >= 0.75
        assert feat["properties"]["is_imminent"] is True

    # Summary endpoint
    res_sum = client.get("/threat-matrix/summary?cell_size_m=1000", headers=headers)
    assert res_sum.status_code == 200
    summary = res_sum.json()
    tier_sum = (
        summary["imminent_count"]
        + summary["high_count"]
        + summary["moderate_count"]
        + summary["low_count"]
    )
    assert tier_sum == summary["total_cells"]
    assert summary["total_cells"] > 0
    assert len(summary["top_hotspots"]) <= 5
    assert len(summary["by_municipality"]) >= 1

    # Corridors endpoint
    res_corr = client.get("/threat-matrix/corridors", headers=headers)
    assert res_corr.status_code == 200
    corr = res_corr.json()
    assert corr["type"] == "FeatureCollection"
    assert corr["count"] == len(corr["features"]) == 5
    for feat in corr["features"]:
        assert feat["geometry"]["type"] == "LineString"
        assert len(feat["geometry"]["coordinates"]) >= 2

    # 422 validation checks
    assert client.get("/threat-matrix/heatmap?cell_size_m=100", headers=headers).status_code == 422
    assert client.get("/threat-matrix/heatmap?cell_size_m=3000", headers=headers).status_code == 422
    assert client.get("/threat-matrix/heatmap?lookback_days=10", headers=headers).status_code == 422
    assert client.get("/threat-matrix/heatmap?min_score=1.5", headers=headers).status_code == 422
    assert client.get("/threat-matrix/heatmap?min_tier=extreme", headers=headers).status_code == 422
    assert (
        client.get("/threat-matrix/heatmap?municipality=invalid_city", headers=headers).status_code
        == 422
    )


def test_municipality_scoping_and_recompute_rbac_persistence() -> None:
    pdrrmo_headers = _auth_header("pdrrmo@tanaw.gov.ph")
    norz_headers = _auth_header("drrmo.norzagaray@tanaw.gov.ph")
    viewer_headers = _create_viewer_token()

    # Municipal user is locked to Norzagaray even when requesting ?municipality=drt
    norz_heat = client.get(
        "/threat-matrix/heatmap?municipality=drt&min_score=0.0&cell_size_m=1000",
        headers=norz_headers,
    )
    assert norz_heat.status_code == 200
    for feat in norz_heat.json()["features"]:
        assert feat["properties"]["municipality"] == Municipality.NORZAGARAY.value

    norz_sum = client.get(
        "/threat-matrix/summary?municipality=drt&cell_size_m=1000",
        headers=norz_headers,
    )
    assert norz_sum.status_code == 200
    assert [m["municipality"] for m in norz_sum.json()["by_municipality"]] == ["norzagaray"]

    norz_corr = client.get("/threat-matrix/corridors?municipality=drt", headers=norz_headers)
    assert norz_corr.status_code == 200
    assert norz_corr.json()["count"] >= 1
    for feat in norz_corr.json()["features"]:
        assert feat["properties"]["municipality"] == "norzagaray"

    # Viewer cannot recompute/persist
    res_forbidden = client.post("/threat-matrix/recompute?cell_size_m=1000", headers=viewer_headers)
    assert res_forbidden.status_code == 403

    # PDRRMO admin can recompute and persist threat_zones snapshot idempotently
    res_rec1 = client.post("/threat-matrix/recompute?cell_size_m=1000", headers=pdrrmo_headers)
    assert res_rec1.status_code == 200
    rec1 = res_rec1.json()
    assert rec1["status"] == "ok"
    assert rec1["persisted_cells"] > 0

    db = SessionLocal()
    try:
        assert (
            db.query(ThreatZone).filter(ThreatZone.cell_size_m == 1000).count()
            == rec1["persisted_cells"]
        )
    finally:
        db.close()

    # Second recompute with JSON body replaces snapshot cleanly without duplicate errors
    res_rec2 = client.post(
        "/threat-matrix/recompute",
        json={"cell_size_m": 1000, "lookback_days": 60},
        headers=pdrrmo_headers,
    )
    assert res_rec2.status_code == 200
    rec2 = res_rec2.json()
    assert rec2["persisted_cells"] == rec1["persisted_cells"]
    assert rec2["lookback_days"] == 60
