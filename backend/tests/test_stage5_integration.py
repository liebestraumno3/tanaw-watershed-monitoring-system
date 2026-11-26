"""Phase 3 End-to-End Integration, Migration, Cross-Engine, GeoJSON, and RBAC Tests for Stage 5."""
from __future__ import annotations

import importlib.util
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from alembic.config import Config
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text

from app.core.enums import (
    AlertSeverity,
    AlertStatus,
    DetectorLayer,
    EnvironmentalAlertType,
    Municipality,
    Office,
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
    RunoffSimulation,
    User,
)
from app.services import ml_persistence
from app.services.hydrology import (
    POSTGIS_DOWNSTREAM_ROUTING_SQL,
    POSTGIS_DOWNSTREAM_ROUTING_WKT_SQL,
)
from app.services.microclimate import POSTGIS_SUSTAINED_CLUSTERS_SQL
from app.services.threat_matrix import POSTGIS_THREAT_MATRIX_SQL
from seed_demo_data import DEFAULT_PASSWORD

client = TestClient(app)

EXPECTED_STAGE5_PATHS = {
    # 5 /threat-matrix/*
    "/threat-matrix/heatmap",
    "/threat-matrix/imminent",
    "/threat-matrix/summary",
    "/threat-matrix/recompute",
    "/threat-matrix/corridors",
    # 4 /hydrology/*
    "/hydrology/simulations",
    "/hydrology/simulations/{event_id}",
    "/hydrology/simulate",
    "/hydrology/summary",
    # 6 /environmental-alerts/*
    "/environmental-alerts/erosion",
    "/environmental-alerts/erosion/{alert_id}",
    "/environmental-alerts/microclimate-reports",
    "/environmental-alerts/microclimate-reports/analyze",
    "/environmental-alerts/evaluate-event/{event_id}",
    "/environmental-alerts/summary",
}


def _naive_utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _login_headers(email: str, password: str = DEFAULT_PASSWORD) -> dict[str, str]:
    res = client.post("/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, f"Login failed for {email}: {res.text}"
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _viewer_headers() -> dict[str, str]:
    db = SessionLocal()
    try:
        viewer = db.query(User).filter(User.email == "stage5.viewer@tanaw.gov.ph").first()
        if viewer is None:
            viewer = User(
                name="Stage 5 Viewer",
                office=Office.PDRRMO,
                municipality=None,
                email="stage5.viewer@tanaw.gov.ph",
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


def _box_wkt(minx: float, miny: float, maxx: float, maxy: float) -> str:
    return (
        f"POLYGON(({minx} {miny}, {maxx} {miny}, {maxx} {maxy}, {minx} {maxy}, {minx} {miny}))"
    )


def _assert_all_numbers_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite number at {path}: {obj}"
    elif isinstance(obj, dict):
        for key, val in obj.items():
            _assert_all_numbers_finite(val, f"{path}.{key}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_numbers_finite(item, f"{path}[{idx}]")


def _iter_coords(coords: Any):
    if isinstance(coords, (list, tuple)) and coords:
        if isinstance(coords[0], (int, float)):
            yield float(coords[0]), float(coords[1])
        else:
            for item in coords:
                yield from _iter_coords(item)


def _assert_valid_angat_geojson_fc(
    payload: dict[str, Any],
    *,
    expected_geom_types: set[str],
    require_non_empty: bool = True,
) -> None:
    assert payload.get("type") == "FeatureCollection"
    features = payload.get("features")
    assert isinstance(features, list)
    if require_non_empty:
        assert len(features) > 0
    for feat in features:
        assert feat.get("type") == "Feature"
        geom = feat.get("geometry")
        assert isinstance(geom, dict)
        assert geom.get("type") in expected_geom_types
        coords = list(_iter_coords(geom.get("coordinates", [])))
        assert len(coords) > 0
        for lon, lat in coords:
            assert 120.0 < lon < 122.0, f"Longitude out of Angat WGS84 range: {lon}"
            assert 14.0 < lat < 16.0, f"Latitude out of Angat WGS84 range: {lat}"
    _assert_all_numbers_finite(payload)


# ---------------------------------------------------------------------------
# 1. Alembic Migration a7b3c9d1e5f2 Upgrade / Downgrade on Fresh SQLite DB
# ---------------------------------------------------------------------------


def test_alembic_a7b3c9d1e5f2_upgrade_and_downgrade_fresh_sqlite(tmp_path: Path) -> None:
    backend_root = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(backend_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_root / "alembic"))
    script = ScriptDirectory.from_config(alembic_cfg)

    heads = script.get_heads()
    assert heads == ["a7b3c9d1e5f2"]
    rev = script.get_revision("a7b3c9d1e5f2")
    assert rev is not None and rev.down_revision == "f1a4b9c8d2e7"

    mig_path = (
        backend_root
        / "alembic"
        / "versions"
        / "a7b3c9d1e5f2_add_predictive_intelligence_tables.py"
    )
    spec = importlib.util.spec_from_file_location("mig_a7b3c9d1e5f2", mig_path)
    assert spec is not None and spec.loader is not None
    mig_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig_mod)

    db_path = tmp_path / "alembic_stage5.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    expected_tables = {
        "access_corridors",
        "threat_zones",
        "runoff_simulations",
        "environmental_risk_alerts",
        "microclimate_reports",
    }
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE degradation_events (id INTEGER PRIMARY KEY, scene_id INTEGER NOT NULL)"
                )
            )
            conn.execute(
                text(
                    "CREATE TABLE alerts (id INTEGER PRIMARY KEY, event_id INTEGER NOT NULL)"
                )
            )
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                mig_mod.upgrade()

            tables_after_up = set(inspect(conn).get_table_names())
            assert expected_tables.issubset(tables_after_up)

            # Spot-check key Stage 5 columns
            runoff_cols = {c["name"] for c in inspect(conn).get_columns("runoff_simulations")}
            assert {"triggered_by", "mannings_n_pre", "mannings_n_post", "flood_volume_delta_m3"}.issubset(
                runoff_cols
            )
            erosion_cols = {
                c["name"] for c in inspect(conn).get_columns("environmental_risk_alerts")
            }
            assert {"alert_id", "alert_type", "landslide_susceptibility_index", "soil_loss_t_ha_yr"}.issubset(
                erosion_cols
            )

            with Operations.context(ctx):
                mig_mod.downgrade()

            tables_after_down = set(inspect(conn).get_table_names())
            assert expected_tables.isdisjoint(tables_after_down)
            assert {"degradation_events", "alerts"}.issubset(tables_after_down)
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 2. End-to-End RF Persistence Hook Triggering & Zero Double-Counting
# ---------------------------------------------------------------------------


def test_rf_persistence_hook_triggers_runoff_and_erosion_without_duplicate_alerts() -> None:
    headers = _login_headers("pdrrmo@tanaw.gov.ph")

    alerts_before = client.get("/alerts/summary", headers=headers)
    dash_before = client.get("/dashboard/summary", headers=headers)
    assert alerts_before.status_code == 200
    assert dash_before.status_code == 200
    base_alerts_count = alerts_before.json()["active_alerts_count"]
    base_alerts_ha = float(alerts_before.json()["hectares_lost_this_month"])
    base_dash_ha = float(dash_before.json()["hectares_lost_this_month"])

    now_utc = _naive_utc_now()
    scene_wkt = _box_wkt(121.00, 14.84, 121.22, 15.08)
    cand_wkt = _box_wkt(121.062, 14.932, 121.065, 14.935)
    cand_ha = 4.25

    db = SessionLocal()
    try:
        initial_alert_rows = db.query(Alert).count()
        scene = ml_persistence.persist_scene_result(
            db,
            capture_date=now_utc,
            source="sentinel-2",
            cloud_cover_pct=2.0,
            raster_ref=f"s2://stage5-e2e-hook-{uuid4().hex[:8]}.tif",
            scene_geometry_wkt=scene_wkt,
            candidates=[
                {
                    "hectares_estimate": cand_ha,
                    "delta_ndvi_mean": -0.46,
                    "detector_layer": "both",
                    "confidence_score": 0.94,
                    "slope_deg": 38.5,
                    "elevation_m": 320.0,
                    "rainfall_7d_mm": 120.0,
                    "rainfall_30d_mm": 340.0,
                    "feature_snapshot": {
                        "pre_ndvi": 0.78,
                        "ndvi": 0.32,
                        "delta_ndmi": -0.12,
                        "delta_bsi": 0.09,
                    },
                }
            ],
            candidate_geometries_wkt=[cand_wkt],
            correlate_alerts=True,
        )

        events = db.query(DegradationEvent).filter(DegradationEvent.scene_id == scene.id).all()
        assert len(events) == 1
        ev = events[0]

        # Zero duplicate rows in `alerts`, monotonic severity escalation
        ev_alerts = db.query(Alert).filter(Alert.event_id == ev.id).all()
        assert len(ev_alerts) == 1
        assert db.query(Alert).count() == initial_alert_rows + 1
        primary_alert = ev_alerts[0]
        assert primary_alert.severity == AlertSeverity.ELEVATED

        # RunoffSimulation automatically triggered by RF/BOTH hook
        sims = db.query(RunoffSimulation).filter(RunoffSimulation.event_id == ev.id).all()
        assert len(sims) == 1
        sim = sims[0]
        assert sim.triggered_by == "rf_auto"
        assert sim.mannings_n_post < sim.mannings_n_pre
        assert sim.flood_volume_delta_m3 > 0.0
        assert sim.peak_discharge_delta_m3s > 0.0
        assert sim.downstream_dam in {"Angat Dam", "Ipo Dam", "Bustos Dam"}

        # EnvironmentalRiskAlert automatically triggered by >30 deg steep slope hook
        env_alerts = (
            db.query(EnvironmentalRiskAlert)
            .filter(
                EnvironmentalRiskAlert.event_id == ev.id,
                EnvironmentalRiskAlert.alert_type == EnvironmentalAlertType.EROSION_LANDSLIDE,
            )
            .all()
        )
        assert len(env_alerts) == 1
        env_alert = env_alerts[0]
        assert env_alert.alert_id == primary_alert.id
        assert env_alert.risk_level == "critical"
        assert env_alert.severity == AlertSeverity.ELEVATED
        assert env_alert.slope_deg == pytest.approx(38.5)
        assert env_alert.landslide_susceptibility_index > 0.6

        # Fallback hook when correlate_alerts=False on a pure RANDOM_FOREST steep-slope event
        cand2_wkt = _box_wkt(121.155, 15.030, 121.158, 15.033)
        scene2 = ml_persistence.persist_scene_result(
            db,
            capture_date=now_utc - timedelta(days=2),
            source="sentinel-2",
            cloud_cover_pct=1.5,
            raster_ref=f"s2://stage5-e2e-nocorr-{uuid4().hex[:8]}.tif",
            scene_geometry_wkt=scene_wkt,
            candidates=[
                {
                    "hectares_estimate": 2.8,
                    "delta_ndvi_mean": -0.39,
                    "detector_layer": "random_forest",
                    "confidence_score": 0.89,
                    "slope_deg": 33.5,
                    "elevation_m": 410.0,
                    "rainfall_7d_mm": 60.0,
                }
            ],
            candidate_geometries_wkt=[cand2_wkt],
            correlate_alerts=False,
        )
        ev2 = db.query(DegradationEvent).filter(DegradationEvent.scene_id == scene2.id).one()
        assert db.query(Alert).filter(Alert.event_id == ev2.id).count() == 0
        sim2 = db.query(RunoffSimulation).filter(RunoffSimulation.event_id == ev2.id).one()
        assert sim2.triggered_by == "rf_auto"
        assert sim2.flood_volume_delta_m3 > 0.0
        env2 = db.query(EnvironmentalRiskAlert).filter(EnvironmentalRiskAlert.event_id == ev2.id).one()
        assert env2.alert_id is None
        assert env2.alert_type == EnvironmentalAlertType.EROSION_LANDSLIDE
        assert env2.slope_deg == pytest.approx(33.5)
    finally:
        db.close()

    # Verify /alerts/summary and /dashboard/summary do NOT double-count hectares
    alerts_after = client.get("/alerts/summary", headers=headers)
    dash_after = client.get("/dashboard/summary", headers=headers)
    assert alerts_after.status_code == 200
    assert dash_after.status_code == 200
    assert alerts_after.json()["active_alerts_count"] == base_alerts_count + 1
    assert float(alerts_after.json()["hectares_lost_this_month"]) == pytest.approx(
        base_alerts_ha + cand_ha, abs=0.01
    )
    assert float(dash_after.json()["hectares_lost_this_month"]) == pytest.approx(
        base_dash_ha + cand_ha, abs=0.01
    )


# ---------------------------------------------------------------------------
# 3. Cross-Engine Flow: Threat Matrix Shift & Sustained Micro-Climate Patch
# ---------------------------------------------------------------------------


def test_cross_engine_flow_threat_matrix_shift_and_microclimate_cluster() -> None:
    headers = _login_headers("pdrrmo@tanaw.gov.ph")

    # Baseline heatmap near Norzagaray-Angat Dam Access Highway corridor (121.106, 14.914)
    target_lon, target_lat = 121.106, 14.914
    hm_before_res = client.get(
        "/threat-matrix/heatmap",
        params={"min_tier": "low", "cell_size_m": 500, "limit": 1000},
        headers=headers,
    )
    assert hm_before_res.status_code == 200
    hm_before = hm_before_res.json()
    _assert_valid_angat_geojson_fc(hm_before, expected_geom_types={"Polygon"})

    def _nearest_cell_score(fc: dict[str, Any]) -> tuple[str, float]:
        best_id = ""
        best_dist = float("inf")
        best_score = -1.0
        for feat in fc["features"]:
            c = feat["properties"]["centroid"]
            dist = math.hypot(c["lng"] - target_lon, c["lat"] - target_lat)
            if dist < best_dist:
                best_dist = dist
                best_id = feat["properties"]["cell_id"]
                best_score = float(feat["properties"]["threat_score"])
        return best_id, best_score

    before_cell_id, before_score = _nearest_cell_score(hm_before)

    # Persist 2 non-overlapping degraded scenes >= 30 days apart within 500m along the highway
    now_utc = _naive_utc_now()
    scene_wkt = _box_wkt(121.00, 14.84, 121.22, 15.08)
    patch1_wkt = _box_wkt(121.1030, 14.9130, 121.1055, 14.9155)
    patch2_wkt = _box_wkt(121.1060, 14.9130, 121.1085, 14.9155)

    db = SessionLocal()
    try:
        s1 = ml_persistence.persist_scene_result(
            db,
            capture_date=now_utc - timedelta(days=35),
            source="sentinel-2",
            cloud_cover_pct=2.0,
            raster_ref=f"s2://stage5-cluster-t0-{uuid4().hex[:8]}.tif",
            scene_geometry_wkt=scene_wkt,
            candidates=[
                {
                    "hectares_estimate": 3.4,
                    "delta_ndvi_mean": -0.43,
                    "detector_layer": "both",
                    "confidence_score": 0.95,
                    "elevation_m": 220.0,
                    "thermal_hotspot_detected": True,
                    "feature_snapshot": {
                        "pre_ndvi": 0.79,
                        "ndvi": 0.36,
                        "delta_ndmi": -0.11,
                        "delta_bsi": 0.08,
                    },
                }
            ],
            candidate_geometries_wkt=[patch1_wkt],
            correlate_alerts=True,
        )
        s2 = ml_persistence.persist_scene_result(
            db,
            capture_date=now_utc - timedelta(days=1),
            source="sentinel-2",
            cloud_cover_pct=1.8,
            raster_ref=f"s2://stage5-cluster-t34-{uuid4().hex[:8]}.tif",
            scene_geometry_wkt=scene_wkt,
            candidates=[
                {
                    "hectares_estimate": 3.8,
                    "delta_ndvi_mean": -0.47,
                    "detector_layer": "both",
                    "confidence_score": 0.96,
                    "elevation_m": 230.0,
                    "feature_snapshot": {
                        "pre_ndvi": 0.78,
                        "ndvi": 0.31,
                        "delta_ndmi": -0.13,
                        "delta_bsi": 0.10,
                    },
                }
            ],
            candidate_geometries_wkt=[patch2_wkt],
            correlate_alerts=True,
        )
        ev1_id = db.query(DegradationEvent.id).filter(DegradationEvent.scene_id == s1.id).scalar()
        ev2_id = db.query(DegradationEvent.id).filter(DegradationEvent.scene_id == s2.id).scalar()
    finally:
        db.close()

    # Threat matrix heatmap shifts upward near the corridor/edge and produces imminent zones
    hm_after_res = client.get(
        "/threat-matrix/heatmap",
        params={"min_tier": "low", "cell_size_m": 500, "limit": 1000},
        headers=headers,
    )
    assert hm_after_res.status_code == 200
    hm_after = hm_after_res.json()
    after_cell_id, after_score = _nearest_cell_score(hm_after)
    assert after_cell_id == before_cell_id
    assert after_score > before_score
    assert after_score >= 0.75

    imminent_res = client.get("/threat-matrix/imminent", headers=headers)
    assert imminent_res.status_code == 200
    imminent_fc = imminent_res.json()
    _assert_valid_angat_geojson_fc(imminent_fc, expected_geom_types={"Polygon"})
    assert any(
        f["properties"]["cell_id"] == before_cell_id and f["properties"]["is_imminent"] is True
        for f in imminent_fc["features"]
    )

    # Micro-climate analyzer detects sustained >=30-day wide patch and generates valid GeoJSON report
    analyze_res = client.post(
        "/environmental-alerts/microclimate-reports/analyze",
        json={
            "min_patch_hectares": 5.0,
            "min_persistence_days": 30.0,
            "cluster_eps_m": 500.0,
            "persist": True,
        },
        headers=headers,
    )
    assert analyze_res.status_code == 200, analyze_res.text
    mc_fc = analyze_res.json()
    _assert_valid_angat_geojson_fc(mc_fc, expected_geom_types={"Polygon", "MultiPolygon"})

    matching = [
        f
        for f in mc_fc["features"]
        if ev1_id in f["properties"]["event_ids"] and ev2_id in f["properties"]["event_ids"]
    ]
    assert len(matching) == 1
    props = matching[0]["properties"]
    assert props["total_hectares_lost"] >= 7.0
    assert props["persistence_days"] >= 30.0
    assert props["qualification_basis"] == "multi_scene_sustained"
    assert props["lst_increase_c"] > 0.0
    assert props["fire_thermal_co_occurrence"] is True


# ---------------------------------------------------------------------------
# 4. All 15 New Routes, GeoJSON/WGS84/Finite Contracts, and RBAC Enforcement
# ---------------------------------------------------------------------------


def test_all_15_stage5_routes_geojson_wgs84_finite_and_rbac() -> None:
    # 1. Verify all 15 Stage 5 routes are registered in FastAPI OpenAPI schema
    openapi_paths = set(app.openapi()["paths"].keys())
    stage5_paths = {
        p
        for p in openapi_paths
        if any(p.startswith(prefix) for prefix in ("/threat-matrix", "/hydrology", "/environmental-alerts"))
    }
    assert stage5_paths == EXPECTED_STAGE5_PATHS
    assert len(stage5_paths) == 15

    # 2. Seed one steep-slope RF event in Norzagaray and one in DRT for RBAC & route checks
    now_utc = _naive_utc_now()
    scene_wkt = _box_wkt(121.00, 14.84, 121.22, 15.08)
    norz_wkt = _box_wkt(121.045, 14.910, 121.048, 14.913)
    drt_wkt = _box_wkt(121.165, 15.015, 121.168, 15.018)

    db = SessionLocal()
    try:
        s_norz = ml_persistence.persist_scene_result(
            db,
            capture_date=now_utc,
            source="sentinel-2",
            cloud_cover_pct=1.0,
            raster_ref=f"s2://stage5-rbac-norz-{uuid4().hex[:8]}.tif",
            scene_geometry_wkt=scene_wkt,
            candidates=[
                {
                    "hectares_estimate": 3.5,
                    "delta_ndvi_mean": -0.44,
                    "detector_layer": "both",
                    "confidence_score": 0.92,
                    "slope_deg": 36.0,
                    "rainfall_7d_mm": 110.0,
                }
            ],
            candidate_geometries_wkt=[norz_wkt],
            correlate_alerts=True,
        )
        s_drt = ml_persistence.persist_scene_result(
            db,
            capture_date=now_utc - timedelta(days=3),
            source="sentinel-2",
            cloud_cover_pct=1.0,
            raster_ref=f"s2://stage5-rbac-drt-{uuid4().hex[:8]}.tif",
            scene_geometry_wkt=scene_wkt,
            candidates=[
                {
                    "hectares_estimate": 3.0,
                    "delta_ndvi_mean": -0.41,
                    "detector_layer": "both",
                    "confidence_score": 0.91,
                    "slope_deg": 34.0,
                    "rainfall_7d_mm": 50.0,
                }
            ],
            candidate_geometries_wkt=[drt_wkt],
            correlate_alerts=True,
        )
        norz_ev_id = db.query(DegradationEvent.id).filter(DegradationEvent.scene_id == s_norz.id).scalar()
        drt_ev_id = db.query(DegradationEvent.id).filter(DegradationEvent.scene_id == s_drt.id).scalar()
        norz_erosion_id = (
            db.query(EnvironmentalRiskAlert.id)
            .filter(EnvironmentalRiskAlert.event_id == norz_ev_id)
            .scalar()
        )
        drt_erosion_id = (
            db.query(EnvironmentalRiskAlert.id)
            .filter(EnvironmentalRiskAlert.event_id == drt_ev_id)
            .scalar()
        )
    finally:
        db.close()

    # Unauthenticated check
    assert client.get("/threat-matrix/summary").status_code == 401
    assert client.get("/hydrology/summary").status_code == 401
    assert client.get("/environmental-alerts/summary").status_code == 401

    pdrrmo_headers = _login_headers("pdrrmo@tanaw.gov.ph")
    norz_headers = _login_headers("drrmo.norzagaray@tanaw.gov.ph")
    viewer_headers = _viewer_headers()

    # 3. Exercise all 15 endpoints as province-wide PDRRMO admin & validate GeoJSON/finite numbers
    r_tm_hm = client.get("/threat-matrix/heatmap", params={"min_tier": "low"}, headers=pdrrmo_headers)
    assert r_tm_hm.status_code == 200
    _assert_valid_angat_geojson_fc(r_tm_hm.json(), expected_geom_types={"Polygon"})

    r_tm_imm = client.get("/threat-matrix/imminent", headers=pdrrmo_headers)
    assert r_tm_imm.status_code == 200
    _assert_valid_angat_geojson_fc(
        r_tm_imm.json(), expected_geom_types={"Polygon"}, require_non_empty=False
    )

    r_tm_sum = client.get("/threat-matrix/summary", headers=pdrrmo_headers)
    assert r_tm_sum.status_code == 200
    _assert_all_numbers_finite(r_tm_sum.json())

    r_tm_recomp = client.post(
        "/threat-matrix/recompute",
        json={"cell_size_m": 1000, "lookback_days": 90},
        headers=pdrrmo_headers,
    )
    assert r_tm_recomp.status_code == 200
    _assert_all_numbers_finite(r_tm_recomp.json())

    r_tm_corr = client.get("/threat-matrix/corridors", headers=pdrrmo_headers)
    assert r_tm_corr.status_code == 200
    _assert_valid_angat_geojson_fc(r_tm_corr.json(), expected_geom_types={"LineString"})

    r_hy_list = client.get("/hydrology/simulations", headers=pdrrmo_headers)
    assert r_hy_list.status_code == 200
    _assert_valid_angat_geojson_fc(r_hy_list.json(), expected_geom_types={"Polygon"})

    r_hy_ev = client.get(f"/hydrology/simulations/{norz_ev_id}", headers=pdrrmo_headers)
    assert r_hy_ev.status_code == 200
    _assert_all_numbers_finite(r_hy_ev.json())

    r_hy_sim = client.post(
        "/hydrology/simulate",
        json={
            "event_id": norz_ev_id,
            "scenario_name": "extreme_typhoon",
            "rainfall_mm": 350.0,
            "duration_hours": 6.0,
            "persist": True,
        },
        headers=pdrrmo_headers,
    )
    assert r_hy_sim.status_code == 200
    _assert_all_numbers_finite(r_hy_sim.json())

    r_hy_sum = client.get("/hydrology/summary", headers=pdrrmo_headers)
    assert r_hy_sum.status_code == 200
    _assert_all_numbers_finite(r_hy_sum.json())

    r_ea_list = client.get("/environmental-alerts/erosion", headers=pdrrmo_headers)
    assert r_ea_list.status_code == 200
    _assert_valid_angat_geojson_fc(r_ea_list.json(), expected_geom_types={"Polygon"})

    r_ea_patch = client.patch(
        f"/environmental-alerts/erosion/{norz_erosion_id}",
        json={"status": AlertStatus.ACKNOWLEDGED.value},
        headers=pdrrmo_headers,
    )
    assert r_ea_patch.status_code == 200
    assert r_ea_patch.json()["status"] == AlertStatus.ACKNOWLEDGED.value
    _assert_all_numbers_finite(r_ea_patch.json())

    r_ea_eval = client.post(
        f"/environmental-alerts/evaluate-event/{norz_ev_id}",
        headers=pdrrmo_headers,
    )
    assert r_ea_eval.status_code == 200
    assert r_ea_eval.json()["triggered"] is True
    _assert_all_numbers_finite(r_ea_eval.json())

    r_mc_analyze = client.post(
        "/environmental-alerts/microclimate-reports/analyze",
        json={"min_patch_hectares": 1.0, "min_persistence_days": 0.0, "persist": True},
        headers=pdrrmo_headers,
    )
    assert r_mc_analyze.status_code == 200
    _assert_valid_angat_geojson_fc(
        r_mc_analyze.json(),
        expected_geom_types={"Polygon", "MultiPolygon"},
    )

    r_mc_list = client.get("/environmental-alerts/microclimate-reports", headers=pdrrmo_headers)
    assert r_mc_list.status_code == 200
    _assert_valid_angat_geojson_fc(
        r_mc_list.json(),
        expected_geom_types={"Polygon", "MultiPolygon"},
    )

    r_ea_sum = client.get("/environmental-alerts/summary", headers=pdrrmo_headers)
    assert r_ea_sum.status_code == 200
    _assert_all_numbers_finite(r_ea_sum.json())

    # 4. Viewer RBAC: 403 on all mutation/persist routes; 200 on non-persisted simulations/queries
    assert (
        client.post(
            "/threat-matrix/recompute",
            json={"cell_size_m": 1000},
            headers=viewer_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/hydrology/simulate",
            json={"event_id": norz_ev_id, "persist": True},
            headers=viewer_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/hydrology/simulate",
            json={"hectares_lost": 2.0, "slope_deg": 20.0, "ndvi_delta": -0.3, "persist": False},
            headers=viewer_headers,
        ).status_code
        == 200
    )
    assert (
        client.patch(
            f"/environmental-alerts/erosion/{norz_erosion_id}",
            json={"status": AlertStatus.NOTIFIED.value},
            headers=viewer_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/environmental-alerts/evaluate-event/{norz_ev_id}",
            headers=viewer_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/environmental-alerts/microclimate-reports/analyze",
            json={"persist": True},
            headers=viewer_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/environmental-alerts/microclimate-reports/analyze",
            json={"min_patch_hectares": 1.0, "min_persistence_days": 0.0, "persist": False},
            headers=viewer_headers,
        ).status_code
        == 200
    )

    # 5. municipal_drrmo (Norzagaray) scoping lock even when requesting ?municipality=drt
    r_norz_hm = client.get(
        "/threat-matrix/heatmap",
        params={"municipality": "drt", "min_tier": "low"},
        headers=norz_headers,
    )
    assert r_norz_hm.status_code == 200
    assert all(
        f["properties"]["municipality"] == Municipality.NORZAGARAY.value
        for f in r_norz_hm.json()["features"]
    )

    r_norz_hy = client.get(
        "/hydrology/simulations",
        params={"municipality": "drt"},
        headers=norz_headers,
    )
    assert r_norz_hy.status_code == 200
    assert all(
        f["properties"]["municipality"] == Municipality.NORZAGARAY.value
        for f in r_norz_hy.json()["features"]
    )
    assert client.get(f"/hydrology/simulations/{drt_ev_id}", headers=norz_headers).status_code == 404

    r_norz_ea = client.get(
        "/environmental-alerts/erosion",
        params={"municipality": "drt"},
        headers=norz_headers,
    )
    assert r_norz_ea.status_code == 200
    assert all(
        f["properties"]["municipality"] == Municipality.NORZAGARAY.value
        for f in r_norz_ea.json()["features"]
    )
    assert (
        client.patch(
            f"/environmental-alerts/erosion/{drt_erosion_id}",
            json={"status": AlertStatus.ACKNOWLEDGED.value},
            headers=norz_headers,
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/environmental-alerts/evaluate-event/{drt_ev_id}",
            headers=norz_headers,
        ).status_code
        == 404
    )

    r_norz_mc = client.get(
        "/environmental-alerts/microclimate-reports",
        params={"municipality": "drt"},
        headers=norz_headers,
    )
    assert r_norz_mc.status_code == 200
    assert all(
        f["properties"]["municipality"] == Municipality.NORZAGARAY.value
        for f in r_norz_mc.json()["features"]
    )

    # Invalid municipality filter returns 422 for province-wide user
    assert (
        client.get(
            "/threat-matrix/heatmap",
            params={"municipality": "invalid_mun"},
            headers=pdrrmo_headers,
        ).status_code
        == 422
    )
    # Clean up microclimate reports created during test if needed (fixture resets DB anyway)
    assert MicroclimateReport.__tablename__ == "microclimate_reports"


# ---------------------------------------------------------------------------
# 5. PostGIS 3.5 SQL Parameterization & Syntax Audit
# ---------------------------------------------------------------------------


def test_stage5_postgis_sql_parameterization_and_syntax_audit() -> None:
    for sql_str in (
        POSTGIS_THREAT_MATRIX_SQL,
        POSTGIS_DOWNSTREAM_ROUTING_SQL,
        POSTGIS_DOWNSTREAM_ROUTING_WKT_SQL,
        POSTGIS_SUSTAINED_CLUSTERS_SQL,
    ):
        assert "{" not in sql_str and "}" not in sql_str

    assert "ST_SquareGrid" in POSTGIS_THREAT_MATRIX_SQL
    assert "ST_Transform" in POSTGIS_THREAT_MATRIX_SQL
    assert "::geography" in POSTGIS_THREAT_MATRIX_SQL
    assert "ST_DWithin" in POSTGIS_THREAT_MATRIX_SQL
    assert "ST_ExteriorRing" in POSTGIS_THREAT_MATRIX_SQL
    assert "ST_AsGeoJSON" in POSTGIS_THREAT_MATRIX_SQL
    for bind_param in (":cell_size_m", ":ref_now", ":cutoff_date", ":municipality"):
        assert bind_param in POSTGIS_THREAT_MATRIX_SQL

    assert "ST_Distance" in POSTGIS_DOWNSTREAM_ROUTING_SQL
    assert "ST_MakeLine" in POSTGIS_DOWNSTREAM_ROUTING_SQL
    assert "ST_AsGeoJSON" in POSTGIS_DOWNSTREAM_ROUTING_SQL
    assert ":event_id" in POSTGIS_DOWNSTREAM_ROUTING_SQL
    assert "ST_GeomFromText(:geometry_wkt, 4326)" in POSTGIS_DOWNSTREAM_ROUTING_WKT_SQL

    assert "ST_ClusterDBSCAN" in POSTGIS_SUSTAINED_CLUSTERS_SQL
    assert "ST_Union" in POSTGIS_SUSTAINED_CLUSTERS_SQL
    assert "ST_Transform(de.geometry, 32651)" in POSTGIS_SUSTAINED_CLUSTERS_SQL
    assert ":cluster_eps_m" in POSTGIS_SUSTAINED_CLUSTERS_SQL
