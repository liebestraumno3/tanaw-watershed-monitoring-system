"""Comprehensive unit, spatial parity, hook, API, and RBAC tests for Stage 5 Hydrology."""
from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
from shapely.geometry import box

from app.core.enums import (
    DetectorLayer,
    EventStatus,
    Municipality,
    Office,
    RunoffRiskTier,
)
from app.core.security import hash_password
from app.db.session import SessionLocal
from app.main import app
from app.models.models import DegradationEvent, NdviScene, RunoffSimulation, User
from app.services import hydrology as hydrology_service
from app.services import ml_persistence
from app.services.correlation import correlate_event
from app.services.hydrology import (
    MONSOON_PRESETS,
    POSTGIS_DOWNSTREAM_ROUTING_SQL,
    POSTGIS_DOWNSTREAM_ROUTING_WKT_SQL,
    amc_adjusted_curve_number,
    build_triangular_hydrograph,
    canopy_cover_from_ndvi,
    classify_runoff_risk_tier,
    compute_runoff_hydraulics,
    huang_slope_adjusted_cn,
    mannings_n_from_canopy,
    resolve_downstream_routing,
    resolve_event_ndvi_pair,
    trigger_rf_runoff_simulation,
)
from seed_demo_data import DEFAULT_PASSWORD


def _login_headers(client: TestClient, email: str, password: str = DEFAULT_PASSWORD) -> dict[str, str]:
    res = client.post("/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _create_scene_and_event(
    db: Any,
    *,
    municipality: Municipality = Municipality.NORZAGARAY,
    detector_layer: DetectorLayer = DetectorLayer.BOTH,
    hectares_lost: float = 4.5,
    ndvi_delta: float = -0.45,
    slope_deg: float | None = 24.0,
    rainfall_7d_mm: float | None = 80.0,
    feature_snapshot: dict[str, Any] | None = None,
    with_alert: bool = True,
) -> tuple[NdviScene, DegradationEvent]:
    coords = {
        Municipality.NORZAGARAY: (121.055, 14.920, 121.060, 14.925),
        Municipality.DRT: (121.150, 15.020, 121.155, 15.025),
        Municipality.SAN_JOSE_DEL_MONTE: (121.010, 14.855, 121.015, 14.860),
    }[municipality]

    scene = NdviScene(
        capture_date=datetime(2026, 5, 10, 8, 0, 0),
        source="sentinel-2",
        cloud_cover_pct=3.5,
        geometry=from_shape(box(*coords), srid=4326),
        raster_ref="mock://hydrology-test-scene.tif",
    )
    db.add(scene)
    db.flush()

    event = DegradationEvent(
        scene_id=scene.id,
        geometry=from_shape(box(*coords), srid=4326),
        hectares_lost=hectares_lost,
        ndvi_delta=ndvi_delta,
        detector_layer=detector_layer,
        confidence_score=0.93,
        status=EventStatus.NEW,
        reviewed=False,
        slope_deg=slope_deg,
        rainfall_7d_mm=rainfall_7d_mm,
        feature_snapshot=feature_snapshot,
    )
    db.add(event)
    db.flush()

    if with_alert:
        correlate_event(db, event, municipality)
    db.commit()
    db.refresh(event)
    return scene, event


def test_mannings_n_drop_and_canopy_resolution() -> None:
    c_forest = canopy_cover_from_ndvi(0.80)
    c_bare = canopy_cover_from_ndvi(0.15)
    assert c_forest == pytest.approx(1.0)
    assert c_bare == pytest.approx(0.0)

    n_forest = mannings_n_from_canopy(c_forest)
    n_bare = mannings_n_from_canopy(c_bare)
    assert n_forest == pytest.approx(0.40)
    assert n_bare == pytest.approx(0.035)
    assert n_bare < n_forest

    # Snapshot extraction vs deterministic fallback
    pre_snap, post_snap = resolve_event_ndvi_pair(
        {"pre_ndvi": 0.81, "ndvi": 0.24},
        ndvi_delta=-0.50,
    )
    assert pre_snap == pytest.approx(0.81)
    assert post_snap == pytest.approx(0.24)

    pre_fb, post_fb = resolve_event_ndvi_pair(None, ndvi_delta=-0.42)
    assert pre_fb == pytest.approx(0.78)
    assert post_fb == pytest.approx(0.36)

    hyd = compute_runoff_hydraulics(
        hectares_affected=5.0,
        slope_deg=25.0,
        slope_estimated=False,
        ndvi_pre=pre_fb,
        ndvi_post=post_fb,
        rainfall_mm=200.0,
        duration_hours=6.0,
        antecedent_rain_7d_mm=60.0,
        scenario_name="habagat_heavy",
    )
    assert hyd.mannings_n_post < hyd.mannings_n_pre
    assert hyd.mannings_n_reduction_pct > 50.0
    assert hyd.velocity_post_ms > hyd.velocity_pre_ms
    assert hyd.time_of_concentration_post_min < hyd.time_of_concentration_pre_min
    assert hyd.curve_number_post > hyd.curve_number_pre
    assert hyd.flood_volume_delta_m3 > 0.0
    assert hyd.peak_discharge_delta_m3s > 0.0


def test_scs_cn_amc_and_huang_slope_adjustments() -> None:
    cn_base = 75.0
    cn_dry, label_dry = amc_adjusted_curve_number(cn_base, 10.0)
    cn_norm, label_norm = amc_adjusted_curve_number(cn_base, 55.0)
    cn_wet, label_wet = amc_adjusted_curve_number(cn_base, 140.0)
    _, label_none = amc_adjusted_curve_number(cn_base, None)

    assert label_dry == "dry_amc1"
    assert label_norm == "normal_amc2"
    assert label_wet == "wet_amc3"
    assert label_none == "normal_amc2"
    assert cn_dry < cn_norm < cn_wet

    import math

    cn_gentle = huang_slope_adjusted_cn(75.0, math.tan(math.radians(5.0)))
    cn_steep = huang_slope_adjusted_cn(75.0, math.tan(math.radians(38.0)))
    assert cn_steep > cn_gentle
    assert 35.0 <= cn_gentle <= 98.0
    assert 35.0 <= cn_steep <= 98.0


def test_flood_volume_peak_monotonicity_and_15_point_hydrograph() -> None:
    preset_order = ("moderate_monsoon", "habagat_heavy", "extreme_typhoon")
    results = []
    for key in preset_order:
        cfg = MONSOON_PRESETS[key]
        results.append(
            compute_runoff_hydraulics(
                hectares_affected=6.0,
                slope_deg=26.0,
                slope_estimated=False,
                ndvi_pre=0.78,
                ndvi_post=0.25,
                rainfall_mm=float(cfg["rainfall_mm"]),
                duration_hours=float(cfg["duration_hours"]),
                antecedent_rain_7d_mm=90.0,
                scenario_name=key,
            )
        )

    assert results[0].flood_volume_delta_m3 < results[1].flood_volume_delta_m3 < results[2].flood_volume_delta_m3
    assert results[0].peak_discharge_delta_m3s < results[1].peak_discharge_delta_m3s < results[2].peak_discharge_delta_m3s

    # Larger clearing and steeper slope both increase peak discharge delta
    small_gentle = compute_runoff_hydraulics(
        hectares_affected=1.5,
        slope_deg=8.0,
        slope_estimated=False,
        ndvi_pre=0.78,
        ndvi_post=0.45,
        rainfall_mm=200.0,
        duration_hours=6.0,
    )
    large_steep = compute_runoff_hydraulics(
        hectares_affected=12.0,
        slope_deg=34.0,
        slope_estimated=False,
        ndvi_pre=0.78,
        ndvi_post=0.20,
        rainfall_mm=200.0,
        duration_hours=6.0,
    )
    assert large_steep.flood_volume_delta_m3 > small_gentle.flood_volume_delta_m3
    assert large_steep.peak_discharge_delta_m3s > small_gentle.peak_discharge_delta_m3s

    assert classify_runoff_risk_tier(
        flood_volume_delta_m3=5200.0,
        runoff_volume_pre_m3=10000.0,
        peak_discharge_pre_m3s=1.0,
        peak_discharge_delta_m3s=0.4,
        slope_deg=15.0,
    ) == RunoffRiskTier.CRITICAL
    assert classify_runoff_risk_tier(
        flood_volume_delta_m3=1800.0,
        runoff_volume_pre_m3=10000.0,
        peak_discharge_pre_m3s=1.0,
        peak_discharge_delta_m3s=0.2,
        slope_deg=15.0,
    ) == RunoffRiskTier.HIGH
    assert classify_runoff_risk_tier(
        flood_volume_delta_m3=400.0,
        runoff_volume_pre_m3=5000.0,
        peak_discharge_pre_m3s=1.0,
        peak_discharge_delta_m3s=0.1,
        slope_deg=10.0,
    ) == RunoffRiskTier.MODERATE
    assert classify_runoff_risk_tier(
        flood_volume_delta_m3=50.0,
        runoff_volume_pre_m3=5000.0,
        peak_discharge_pre_m3s=1.0,
        peak_discharge_delta_m3s=0.05,
        slope_deg=10.0,
    ) == RunoffRiskTier.LOW

    habagat = results[1]
    hydrograph = build_triangular_hydrograph(
        time_to_peak_pre_hr=habagat.time_to_peak_pre_hr,
        time_to_peak_post_hr=habagat.time_to_peak_post_hr,
        peak_discharge_pre_m3s=habagat.peak_discharge_pre_m3s,
        peak_discharge_post_m3s=habagat.peak_discharge_post_m3s,
    )
    assert len(hydrograph) == 15
    assert hydrograph[0].time_hr == 0.0
    assert hydrograph[0].discharge_pre_m3s == 0.0
    assert hydrograph[0].discharge_post_m3s == 0.0
    assert hydrograph[-1].discharge_pre_m3s == pytest.approx(0.0, abs=1e-4)
    assert max(p.discharge_post_m3s for p in hydrograph) > max(p.discharge_pre_m3s for p in hydrograph)


def test_postgis_sql_builder_and_dual_dialect_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    for sql in (POSTGIS_DOWNSTREAM_ROUTING_SQL, POSTGIS_DOWNSTREAM_ROUTING_WKT_SQL):
        for token in (
            "ST_Centroid",
            "ST_Distance",
            "::geography",
            "ST_MakeLine",
            "ST_AsGeoJSON",
            "ST_Intersects",
            "ST_Area",
            "ST_Intersection",
        ):
            assert token in sql

    db = SessionLocal()
    try:
        poly = box(121.055, 14.920, 121.060, 14.925)
        sqlite_route = resolve_downstream_routing(
            db,
            geom_shapely=poly,
            event_id=None,
            municipality_override=None,
        )
        assert sqlite_route.downstream_dam in {"Angat Dam", "Ipo Dam", "Bustos Dam"}
        assert sqlite_route.distance_to_dam_km > 0.0
        assert sqlite_route.flow_path_geojson["type"] == "LineString"
        assert len(sqlite_route.flow_path_geojson["coordinates"]) == 2
        assert isinstance(sqlite_route.downstream_barangays, list)
        assert len(sqlite_route.downstream_barangays) >= 1

        # Verify PostGIS execution branch via mocked is_postgis + db.execute
        executed_sqls: list[str] = []

        class _FakeResult:
            def mappings(self) -> "_FakeResult":
                return self

            def first(self) -> dict[str, Any]:
                return {
                    "centroid_lat": 14.9225,
                    "centroid_lon": 121.0575,
                    "downstream_dam": "Angat Dam",
                    "distance_to_dam_km": 10.812,
                    "flow_path_geojson": '{"type":"LineString","coordinates":[[121.0575,14.9225],[121.158,14.918]]}',
                    "resolved_municipality": "norzagaray",
                }

        class _FakePostgisDb:
            def execute(self, stmt: Any, params: dict[str, Any]) -> _FakeResult:
                executed_sqls.append(str(stmt))
                assert params["event_id"] == 42
                return _FakeResult()

            def query(self, *args: Any, **kwargs: Any) -> Any:
                return db.query(*args, **kwargs)

        monkeypatch.setattr(hydrology_service, "is_postgis", lambda _db: True)
        pg_route = resolve_downstream_routing(
            _FakePostgisDb(),  # type: ignore[arg-type]
            geom_shapely=poly,
            event_id=42,
            municipality_override=None,
        )
        assert len(executed_sqls) == 1
        assert "ST_Centroid" in executed_sqls[0]
        assert pg_route.downstream_dam == "Angat Dam"
        assert pg_route.distance_to_dam_km == pytest.approx(10.812)
        assert pg_route.flow_path_geojson["type"] == "LineString"
        assert pg_route.municipality == Municipality.NORZAGARAY
    finally:
        db.close()


def test_trigger_rf_runoff_simulation_idempotency_and_ml_persistence_hook() -> None:
    db = SessionLocal()
    try:
        # Rule-based event must be skipped by RF trigger
        _, rb_event = _create_scene_and_event(
            db,
            detector_layer=DetectorLayer.RULE_BASED,
            slope_deg=None,
        )
        assert trigger_rf_runoff_simulation(db, rb_event, Municipality.NORZAGARAY) is None

        # RF event with missing slope falls back to Angat topographic prior (slope_estimated=True)
        _, rf_event = _create_scene_and_event(
            db,
            municipality=Municipality.DRT,
            detector_layer=DetectorLayer.RANDOM_FOREST,
            hectares_lost=6.5,
            ndvi_delta=-0.52,
            slope_deg=None,
            rainfall_7d_mm=115.0,
        )
        sim1 = trigger_rf_runoff_simulation(db, rf_event, Municipality.DRT)
        assert sim1 is not None
        assert sim1.slope_estimated is True
        assert sim1.scenario_name == "habagat_heavy"
        assert sim1.triggered_by == "rf_auto"
        assert sim1.flood_volume_delta_m3 > 0.0

        # Idempotent re-run on (event_id, scenario_name)
        sim2 = trigger_rf_runoff_simulation(db, rf_event, Municipality.DRT)
        assert sim2 is not None
        assert sim2.id == sim1.id
        count_for_event = (
            db.query(RunoffSimulation)
            .filter(
                RunoffSimulation.event_id == rf_event.id,
                RunoffSimulation.scenario_name == "habagat_heavy",
            )
            .count()
        )
        assert count_for_event == 1

        # End-to-end ml_persistence.persist_scene_result hook triggers RF runoff automatically
        cand_wkt = box(121.095, 14.940, 121.100, 14.945).wkt
        scene = ml_persistence.persist_scene_result(
            db,
            capture_date=datetime(2026, 5, 18, 9, 0, 0),
            source="sentinel-2",
            cloud_cover_pct=2.0,
            raster_ref="mock://stage5-hydro-hook.tif",
            scene_geometry_wkt=box(121.09, 14.93, 121.11, 14.95).wkt,
            candidates=[
                {
                    "hectares_estimate": 5.2,
                    "delta_ndvi_mean": -0.49,
                    "confidence_score": 0.94,
                    "detector_layer": "both",
                    "slope_deg": 27.5,
                    "rainfall_7d_mm": 110.0,
                    "feature_snapshot": {"pre_ndvi": 0.79, "ndvi": 0.30},
                }
            ],
            candidate_geometries_wkt=[cand_wkt],
            correlate_alerts=True,
        )
        persisted_events = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == scene.id)
            .all()
        )
        assert len(persisted_events) == 1
        auto_sim = (
            db.query(RunoffSimulation)
            .filter(RunoffSimulation.event_id == persisted_events[0].id)
            .first()
        )
        assert auto_sim is not None
        assert auto_sim.slope_estimated is False
        assert auto_sim.triggered_by == "rf_auto"
        assert auto_sim.scenario_name == "habagat_heavy"
    finally:
        db.close()


def test_hydrology_endpoints_geojson_and_rbac() -> None:
    db = SessionLocal()
    try:
        # Ensure at least one viewer user exists in DB for RBAC tests
        viewer_norz = User(
            name="Norzagaray Viewer",
            office=Office.DRRMO,
            municipality=Municipality.NORZAGARAY,
            email="viewer.norzagaray@tanaw.gov.ph",
            role="viewer",
            hashed_password=hash_password(DEFAULT_PASSWORD),
        )
        db.add(viewer_norz)
        db.commit()

        _, norz_event = _create_scene_and_event(
            db,
            municipality=Municipality.NORZAGARAY,
            detector_layer=DetectorLayer.BOTH,
            hectares_lost=5.5,
            ndvi_delta=-0.48,
            slope_deg=26.0,
            rainfall_7d_mm=105.0,
        )
        _, drt_event = _create_scene_and_event(
            db,
            municipality=Municipality.DRT,
            detector_layer=DetectorLayer.RANDOM_FOREST,
            hectares_lost=7.2,
            ndvi_delta=-0.55,
            slope_deg=31.0,
            rainfall_7d_mm=120.0,
        )
        _, rb_event = _create_scene_and_event(
            db,
            municipality=Municipality.NORZAGARAY,
            detector_layer=DetectorLayer.RULE_BASED,
            hectares_lost=2.1,
            ndvi_delta=-0.25,
            slope_deg=14.0,
        )

        trigger_rf_runoff_simulation(db, norz_event, Municipality.NORZAGARAY)
        trigger_rf_runoff_simulation(db, drt_event, Municipality.DRT)
        norz_event_id = norz_event.id
        drt_event_id = drt_event.id
        rb_event_id = rb_event.id
    finally:
        db.close()

    with TestClient(app) as client:
        pdrrmo_headers = _login_headers(client, "pdrrmo@tanaw.gov.ph")
        norz_admin_headers = _login_headers(client, "drrmo.norzagaray@tanaw.gov.ph")
        viewer_headers = _login_headers(client, "viewer.norzagaray@tanaw.gov.ph")

        # 1. GET /hydrology/simulations (GeoJSON FeatureCollection + filters + municipal lock)
        res_all = client.get("/hydrology/simulations", headers=pdrrmo_headers)
        assert res_all.status_code == 200, res_all.text
        fc = res_all.json()
        assert fc["type"] == "FeatureCollection"
        assert fc["metadata"]["total_simulations"] >= 2
        assert len(fc["features"]) >= 2
        feat = fc["features"][0]
        assert feat["type"] == "Feature"
        assert feat["geometry"]["type"] == "Polygon"
        assert feat["properties"]["downstream_flow_line"]["type"] == "LineString"
        assert "lat" in feat["properties"]["centroid"]
        assert "lng" in feat["properties"]["centroid"]

        # Municipal DRRMO lock ignores ?municipality=drt
        res_locked = client.get("/hydrology/simulations?municipality=drt", headers=norz_admin_headers)
        assert res_locked.status_code == 200
        for item in res_locked.json()["features"]:
            assert item["properties"]["municipality"] == "norzagaray"

        # Invalid filter validation
        assert client.get("/hydrology/simulations?risk_tier=bogus", headers=pdrrmo_headers).status_code == 422
        assert client.get("/hydrology/simulations?municipality=bogus", headers=pdrrmo_headers).status_code == 422

        # 2. GET /hydrology/simulations/{event_id} (persisted + on-demand + RBAC)
        dossier_res = client.get(f"/hydrology/simulations/{norz_event_id}", headers=norz_admin_headers)
        assert dossier_res.status_code == 200, dossier_res.text
        dossier = dossier_res.json()
        assert dossier["persisted"] is True
        assert set(dossier["presets"].keys()) == {
            "moderate_monsoon",
            "habagat_heavy",
            "extreme_typhoon",
        }
        assert len(dossier["hydrograph"]) == 15

        # On-demand simulation for RULE_BASED event (no DB row persisted)
        rb_dossier = client.get(f"/hydrology/simulations/{rb_event_id}", headers=norz_admin_headers)
        assert rb_dossier.status_code == 200
        assert rb_dossier.json()["persisted"] is False
        assert len(rb_dossier.json()["hydrograph"]) == 15

        # Municipal user blocked from DRT event
        assert client.get(f"/hydrology/simulations/{drt_event_id}", headers=norz_admin_headers).status_code == 404

        # 3. POST /hydrology/simulate (viewer allowed persist=False, 403 on persist=True)
        adhoc_payload = {
            "hectares_lost": 8.0,
            "slope_deg": 28.0,
            "ndvi_delta": -0.50,
            "rainfall_mm": 220.0,
            "duration_hours": 6.0,
            "antecedent_rain_7d_mm": 120.0,
            "persist": False,
        }
        viewer_sim = client.post("/hydrology/simulate", json=adhoc_payload, headers=viewer_headers)
        assert viewer_sim.status_code == 200, viewer_sim.text
        v_body = viewer_sim.json()
        assert v_body["persisted"] is False
        assert v_body["simulation_id"] is None
        assert len(v_body["hydrograph"]) == 15
        assert v_body["feature"]["geometry"]["type"] == "Polygon"

        # Viewer forbidden from persisting
        viewer_persist = client.post(
            "/hydrology/simulate",
            json={
                "event_id": norz_event_id,
                "scenario_name": "extreme_typhoon",
                "persist": True,
            },
            headers=viewer_headers,
        )
        assert viewer_persist.status_code == 403

        # Reviewer/Admin allowed to persist custom/preset simulation on accessible event
        admin_persist = client.post(
            "/hydrology/simulate",
            json={
                "event_id": norz_event_id,
                "scenario_name": "extreme_typhoon",
                "persist": True,
            },
            headers=norz_admin_headers,
        )
        assert admin_persist.status_code == 200, admin_persist.text
        p_body = admin_persist.json()
        assert p_body["persisted"] is True
        assert p_body["simulation_id"] is not None
        assert p_body["hydraulics"]["rainfall_mm"] == pytest.approx(350.0)

        # Municipal user cannot simulate DRT event
        assert (
            client.post(
                "/hydrology/simulate",
                json={"event_id": drt_event_id, "persist": False},
                headers=norz_admin_headers,
            ).status_code
            == 404
        )

        # persist=True without event_id returns 422
        assert (
            client.post(
                "/hydrology/simulate",
                json={"hectares_lost": 3.0, "persist": True},
                headers=pdrrmo_headers,
            ).status_code
            == 422
        )

        # 4. GET /hydrology/summary (province-wide vs municipal scoping)
        sum_all = client.get("/hydrology/summary", headers=pdrrmo_headers)
        assert sum_all.status_code == 200, sum_all.text
        s_all = sum_all.json()
        assert s_all["total_simulations"] >= 3
        assert s_all["total_events_simulated"] >= 2
        assert s_all["total_flood_volume_delta_m3"] > 0.0
        assert s_all["highest_risk_event"] is not None
        assert len(s_all["by_municipality"]) >= 2

        sum_norz = client.get("/hydrology/summary?municipality=drt", headers=norz_admin_headers)
        assert sum_norz.status_code == 200
        s_norz = sum_norz.json()
        assert [m["municipality"] for m in s_norz["by_municipality"]] == ["norzagaray"]
        assert s_norz["total_flood_volume_delta_m3"] < s_all["total_flood_volume_delta_m3"]

        # Verify alerts summary still works cleanly (no duplicate alert side effects)
        alerts_sum = client.get("/alerts/summary", headers=pdrrmo_headers)
        assert alerts_sum.status_code == 200
