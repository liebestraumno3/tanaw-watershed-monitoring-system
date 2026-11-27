"""Regression tests for hydrology physics, RUSLE calibration, correlation gating, event hydration, and demo seeding."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json

import pytest
from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
from shapely.geometry import box

from app.api.routers.events import _build_co_occurrence_rows, _parse_int_id_list
from app.core.enums import (
    AlertSeverity,
    AlertStatus,
    DetectorLayer,
    EnvironmentalAlertType,
    EventStatus,
    Municipality,
    RunoffRiskTier,
)
from app.db.session import SessionLocal
from app.main import app
from app.models.models import (
    Alert,
    DamLevel,
    DegradationEvent,
    EnvironmentalRiskAlert,
    FloodReport,
    NdviScene,
)
from app.services.correlation import correlate_event
from app.services.hydrology import (
    LIGHT_RAIN_24H_SCENARIO,
    MONSOON_PRESETS,
    build_triangular_hydrograph,
    compute_light_rain_reference,
    compute_runoff_hydraulics,
)
from app.services.microclimate import (
    compute_erosion_metrics,
    evaluate_erosion_landslide_risk,
)
from seed_demo_data import DEFAULT_PASSWORD


_TIER_ORDER = {
    RunoffRiskTier.LOW: 0,
    RunoffRiskTier.MODERATE: 1,
    RunoffRiskTier.HIGH: 2,
    RunoffRiskTier.CRITICAL: 3,
}


def _naive_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _login_headers(client: TestClient, email: str, password: str = DEFAULT_PASSWORD) -> dict[str, str]:
    res = client.post("/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_hydrology_peak_discharge_bounded_and_15_point_hydrograph() -> None:
    """Removing the 1h duration clamp bounds 6h peak discharge (~0.51 m3/s for 4.20 ha, 30.33 deg, 200 mm)."""
    comp = compute_runoff_hydraulics(
        hectares_affected=4.20,
        slope_deg=30.33,
        slope_estimated=True,
        ndvi_pre=0.78,
        ndvi_post=0.22,
        rainfall_mm=200.0,
        duration_hours=6.0,
        antecedent_rain_7d_mm=90.0,
        scenario_name="habagat_heavy",
    )
    assert comp.time_to_peak_post_hr > 3.0
    assert comp.peak_discharge_post_m3s == pytest.approx(0.51, abs=0.06)
    assert comp.peak_discharge_post_m3s < 0.70

    hydrograph = build_triangular_hydrograph(
        time_to_peak_pre_hr=comp.time_to_peak_pre_hr,
        time_to_peak_post_hr=comp.time_to_peak_post_hr,
        peak_discharge_pre_m3s=comp.peak_discharge_pre_m3s,
        peak_discharge_post_m3s=comp.peak_discharge_post_m3s,
    )
    assert len(hydrograph) == 15
    assert hydrograph[0].time_hr == 0.0
    assert hydrograph[0].discharge_post_m3s == 0.0
    assert hydrograph[-1].discharge_post_m3s == pytest.approx(0.0, abs=1e-4)


def test_hydrology_risk_tier_monotonic_across_monsoon_presets() -> None:
    """Risk tiers must escalate monotonically: moderate_monsoon <= habagat_heavy <= extreme_typhoon."""
    preset_keys = ("moderate_monsoon", "habagat_heavy", "extreme_typhoon")
    assert tuple(MONSOON_PRESETS.keys()) == preset_keys

    for ha in (1.1, 2.45, 4.20, 6.0, 12.0):
        for slope in (15.0, 26.0, 30.33, 38.0):
            comps = [
                compute_runoff_hydraulics(
                    hectares_affected=ha,
                    slope_deg=slope,
                    slope_estimated=False,
                    ndvi_pre=0.78,
                    ndvi_post=0.25,
                    rainfall_mm=float(MONSOON_PRESETS[k]["rainfall_mm"]),
                    duration_hours=float(MONSOON_PRESETS[k]["duration_hours"]),
                    antecedent_rain_7d_mm=90.0,
                    scenario_name=k,
                )
                for k in preset_keys
            ]
            tiers = [_TIER_ORDER[c.risk_tier] for c in comps]
            assert tiers[0] <= tiers[1] <= tiers[2], f"Inversion for ha={ha}, slope={slope}: {comps}"


def test_light_rain_24h_reference_helper_preserves_monsoon_presets() -> None:
    """Optional 10 mm / 24h reference helper works without altering MONSOON_PRESETS keys."""
    assert set(MONSOON_PRESETS.keys()) == {
        "moderate_monsoon",
        "habagat_heavy",
        "extreme_typhoon",
    }
    assert LIGHT_RAIN_24H_SCENARIO["rainfall_mm"] == 10.0
    assert LIGHT_RAIN_24H_SCENARIO["duration_hours"] == 24.0

    ref = compute_light_rain_reference(
        hectares_affected=4.20,
        slope_deg=30.33,
        ndvi_pre=0.78,
        ndvi_post=0.25,
        antecedent_rain_7d_mm=60.0,
    )
    assert ref.scenario_name == "light_rain_24h"
    assert ref.rainfall_mm == pytest.approx(10.0)
    assert ref.duration_hours == pytest.approx(24.0)
    assert ref.risk_tier == RunoffRiskTier.LOW

    with TestClient(app) as client:
        headers = _login_headers(client, "pdrrmo@tanaw.gov.ph")
        res = client.post(
            "/hydrology/simulate",
            json={
                "hectares_lost": 4.20,
                "slope_deg": 30.33,
                "ndvi_delta": -0.50,
                "scenario_name": "light_rain_24h",
                "persist": False,
            },
            headers=headers,
        )
        assert res.status_code == 200, res.text
        hyd = res.json()["hydraulics"]
        assert hyd["scenario_name"] == "light_rain_24h"
        assert hyd["rainfall_mm"] == pytest.approx(10.0)
        assert hyd["duration_hours"] == pytest.approx(24.0)
        assert hyd["risk_tier"] == "low"


def test_rusle_calibration_and_missing_slope_topographic_fallback() -> None:
    """RUSLE lands within Luzon upland benchmarks and missing-slope DRT events trigger erosion alerts."""
    # RUSLE slope length capped at 45 m (4.2 ha vs 25 ha have identical LS factor) and SDR=0.55
    m_4ha = compute_erosion_metrics(
        slope_deg=30.33,
        ndvi_delta=-0.56,
        hectares_lost=4.20,
        ndvi_post=0.22,
        rainfall_7d_mm=80.0,
        rainfall_30d_mm=250.0,
    )
    m_25ha = compute_erosion_metrics(
        slope_deg=30.33,
        ndvi_delta=-0.56,
        hectares_lost=25.0,
        ndvi_post=0.22,
        rainfall_7d_mm=80.0,
        rainfall_30d_mm=250.0,
    )
    assert m_4ha["soil_loss_t_ha_yr"] == pytest.approx(m_25ha["soil_loss_t_ha_yr"], rel=1e-6)
    assert 170.0 <= m_4ha["soil_loss_t_ha_yr"] <= 500.0

    m_38deg = compute_erosion_metrics(
        slope_deg=38.5,
        ndvi_delta=-0.45,
        hectares_lost=4.20,
        ndvi_post=0.30,
        rainfall_7d_mm=80.0,
        rainfall_30d_mm=250.0,
    )
    assert 170.0 <= m_38deg["soil_loss_t_ha_yr"] <= 500.0

    db = SessionLocal()
    try:
        scene = NdviScene(
            capture_date=_naive_now() - timedelta(days=1),
            source="sentinel-2",
            cloud_cover_pct=2.0,
            geometry=from_shape(box(121.02, 14.88, 121.22, 15.08), srid=4326),
            raster_ref="mock://slope-fallback-test.tif",
        )
        db.add(scene)
        db.flush()

        # Norzagaray foothill coords (~13.1 deg <= 30 deg): stays None
        ev_norz = DegradationEvent(
            scene_id=scene.id,
            geometry=from_shape(box(121.050, 14.920, 121.053, 14.923), srid=4326),
            hectares_lost=3.0,
            ndvi_delta=-0.40,
            detector_layer=DetectorLayer.BOTH,
            confidence_score=0.92,
            status=EventStatus.NEW,
            reviewed=False,
            slope_deg=None,
        )
        # Steep DRT coords (centroid 121.1825, 15.042 -> ~30.33 deg > 30 deg): triggers alert
        ev_drt = DegradationEvent(
            scene_id=scene.id,
            geometry=from_shape(box(121.180, 15.040, 121.185, 15.044), srid=4326),
            hectares_lost=4.20,
            ndvi_delta=-0.52,
            detector_layer=DetectorLayer.BOTH,
            confidence_score=0.95,
            status=EventStatus.NEW,
            reviewed=False,
            slope_deg=None,
            rainfall_7d_mm=95.0,
        )
        db.add_all([ev_norz, ev_drt])
        db.flush()

        # Correlation delegates >30 deg gating directly to evaluate_erosion_landslide_risk
        norz_alert = correlate_event(db, ev_norz, Municipality.NORZAGARAY)
        drt_alert = correlate_event(db, ev_drt, Municipality.DRT)

        assert (
            db.query(EnvironmentalRiskAlert)
            .filter(EnvironmentalRiskAlert.event_id == ev_norz.id)
            .first()
            is None
        )
        drt_erosion = (
            db.query(EnvironmentalRiskAlert)
            .filter(EnvironmentalRiskAlert.event_id == ev_drt.id)
            .first()
        )
        assert drt_erosion is not None
        assert drt_erosion.alert_id == drt_alert.id
        assert drt_erosion.slope_deg == pytest.approx(30.33, abs=0.05)
        assert "(estimated from Angat topographic prior)" in drt_erosion.summary
        assert drt_alert.severity in {AlertSeverity.WATCH, AlertSeverity.ELEVATED}
        assert evaluate_erosion_landslide_risk(db, ev_norz, Municipality.NORZAGARAY) is None
        assert norz_alert.severity in {AlertSeverity.NORMAL, AlertSeverity.WATCH, AlertSeverity.ELEVATED}
    finally:
        db.close()


def test_event_co_occurrence_hydration_from_json_strings_and_api() -> None:
    """_parse_int_id_list and GET/PATCH /events/{id} hydrate JSON-encoded SQLite ID arrays."""
    assert _parse_int_id_list("[43, 47]") == [43, 47]
    assert _parse_int_id_list((12, 15, True, "bad")) == [12, 15]
    assert _parse_int_id_list("not-json") == []
    assert _parse_int_id_list('{"a": 1}') == []
    assert _parse_int_id_list(None) == []

    db = SessionLocal()
    try:
        now = _naive_now()
        scene = NdviScene(
            capture_date=now,
            source="sentinel-2",
            cloud_cover_pct=1.0,
            geometry=from_shape(box(121.02, 14.88, 121.22, 15.08), srid=4326),
            raster_ref="mock://hydration-test.tif",
        )
        db.add(scene)
        db.flush()

        dam = DamLevel(
            dam_name="Angat",
            reading_date=now - timedelta(days=1),
            level_m=205.5,
            source_url="https://pagasa.dost.gov.ph/flood#dam-information",
        )
        flood = FloodReport(
            barangay="Bigte",
            municipality=Municipality.NORZAGARAY,
            report_date=now - timedelta(days=1),
            flood_depth_ft=2.4,
            source_url="https://ndrrmc.gov.ph/test",
        )
        event = DegradationEvent(
            scene_id=scene.id,
            geometry=from_shape(box(121.050, 14.920, 121.055, 14.924), srid=4326),
            hectares_lost=2.5,
            ndvi_delta=-0.40,
            detector_layer=DetectorLayer.BOTH,
            confidence_score=0.92,
            status=EventStatus.NEW,
            reviewed=False,
        )
        db.add_all([dam, flood, event])
        db.flush()

        # Store JSON-encoded strings explicitly as SQLite ARRAY emulation does
        alert = Alert(
            event_id=event.id,
            municipality=Municipality.NORZAGARAY,
            severity=AlertSeverity.ELEVATED,
            generated_at=now,
            correlated_dam_ids=json.dumps([dam.id]),  # type: ignore[arg-type]
            correlated_flood_ids=json.dumps([flood.id]),  # type: ignore[arg-type]
            status=AlertStatus.PENDING,
        )
        db.add(alert)
        db.commit()
        db.refresh(event)

        dam_rows, flood_rows = _build_co_occurrence_rows(db, event)
        assert [d.dam_reading_id for d in dam_rows] == [dam.id]
        assert [f.flood_report_id for f in flood_rows] == [flood.id]

        event_id = event.id
        dam_id = dam.id
        flood_id = flood.id
    finally:
        db.close()

    with TestClient(app) as client:
        headers = _login_headers(client, "pdrrmo@tanaw.gov.ph")
        get_res = client.get(f"/events/{event_id}", headers=headers)
        assert get_res.status_code == 200, get_res.text
        get_body = get_res.json()
        assert [d["dam_reading_id"] for d in get_body["dam_correlations"]] == [dam_id]
        assert [f["flood_report_id"] for f in get_body["flood_correlations"]] == [flood_id]

        patch_res = client.patch(
            f"/events/{event_id}",
            json={"status": "under_review", "reviewed": True},
            headers=headers,
        )
        assert patch_res.status_code == 200, patch_res.text
        patch_body = patch_res.json()
        assert [d["dam_reading_id"] for d in patch_body["dam_correlations"]] == [dam_id]
        assert [f["flood_report_id"] for f in patch_body["flood_correlations"]] == [flood_id]


def test_seeded_demo_events_populate_terrain_rainfall_and_drt_erosion_alerts() -> None:
    """Seeded demo events carry terrain/rainfall fields and steep DRT events trigger erosion alerts."""
    db = SessionLocal()
    try:
        events = db.query(DegradationEvent).all()
        assert len(events) >= 5
        for ev in events:
            assert ev.slope_deg is not None
            assert ev.elevation_m is not None
            assert ev.rainfall_7d_mm is not None and ev.rainfall_7d_mm > 0.0
            assert ev.rainfall_30d_mm is not None and ev.rainfall_30d_mm > 0.0
            assert ev.compound_hazard_score is not None and 0.0 < ev.compound_hazard_score <= 1.0

        drt_erosion_alerts = (
            db.query(EnvironmentalRiskAlert)
            .filter(
                EnvironmentalRiskAlert.municipality == Municipality.DRT,
                EnvironmentalRiskAlert.alert_type == EnvironmentalAlertType.EROSION_LANDSLIDE,
            )
            .all()
        )
        assert len(drt_erosion_alerts) >= 1
    finally:
        db.close()
