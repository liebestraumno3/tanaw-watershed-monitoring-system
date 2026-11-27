"""Tests for PAGASA dam telemetry, telemetry write APIs, worker sync, and webhook retries/logging."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
from shapely.geometry import box
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app import worker as worker_module
from app.core.enums import DetectorLayer, EventStatus, Municipality, Office, ProcessingStatus
from app.core.security import create_access_token, hash_password
from app.db.base import Base
from app.db.session import get_db, setup_sqlite_spatial
from app.main import app
from app.models.models import (
    Alert,
    DamLevel,
    DegradationEvent,
    FloodReport,
    NdviScene,
    NotificationLog,
    User,
)
from app.services import notification_dispatcher, pagasa_telemetry, scene_jobs
from app.services.notification_dispatcher import (
    build_webhook_payload,
    dispatch_scheduled_degradation_alerts,
)
from app.services.pagasa_telemetry import (
    PAGASA_DAM_URL,
    fetch_pagasa_dam_readings,
    parse_pagasa_dam_html,
    reset_pagasa_poller_state,
    sync_pagasa_dam_levels,
    sync_pagasa_dam_levels_if_due,
)


def _create_isolated_session_factory(db_path: Path) -> tuple[Any, sessionmaker]:
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    event.listen(engine, "connect", setup_sqlite_spatial)
    Base.metadata.create_all(bind=engine)
    return engine, sessionmaker(autocommit=False, autoflush=False, bind=engine)


# ---------------------------------------------------------------------------
# 1. PAGASA HTML Parser & Plausibility Bounds
# ---------------------------------------------------------------------------


def test_parse_pagasa_dam_html_extracts_valid_dams_and_rejects_implausible() -> None:
    html = """
    <html>
      <body>
        <h2>Rainfall Advisory</h2>
        <table>
          <tr><th>Station</th><th>Rainfall (mm)</th></tr>
          <tr><td>Norzagaray</td><td>12.5</td></tr>
        </table>
        <div id="dam-information">
          <p>As of 08:00 AM Nov 26, 2026</p>
          <table>
            <thead>
              <tr>
                <th>Dam</th>
                <th>Observation Time</th>
                <th>RWL (m)</th>
                <th>NHWL (m)</th>
                <th>Deviation</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Angat Dam</td>
                <td>2026-11-26 08:00</td>
                <td>210.23 m</td>
                <td>212.00</td>
                <td>-1.77</td>
              </tr>
              <tr>
                <td>Ipo</td>
                <td>08:00 AM</td>
                <td>99.80</td>
                <td>101.00</td>
                <td>-1.20</td>
              </tr>
              <tr>
                <td>Bustos</td>
                <td>Nov 26, 2026 8:00 AM</td>
                <td>17.30</td>
                <td>17.50</td>
                <td>-0.20</td>
              </tr>
              <tr>
                <td>La Mesa</td>
                <td>2026-11-26 08:00</td>
                <td>79.10</td>
                <td>80.15</td>
                <td>-1.05</td>
              </tr>
            </tbody>
          </table>
        </div>
      </body>
    </html>
    """
    readings = parse_pagasa_dam_html(html, reference_time=datetime(2026, 11, 26, 0, 0))
    by_dam = {r["dam_name"]: r for r in readings}
    assert set(by_dam.keys()) == {"Angat", "Ipo", "Bustos"}
    assert by_dam["Angat"]["level_m"] == pytest.approx(210.23)
    assert by_dam["Angat"]["reading_date"] == datetime(2026, 11, 26, 8, 0)
    assert by_dam["Angat"]["source_url"] == PAGASA_DAM_URL
    assert by_dam["Ipo"]["level_m"] == pytest.approx(99.80)
    assert by_dam["Ipo"]["reading_date"] == datetime(2026, 11, 26, 8, 0)
    assert by_dam["Bustos"]["level_m"] == pytest.approx(17.30)
    assert by_dam["Bustos"]["reading_date"] == datetime(2026, 11, 26, 8, 0)

    malformed_html = """
    <table>
      <tr><th>Dam</th><th>Obs Time</th><th>RWL</th><th>NHWL</th></tr>
      <tr><td>Angat</td><td>2026-11-26 08:00</td><td>999.5</td><td>212.0</td></tr>
      <tr><td>Ipo</td><td>2026-11-26 08:00</td><td>12.0</td><td>101.0</td></tr>
      <tr><td>Bustos</td><td>2026-11-26 08:00</td><td>N/A</td><td>17.5</td></tr>
    </table>
    <table>
      <tr><td>Angat</td><td>2026-11-26 09:00</td><td>185.50</td></tr>
      <tr><td>Bustos</td><td>2026-11-26 09:00</td><td>35.00</td></tr>
    </table>
    """
    filtered = parse_pagasa_dam_html(malformed_html)
    assert len(filtered) == 1
    assert filtered[0]["dam_name"] == "Angat"
    assert filtered[0]["level_m"] == pytest.approx(185.5)


# ---------------------------------------------------------------------------
# 2. Fetch, Sync Deduplication, Poller Gating, Circuit-Breaker & Worker Cycle
# ---------------------------------------------------------------------------


def test_fetch_sync_dedup_and_poller_circuit_breaker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_pagasa_poller_state()
    sample_html = """
    <table>
      <tr><th>Dam</th><th>Observation Time</th><th>Water Level (m)</th></tr>
      <tr><td>Angat</td><td>2026-11-26 08:00</td><td>210.23</td></tr>
      <tr><td>Ipo</td><td>2026-11-26 08:00</td><td>99.80</td></tr>
      <tr><td>Bustos</td><td>2026-11-26 08:00</td><td>17.30</td></tr>
    </table>
    """
    calls: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, text: str, status_code: int = 200) -> None:
            self.text = text
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                req = httpx.Request("GET", PAGASA_DAM_URL)
                raise httpx.HTTPStatusError("error", request=req, response=httpx.Response(self.status_code, request=req))

    def fake_http_get(url: str, *, timeout: float):
        calls.append({"url": url, "timeout": timeout})
        return _FakeResp(sample_html)

    fetched = fetch_pagasa_dam_readings(http_get=fake_http_get, timeout_seconds=12.0)
    assert len(fetched) == 3
    assert calls == [{"url": PAGASA_DAM_URL, "timeout": 12.0}]

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "pagasa_sync.db")
    try:
        with SessionFactory() as db:
            # First sync inserts 3 rows
            res1 = sync_pagasa_dam_levels(db, http_get=fake_http_get)
            assert res1 == {
                "status": "ok",
                "inserted": 3,
                "skipped": 0,
                "dams": ["Angat", "Ipo", "Bustos"],
                "error": None,
            }
            assert db.query(DamLevel).count() == 3

            # Repeat sync deduplicates all 3 rows
            res2 = sync_pagasa_dam_levels(db, http_get=fake_http_get)
            assert res2 == {
                "status": "ok",
                "inserted": 0,
                "skipped": 3,
                "dams": ["Angat", "Ipo", "Bustos"],
                "error": None,
            }
            assert db.query(DamLevel).count() == 3

            # Poller disabled by default in non-production
            monkeypatch.delenv("ENABLE_PAGASA_POLLER", raising=False)
            monkeypatch.setenv("ENVIRONMENT", "development")
            disabled = sync_pagasa_dam_levels_if_due(db, now=datetime(2026, 11, 26, 10, 0))
            assert disabled["status"] == "disabled"

            # Poller defaults to enabled when ENVIRONMENT=production
            monkeypatch.setenv("ENVIRONMENT", "production")
            monkeypatch.setenv("PAGASA_POLL_INTERVAL_MINUTES", "360")
            reset_pagasa_poller_state()

            # Network failure triggers circuit-breaker: records attempt timestamp, never raises
            fail_calls = 0

            def failing_get(url: str, *, timeout: float):
                nonlocal fail_calls
                fail_calls += 1
                raise httpx.ConnectError("PAGASA unreachable", request=httpx.Request("GET", url))

            t0 = datetime(2026, 11, 26, 12, 0)
            err_res = sync_pagasa_dam_levels_if_due(db, now=t0, http_get=failing_get)
            assert err_res["status"] == "error"
            assert "PAGASA unreachable" in (err_res["error"] or "")
            assert fail_calls == 1

            # Subsequent call within 360 min is skipped by circuit-breaker (no network call)
            skip_res = sync_pagasa_dam_levels_if_due(
                db,
                now=t0 + timedelta(minutes=60),
                http_get=failing_get,
            )
            assert skip_res["status"] == "skipped_interval"
            assert fail_calls == 1

            # After interval elapses, poller attempts again and succeeds
            monkeypatch.setenv("ENABLE_PAGASA_POLLER", "true")
            after_res = sync_pagasa_dam_levels_if_due(
                db,
                now=t0 + timedelta(minutes=361),
                http_get=lambda u, *, timeout: _FakeResp(
                    sample_html.replace("2026-11-26 08:00", "2026-11-26 18:00").replace(
                        "210.23", "210.45"
                    )
                ),
            )
            assert after_res["status"] == "ok"
            assert after_res["inserted"] >= 1
    finally:
        reset_pagasa_poller_state()
        engine.dispose()


def test_worker_cycle_includes_pagasa_sync_and_survives_poller_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "worker_pagasa.db")
    monkeypatch.setattr(worker_module, "SessionLocal", SessionFactory)
    monkeypatch.setattr(scene_jobs, "SessionLocal", SessionFactory)
    monkeypatch.setattr(worker_module, "recover_stale_jobs", lambda db: {"stale_found": 0, "retried": 0, "failed": 0})
    monkeypatch.setattr(worker_module, "ensure_cold_start_backfill", lambda db, today=None: None)
    monkeypatch.setattr(worker_module, "enqueue_scheduled_yoy_scan", lambda db, today=None: None)
    monkeypatch.setattr(worker_module, "claim_next_pending_job", lambda db: None)
    monkeypatch.setattr(worker_module, "cleanup_old_rasters", lambda db: {"deleted": 0})
    monkeypatch.setattr(
        worker_module,
        "sync_pagasa_dam_levels_if_due",
        lambda db: (_ for _ in ()).throw(RuntimeError("unexpected poller crash")),
    )

    try:
        summary = worker_module.run_worker_cycle()
        assert set(summary.keys()) == {
            "watchdog",
            "backfill_job_id",
            "scheduled_job_id",
            "claimed_job_id",
            "executed_job_status",
            "cleanup",
            "pagasa_sync",
        }
        assert summary["pagasa_sync"]["status"] == "error"
        assert "unexpected poller crash" in (summary["pagasa_sync"]["error"] or "")
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 3. Dam Levels & Flood Reports Write APIs + RBAC + Validation
# ---------------------------------------------------------------------------


def _make_user(
    db,
    *,
    email: str,
    role: str,
    municipality: Municipality | None,
    office: Office = Office.DRRMO,
) -> tuple[User, dict[str, str]]:
    user = User(
        name=email.split("@")[0],
        office=office,
        municipality=municipality,
        email=email,
        phone="+63-918-000-0000",
        role=role,
        hashed_password=hash_password("Tanaw@2026!"),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    token = create_access_token(
        {
            "sub": str(user.id),
            "role": user.role,
            "municipality": user.municipality.value if user.municipality else None,
        }
    )
    return user, {"Authorization": f"Bearer {token}"}


def test_dam_levels_and_flood_reports_write_endpoints_rbac_and_dedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "api_writes.db")

    def override_get_db():
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with SessionFactory() as db:
            _, pdrrmo_admin_hdr = _make_user(
                db,
                email=f"pdrrmo.admin.{uuid4().hex[:6]}@tanaw.gov.ph",
                role="admin",
                municipality=None,
                office=Office.PDRRMO,
            )
            _, prov_reviewer_hdr = _make_user(
                db,
                email=f"denr.reviewer.{uuid4().hex[:6]}@tanaw.gov.ph",
                role="reviewer",
                municipality=None,
                office=Office.DENR,
            )
            _, muni_admin_hdr = _make_user(
                db,
                email=f"norz.admin.{uuid4().hex[:6]}@tanaw.gov.ph",
                role="admin",
                municipality=Municipality.NORZAGARAY,
                office=Office.DRRMO,
            )
            _, viewer_hdr = _make_user(
                db,
                email=f"norz.viewer.{uuid4().hex[:6]}@tanaw.gov.ph",
                role="viewer",
                municipality=Municipality.NORZAGARAY,
                office=Office.DRRMO,
            )

        client = TestClient(app)

        # Unauthenticated & viewer rejected on POST /dam-levels
        dam_payload = {
            "dam_name": "Angat",
            "reading_date": "2026-11-26T08:00:00Z",
            "level_m": 210.23,
            "source_url": PAGASA_DAM_URL,
        }
        assert client.post("/dam-levels", json=dam_payload).status_code == 401
        assert client.post("/dam-levels", json=dam_payload, headers=viewer_hdr).status_code == 403

        # Validation errors (<= 0 level, empty dam_name, empty source_url)
        assert (
            client.post(
                "/dam-levels",
                json={**dam_payload, "level_m": 0},
                headers=prov_reviewer_hdr,
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/dam-levels",
                json={**dam_payload, "dam_name": "   "},
                headers=prov_reviewer_hdr,
            ).status_code
            == 422
        )

        # First insert returns 201; duplicate returns existing row (200) without duplicating
        res_create = client.post("/dam-levels", json=dam_payload, headers=prov_reviewer_hdr)
        assert res_create.status_code == 201
        created_id = res_create.json()["id"]

        res_dup = client.post("/dam-levels", json=dam_payload, headers=pdrrmo_admin_hdr)
        assert res_dup.status_code == 200
        assert res_dup.json()["id"] == created_id

        with SessionFactory() as db:
            assert db.query(DamLevel).count() == 1

        # POST /dam-levels/sync-pagasa requires province-wide admin
        assert client.post("/dam-levels/sync-pagasa", headers=viewer_hdr).status_code == 403
        assert client.post("/dam-levels/sync-pagasa", headers=prov_reviewer_hdr).status_code == 403
        assert client.post("/dam-levels/sync-pagasa", headers=muni_admin_hdr).status_code == 403

        monkeypatch.setattr(
            "app.api.routers.dam_levels.sync_pagasa_dam_levels",
            lambda _db: {
                "status": "ok",
                "inserted": 2,
                "skipped": 1,
                "dams": ["Angat", "Ipo", "Bustos"],
                "error": None,
            },
        )
        res_sync = client.post("/dam-levels/sync-pagasa", headers=pdrrmo_admin_hdr)
        assert res_sync.status_code == 200
        assert res_sync.json() == {
            "status": "ok",
            "inserted": 2,
            "skipped": 1,
            "dams": ["Angat", "Ipo", "Bustos"],
            "error": None,
        }

        # POST /flood-reports RBAC, scoping & validation
        flood_norz = {
            "barangay": "San Mateo",
            "municipality": "norzagaray",
            "report_date": "2026-11-26T09:00:00",
            "flood_depth_ft": 2.5,
            "source_url": "https://ndrrmc.gov.ph/report/1",
        }
        assert client.post("/flood-reports", json=flood_norz).status_code == 401
        assert client.post("/flood-reports", json=flood_norz, headers=viewer_hdr).status_code == 403

        # Municipal user cannot post for another municipality
        flood_drt = {**flood_norz, "municipality": "drt"}
        assert client.post("/flood-reports", json=flood_drt, headers=muni_admin_hdr).status_code == 403

        # Invalid municipality or negative depth -> 422
        assert (
            client.post(
                "/flood-reports",
                json={**flood_norz, "municipality": "invalid_town"},
                headers=muni_admin_hdr,
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/flood-reports",
                json={**flood_norz, "flood_depth_ft": -0.5},
                headers=muni_admin_hdr,
            ).status_code
            == 422
        )

        # Municipal admin succeeds for own municipality
        res_muni = client.post("/flood-reports", json=flood_norz, headers=muni_admin_hdr)
        assert res_muni.status_code == 201
        assert res_muni.json()["municipality"] == "norzagaray"
        assert res_muni.json()["flood_depth_ft"] == pytest.approx(2.5)

        # Province-wide reviewer succeeds for any municipality (and None depth)
        res_prov = client.post(
            "/flood-reports",
            json={**flood_drt, "flood_depth_ft": None},
            headers=prov_reviewer_hdr,
        )
        assert res_prov.status_code == 201
        assert res_prov.json()["municipality"] == "drt"
        assert res_prov.json()["flood_depth_ft"] is None
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()


# ---------------------------------------------------------------------------
# 4. Webhook Retries, NotificationLog Persistence & likely_driver Surfacing
# ---------------------------------------------------------------------------


def _seed_scene_with_driver_event(
    db,
    tmp_path: Path,
    *,
    likely_driver: str | None = "kaingin_or_fire_suspected",
) -> tuple[NdviScene, DegradationEvent]:
    raster_path = tmp_path / f"scene_{uuid4().hex[:6]}.tif"
    raster_path.write_bytes(b"stub")
    Path(f"{raster_path}.metadata.json").write_text(
        json.dumps(
            {
                "selected_source": "sentinel-2",
                "imagery_mode": "sentinel2_median_composite",
                "fallback_used": False,
                "usable_coverage_pct": 88.0,
                "quality_warnings": [],
            }
        ),
        encoding="utf-8",
    )
    scene = NdviScene(
        capture_date=datetime(2026, 11, 20, 8, 0, 0),
        source="sentinel-2",
        cloud_cover_pct=5.0,
        geometry=from_shape(box(121.12, 14.92, 121.18, 14.98), srid=4326),
        raster_ref=str(raster_path),
        processing_status=ProcessingStatus.COMPLETE,
    )
    db.add(scene)
    db.flush()

    snapshot: dict[str, Any] = {"rf_probability": 0.94}
    if likely_driver is not None:
        snapshot["likely_driver"] = likely_driver

    ev = DegradationEvent(
        scene_id=scene.id,
        geometry=from_shape(box(121.14, 15.02, 121.15, 15.03), srid=4326),
        hectares_lost=4.2,
        ndvi_delta=-0.52,
        detector_layer=DetectorLayer.BOTH,
        confidence_score=0.94,
        status=EventStatus.NEW,
        reviewed=False,
        feature_snapshot=snapshot,
        slope_deg=31.0,
        rainfall_7d_mm=125.0,
        compound_hazard_score=0.72,
        thermal_hotspot_detected=True,
        embedding_drift_score=0.41,
    )
    db.add(ev)
    db.flush()

    db.add(
        Alert(
            event_id=ev.id,
            municipality=Municipality.DRT,
            severity="elevated",
            generated_at=datetime(2026, 11, 20, 8, 0, 0),
            correlated_dam_ids=[],
            correlated_flood_ids=[],
        )
    )
    db.commit()
    return scene, ev


def test_webhook_retry_policies_audit_logging_and_likely_driver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "webhook_retry.db")
    try:
        with SessionFactory() as db:
            scene, ev = _seed_scene_with_driver_event(
                db, tmp_path, likely_driver="kaingin_or_fire_suspected"
            )

            # A. Retry on RequestError and 429, succeeding on 3rd attempt with exponential backoff
            sleep_calls: list[float] = []
            attempt_num = 0
            captured_payloads: list[dict[str, Any]] = []

            def flaky_post(url: str, *, json: dict[str, Any], timeout: float):
                nonlocal attempt_num
                attempt_num += 1
                captured_payloads.append(json)
                req = httpx.Request("POST", url)
                if attempt_num == 1:
                    raise httpx.ConnectError("transient dns", request=req)
                if attempt_num == 2:
                    return httpx.Response(429, request=req)
                return httpx.Response(200, request=req)

            monkeypatch.setattr(httpx, "post", flaky_post)
            res_ok = dispatch_scheduled_degradation_alerts(
                db,
                scene=scene,
                trigger_source="scheduled_yoy",
                webhook_url="https://example.invalid/hook",
                max_attempts=3,
                backoff_base_seconds=0.5,
                sleep_fn=sleep_calls.append,
            )
            assert res_ok["dispatched"] is True
            assert attempt_num == 3
            assert sleep_calls == [0.5, 1.0]

            # Generic payload surfaces likely_driver
            generic_ev = captured_payloads[0]["events"][0]
            assert generic_ev["likely_driver"] == "kaingin_or_fire_suspected"

            # Discord & Slack payloads surface likely_driver
            discord_payload = build_webhook_payload(
                "discord",
                scene=scene,
                trigger_source="scheduled_yoy",
                events=[generic_ev],
                scene_meta={"quality_warnings": [], "fallback_used": False, "usable_coverage_pct": 88.0},
            )
            assert "kaingin_or_fire_suspected" in discord_payload["embeds"][0]["fields"][0]["value"]

            slack_payload = build_webhook_payload(
                "slack",
                scene=scene,
                trigger_source="scheduled_yoy",
                events=[generic_ev],
                scene_meta={"quality_warnings": [], "fallback_used": False, "usable_coverage_pct": 88.0},
            )
            assert "kaingin_or_fire_suspected" in slack_payload["text"]

            # NotificationLog persisted with simulated=False and channel="webhook:generic"
            logs = db.query(NotificationLog).filter(NotificationLog.event_id == ev.id).all()
            assert len(logs) == 1
            assert logs[0].channel == "webhook:generic"
            assert logs[0].simulated is False
            assert "status=delivered" in logs[0].content
            assert "kaingin_or_fire_suspected" in logs[0].content

            # B. Do NOT retry non-429 4xx (e.g., 400 Bad Request)
            bad_req_calls = 0
            bad_req_sleeps: list[float] = []

            def bad_request_post(url: str, *, json: dict[str, Any], timeout: float):
                nonlocal bad_req_calls
                bad_req_calls += 1
                req = httpx.Request("POST", url)
                return httpx.Response(400, request=req)

            monkeypatch.setattr(httpx, "post", bad_request_post)
            res_400 = dispatch_scheduled_degradation_alerts(
                db,
                scene=scene,
                trigger_source="scheduled_yoy",
                webhook_url="https://discord.com/api/webhooks/111/tok",
                max_attempts=3,
                backoff_base_seconds=0.5,
                sleep_fn=bad_req_sleeps.append,
            )
            assert res_400["dispatched"] is False
            assert res_400["reason"] == "dispatch_error"
            assert bad_req_calls == 1
            assert bad_req_sleeps == []

            logs_after_fail = (
                db.query(NotificationLog)
                .filter(NotificationLog.event_id == ev.id)
                .order_by(NotificationLog.id.asc())
                .all()
            )
            assert len(logs_after_fail) == 2
            assert logs_after_fail[1].channel == "webhook:discord"
            assert logs_after_fail[1].simulated is False
            assert "status=failed" in logs_after_fail[1].content

            # C. NotificationLog DB failure never crashes dispatch
            monkeypatch.setattr(
                httpx,
                "post",
                lambda url, *, json, timeout: httpx.Response(200, request=httpx.Request("POST", url)),
            )
            monkeypatch.setattr(
                notification_dispatcher,
                "_persist_webhook_notification_logs",
                lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("log failure"))
                if False
                else None,
            )

            # Force actual internal db.add failure inside _persist_webhook_notification_logs
            monkeypatch.undo()
            monkeypatch.setattr(
                httpx,
                "post",
                lambda url, *, json, timeout: httpx.Response(200, request=httpx.Request("POST", url)),
            )
            orig_add = db.add

            def failing_add(obj: Any) -> None:
                if isinstance(obj, NotificationLog):
                    raise RuntimeError("notification_logs table locked")
                orig_add(obj)

            monkeypatch.setattr(db, "add", failing_add)
            res_log_fail = dispatch_scheduled_degradation_alerts(
                db,
                scene=scene,
                trigger_source="scheduled_yoy",
                webhook_url="https://hooks.slack.com/services/T1/B1/S1",
            )
            assert res_log_fail["dispatched"] is True
            assert res_log_fail["format"] == "slack"
    finally:
        engine.dispose()
