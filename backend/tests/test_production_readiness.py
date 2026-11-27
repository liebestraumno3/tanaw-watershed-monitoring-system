"""Integration and readiness tests verifying all P0/P1 production-readiness targets."""
from __future__ import annotations

import logging
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from app.core.authorization import can_access_alert, can_access_event
from app.core.enums import (
    AlertSeverity,
    AlertStatus,
    DetectorLayer,
    EventStatus,
    Municipality,
    Office,
    ProcessingStatus,
)
from app.core.rate_limit import extract_client_ip, login_rate_limiter
from app.core.security import create_access_token, hash_password
from app.db.session import SessionLocal, _resolve_database_url
from app.main import app
from app.models.models import Alert, DegradationEvent, NdviScene, User
from app.services.ml_persistence import (
    _write_scene_metadata,
    build_scene_processing_metadata,
    read_scene_metadata,
)
from app.services.spatial_utils import ANGAT_REF_LAT, ANGAT_REF_LON

client = TestClient(app)
REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _reset_login_rate_limiter():
    login_rate_limiter.reset()
    yield
    login_rate_limiter.reset()


def _login_headers(email: str, password: str = "Tanaw@2026!") -> dict[str, str]:
    resp = client.post("/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, f"Login failed for {email}: {resp.text}"
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def _create_user_headers(
    *,
    email: str,
    role: str,
    municipality: Municipality | None,
    office: Office = Office.PDRRMO,
) -> dict[str, str]:
    db = SessionLocal()
    try:
        user = User(
            name=f"Test {role}",
            office=office,
            municipality=municipality,
            email=email,
            role=role,
            hashed_password=hash_password("Tanaw@2026!"),
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        token = create_access_token({"sub": str(user.id)})
        return {"Authorization": f"Bearer {token}"}
    finally:
        db.close()


def _write_single_band_geotiff(
    path: Path,
    array: np.ndarray,
    *,
    nodata: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = array.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(121.05, 14.95, 0.0001, 0.0001),
        nodata=nodata,
    ) as dst:
        dst.write(array.astype(np.float32), 1)


def test_session_resolve_database_url_probes_configured_host_and_blocks_prod_sqlite_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """Target 1: _resolve_database_url probes host:port from URL and never downgrades prod to SQLite."""
    assert _resolve_database_url("", environment="development") == "sqlite:///./tanaw_dev.db"
    assert (
        _resolve_database_url("sqlite:///./custom.db", environment="development")
        == "sqlite:///./custom.db"
    )

    probed_targets: list[tuple[str, int]] = []

    class _FakeSocket:
        def close(self) -> None:
            return None

    def _succeeding_connect(address: tuple[str, int], timeout: float = 1.0):
        probed_targets.append((address[0], int(address[1])))
        return _FakeSocket()

    monkeypatch.setattr(socket, "create_connection", _succeeding_connect)
    docker_url = "postgresql+psycopg2://tanaw:secret@db:5433/tanaw_db"
    assert _resolve_database_url(docker_url, environment="development") == docker_url
    assert probed_targets == [("db", 5433)]

    probed_targets.clear()
    default_port_url = "postgresql://tanaw:secret@postgres-host/tanaw_db"
    assert _resolve_database_url(default_port_url, environment="development") == default_port_url
    assert probed_targets == [("postgres-host", 5432)]

    def _failing_connect(address: tuple[str, int], timeout: float = 1.0):
        probed_targets.append((address[0], int(address[1])))
        raise OSError("connection refused")

    probed_targets.clear()
    monkeypatch.setattr(socket, "create_connection", _failing_connect)
    with caplog.at_level(logging.WARNING):
        resolved_dev = _resolve_database_url(docker_url, environment="development")
    assert resolved_dev == "sqlite:///./tanaw_dev.db"
    assert probed_targets == [("db", 5433)]
    assert any("db:5433" in rec.message for rec in caplog.records)

    probed_targets.clear()
    assert _resolve_database_url(docker_url, environment="production") == docker_url
    assert _resolve_database_url(docker_url, environment=" PRODUCTION ") == docker_url
    assert probed_targets == []


def test_province_wide_viewer_can_read_event_detail_and_secondary_routes_but_cannot_mutate():
    """Target 2: Province-wide viewer can read event detail & secondary routes, blocked (403) on writes."""
    viewer_headers = _create_user_headers(
        email="province.viewer.readiness@tanaw.gov.ph",
        role="viewer",
        municipality=None,
        office=Office.DENR,
    )

    db = SessionLocal()
    try:
        viewer = (
            db.query(User)
            .filter(User.email == "province.viewer.readiness@tanaw.gov.ph")
            .first()
        )
        alert = db.query(Alert).order_by(Alert.id.asc()).first()
        assert viewer is not None and alert is not None
        event = db.query(DegradationEvent).filter(DegradationEvent.id == alert.event_id).first()
        assert event is not None
        _ = event.alerts
        assert can_access_event(viewer, event) is True
        assert can_access_alert(viewer, alert) is True
        event_id = int(event.id)
        alert_id = int(alert.id)
    finally:
        db.close()

    assert client.get(f"/events/{event_id}", headers=viewer_headers).status_code == 200
    assert (
        client.get(f"/imagery/before-after/{event_id}", headers=viewer_headers).status_code
        == 200
    )
    assert (
        client.get(
            f"/notifications/preview/{event_id}?channel=sms",
            headers=viewer_headers,
        ).status_code
        == 200
    )
    assert client.get("/dashboard/map", headers=viewer_headers).status_code == 200

    assert (
        client.patch(
            f"/events/{event_id}",
            json={"reviewed": True},
            headers=viewer_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/notifications/simulate",
            json={"event_id": event_id, "channel": "email"},
            headers=viewer_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/alerts/{alert_id}/notify-test",
            json={"channel": "email"},
            headers=viewer_headers,
        ).status_code
        == 403
    )


def test_dashboard_map_returns_real_geometry_centroids(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """Target 3a: GET /dashboard/map uses real event.geometry centroids and falls back cleanly."""
    headers = _login_headers("pdrrmo@tanaw.gov.ph")

    db = SessionLocal()
    try:
        scene = db.query(NdviScene).order_by(NdviScene.id.asc()).first()
        assert scene is not None
        poly = box(121.111, 14.911, 121.131, 14.931)
        event = DegradationEvent(
            scene_id=scene.id,
            geometry=from_shape(poly, srid=4326),
            hectares_lost=2.5,
            ndvi_delta=-0.35,
            detector_layer=DetectorLayer.BOTH,
            confidence_score=0.91,
            status=EventStatus.NEW,
            reviewed=False,
        )
        db.add(event)
        db.flush()
        db.add(
            Alert(
                event_id=event.id,
                municipality=Municipality.NORZAGARAY,
                severity=AlertSeverity.WATCH,
                generated_at=datetime.now(timezone.utc).replace(tzinfo=None),
                correlated_dam_ids=[],
                correlated_flood_ids=[],
                status=AlertStatus.PENDING,
            )
        )
        db.commit()
        db.refresh(event)
        target_event_id = int(event.id)
    finally:
        db.close()

    resp = client.get("/dashboard/map", headers=headers)
    assert resp.status_code == 200
    pins = resp.json()
    matching = [p for p in pins if p["event_id"] == target_event_id]
    assert len(matching) == 1
    pin = matching[0]
    assert pin["id"] == target_event_id
    assert pin["latitude"] == pytest.approx(14.921, abs=1e-5)
    assert pin["longitude"] == pytest.approx(121.121, abs=1e-5)

    # Verify empty-geometry fallback logs warning and returns Angat reference coordinates
    from app.api.routers import dashboard as dashboard_router

    monkeypatch.setattr(dashboard_router, "to_shape", lambda _geom: Polygon())
    with caplog.at_level(logging.WARNING):
        fallback_resp = client.get("/dashboard/map", headers=headers)
    assert fallback_resp.status_code == 200
    fallback_pin = next(p for p in fallback_resp.json() if p["event_id"] == target_event_id)
    assert fallback_pin["latitude"] == pytest.approx(ANGAT_REF_LAT, abs=1e-5)
    assert fallback_pin["longitude"] == pytest.approx(ANGAT_REF_LON, abs=1e-5)
    assert any("Missing or empty geometry" in rec.message for rec in caplog.records)


def test_imagery_before_after_uses_real_scene_and_evidence_urls(tmp_path: Path):
    """Target 3c: GET /imagery/before-after/{event_id} resolves real scene/evidence URLs."""
    headers = _login_headers("pdrrmo@tanaw.gov.ph")

    hist_raster = tmp_path / "hist_scene.tif"
    curr_raster = tmp_path / "curr_scene.tif"
    evidence_png = tmp_path / "evidence.png"
    hist_raster.write_bytes(b"hist")
    curr_raster.write_bytes(b"curr")
    Path(f"{curr_raster}.true-color.tif").write_bytes(b"truecolor")
    evidence_png.write_bytes(b"png")

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    db = SessionLocal()
    try:
        hist_scene = NdviScene(
            capture_date=now - timedelta(days=30),
            source="sentinel-2",
            cloud_cover_pct=4.0,
            geometry=from_shape(box(121.05, 14.90, 121.10, 14.95), srid=4326),
            raster_ref=str(hist_raster),
            processing_status=ProcessingStatus.COMPLETE,
        )
        prior_scene = NdviScene(
            capture_date=now - timedelta(days=4),
            source="sentinel-2",
            cloud_cover_pct=3.0,
            geometry=from_shape(box(121.05, 14.90, 121.10, 14.95), srid=4326),
            raster_ref="s2://prior-complete.tif",
            processing_status=ProcessingStatus.COMPLETE,
        )
        curr_scene = NdviScene(
            capture_date=now - timedelta(days=2),
            source="sentinel-2",
            cloud_cover_pct=5.5,
            geometry=from_shape(box(121.05, 14.90, 121.10, 14.95), srid=4326),
            raster_ref=str(curr_raster),
            processing_status=ProcessingStatus.COMPLETE,
        )
        no_raster_scene = NdviScene(
            capture_date=now - timedelta(days=60),
            source="sentinel-2",
            cloud_cover_pct=1.0,
            geometry=from_shape(box(121.05, 14.90, 121.10, 14.95), srid=4326),
            raster_ref="s2://earliest-no-prior.tif",
            processing_status=ProcessingStatus.COMPLETE,
        )
        db.add_all([hist_scene, prior_scene, curr_scene, no_raster_scene])
        db.flush()

        _write_scene_metadata(
            str(curr_raster),
            build_scene_processing_metadata(
                source="sentinel-2",
                historical_raster_path=str(hist_raster),
            ),
        )

        event_with_hist = DegradationEvent(
            scene_id=curr_scene.id,
            geometry=from_shape(box(121.06, 14.91, 121.07, 14.92), srid=4326),
            hectares_lost=1.5,
            ndvi_delta=-0.28,
            detector_layer=DetectorLayer.BOTH,
            confidence_score=0.89,
            status=EventStatus.NEW,
            reviewed=False,
            evidence_image_path=str(evidence_png),
        )
        event_evidence_only = DegradationEvent(
            scene_id=no_raster_scene.id,
            geometry=from_shape(box(121.06, 14.91, 121.07, 14.92), srid=4326),
            hectares_lost=1.2,
            ndvi_delta=-0.21,
            detector_layer=DetectorLayer.RULE_BASED,
            confidence_score=0.77,
            status=EventStatus.NEW,
            reviewed=False,
            evidence_image_path=str(evidence_png),
        )
        db.add_all([event_with_hist, event_evidence_only])
        db.commit()
        hist_id = int(hist_scene.id)
        prior_id = int(prior_scene.id)
        curr_id = int(curr_scene.id)
        ev_hist_id = int(event_with_hist.id)
        ev_only_id = int(event_evidence_only.id)
    finally:
        db.close()

    r1 = client.get(f"/imagery/before-after/{ev_hist_id}", headers=headers)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["before_image_url"] == f"/scenes/{hist_id}/true-color"
    assert d1["after_image_url"] == f"/scenes/{curr_id}/true-color"
    assert "/placeholder-imagery/" not in d1["before_image_url"]
    assert "/placeholder-imagery/" not in d1["after_image_url"]

    # Remove metadata so before_image_url falls back to prior completed scene
    meta_file = Path(f"{curr_raster}.metadata.json")
    meta_file.unlink()
    r2 = client.get(f"/imagery/before-after/{ev_hist_id}", headers=headers)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["before_image_url"] == f"/scenes/{prior_id}/true-color"
    assert d2["after_image_url"] == f"/scenes/{curr_id}/true-color"

    # Earliest scene with no prior scene and no local true-color falls back to event evidence URL
    r3 = client.get(f"/imagery/before-after/{ev_only_id}", headers=headers)
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["before_image_url"] == f"/events/{ev_only_id}/evidence"
    assert d3["after_image_url"] == f"/events/{ev_only_id}/evidence"


def test_imagery_timeline_uses_real_ndvi_mean_and_null_when_missing(tmp_path: Path):
    """Target 3b/3c/4a: GET /imagery/timeline resolves real NDVI mean or explicit null gaps."""
    pdrrmo_headers = _login_headers("pdrrmo@tanaw.gov.ph")
    drt_headers = _login_headers("drrmo.drt@tanaw.gov.ph")

    # Use a distinct future window isolated from seeded demo scenes
    day1 = datetime(2027, 1, 10, 6, 0, 0)
    day2 = datetime(2027, 1, 11, 6, 0, 0)
    day3 = datetime(2027, 1, 12, 6, 0, 0)
    day4 = datetime(2027, 1, 13, 6, 0, 0)

    meta_raster = tmp_path / "scene_meta.tif"
    ndvi_raster = tmp_path / "scene_ndvi.tif"
    meta_raster.write_bytes(b"meta")
    ndvi_raster.write_bytes(b"ndvi")
    _write_scene_metadata(
        str(meta_raster),
        build_scene_processing_metadata(source="sentinel-2", scene_ndvi_mean=0.71234),
    )
    assert read_scene_metadata(str(meta_raster), "sentinel-2")["scene_ndvi_mean"] == pytest.approx(
        0.7123
    )

    ndvi_data = np.array([[0.4, 0.6], [-9999.0, 0.8]], dtype=np.float32)
    _write_single_band_geotiff(Path(f"{ndvi_raster}.ndvi.tif"), ndvi_data, nodata=-9999.0)

    db = SessionLocal()
    try:
        s1 = NdviScene(
            capture_date=day1,
            source="sentinel-2",
            cloud_cover_pct=12.0,
            geometry=from_shape(box(121.05, 14.90, 121.10, 14.95), srid=4326),
            raster_ref=str(meta_raster),
            processing_status=ProcessingStatus.COMPLETE,
        )
        s2 = NdviScene(
            capture_date=day2,
            source="sentinel-2",
            cloud_cover_pct=8.0,
            geometry=from_shape(box(121.05, 14.90, 121.10, 14.95), srid=4326),
            raster_ref=str(ndvi_raster),
            processing_status=ProcessingStatus.COMPLETE,
        )
        s3 = NdviScene(
            capture_date=day3,
            source="sentinel-2",
            cloud_cover_pct=20.0,
            geometry=from_shape(box(121.05, 14.90, 121.10, 14.95), srid=4326),
            raster_ref="s2://snapshot-only.tif",
            processing_status=ProcessingStatus.COMPLETE,
        )
        s4 = NdviScene(
            capture_date=day4,
            source="sentinel-2",
            cloud_cover_pct=40.0,
            geometry=from_shape(box(121.05, 14.90, 121.10, 14.95), srid=4326),
            raster_ref="s2://no-ndvi-metrics.tif",
            processing_status=ProcessingStatus.COMPLETE,
        )
        db.add_all([s1, s2, s3, s4])
        db.flush()

        ev3 = DegradationEvent(
            scene_id=s3.id,
            geometry=from_shape(box(121.06, 14.91, 121.07, 14.92), srid=4326),
            hectares_lost=1.0,
            ndvi_delta=-0.25,
            detector_layer=DetectorLayer.BOTH,
            confidence_score=0.88,
            status=EventStatus.NEW,
            reviewed=False,
            feature_snapshot={"ndvi": 0.4321},
        )
        db.add(ev3)
        db.flush()
        db.add(
            Alert(
                event_id=ev3.id,
                municipality=Municipality.NORZAGARAY,
                severity=AlertSeverity.WATCH,
                generated_at=day3,
                correlated_dam_ids=[],
                correlated_flood_ids=[],
                status=AlertStatus.PENDING,
            )
        )
        db.commit()
    finally:
        db.close()

    resp = client.get(
        "/imagery/timeline?from=2027-01-10&to=2027-01-14",
        headers=pdrrmo_headers,
    )
    assert resp.status_code == 200
    series = {pt["date"]: pt for pt in resp.json()["ndvi_series"]}
    assert series["2027-01-10"]["ndvi_mean"] == pytest.approx(0.7123)
    assert series["2027-01-11"]["ndvi_mean"] == pytest.approx(0.6)
    assert series["2027-01-12"]["ndvi_mean"] == pytest.approx(0.4321)
    assert series["2027-01-13"]["ndvi_mean"] is None
    assert series["2027-01-13"]["scene_id"] is not None
    assert series["2027-01-14"]["ndvi_mean"] is None
    assert series["2027-01-14"]["scene_id"] is None

    # DRT user should not pick up Norzagaray event feature_snapshot on day 3
    drt_resp = client.get(
        "/imagery/timeline?from=2027-01-12&to=2027-01-12",
        headers=drt_headers,
    )
    assert drt_resp.status_code == 200
    assert drt_resp.json()["ndvi_series"][0]["ndvi_mean"] is None

    # Invalid municipality parameter must fail with 422
    bad_mun_resp = client.get(
        "/imagery/timeline?from=2027-01-10&to=2027-01-11&municipality=atlantis",
        headers=pdrrmo_headers,
    )
    assert bad_mun_resp.status_code == 422


def test_secondary_routes_enforce_municipality_and_reviewer_rbac():
    """Target 4: Secondary imagery, notification, and alert routes enforce scope & reviewer RBAC."""
    norz_admin_headers = _login_headers("drrmo.norzagaray@tanaw.gov.ph")
    norz_viewer_headers = _create_user_headers(
        email="norz.viewer.readiness@tanaw.gov.ph",
        role="viewer",
        municipality=Municipality.NORZAGARAY,
        office=Office.DRRMO,
    )

    db = SessionLocal()
    try:
        norz_alert = (
            db.query(Alert)
            .filter(Alert.municipality == Municipality.NORZAGARAY)
            .order_by(Alert.id.asc())
            .first()
        )
        drt_alert = (
            db.query(Alert)
            .filter(Alert.municipality == Municipality.DRT)
            .order_by(Alert.id.asc())
            .first()
        )
        assert norz_alert is not None and drt_alert is not None
        norz_event_id = int(norz_alert.event_id)
        norz_alert_id = int(norz_alert.id)
        drt_event_id = int(drt_alert.event_id)
        drt_alert_id = int(drt_alert.id)
    finally:
        db.close()

    # Cross-municipality isolation (Norzagaray admin cannot access DRT events/alerts -> 404)
    assert (
        client.get(
            f"/imagery/before-after/{drt_event_id}",
            headers=norz_admin_headers,
        ).status_code
        == 404
    )
    assert (
        client.get(
            f"/notifications/preview/{drt_event_id}?channel=sms",
            headers=norz_admin_headers,
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/notifications/simulate",
            json={"event_id": drt_event_id, "channel": "email"},
            headers=norz_admin_headers,
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/alerts/{drt_alert_id}/notify-test",
            json={"channel": "sms"},
            headers=norz_admin_headers,
        ).status_code
        == 404
    )

    # Same-municipality admin succeeds across all secondary routes
    assert (
        client.get(
            f"/imagery/before-after/{norz_event_id}",
            headers=norz_admin_headers,
        ).status_code
        == 200
    )
    assert (
        client.get(
            f"/notifications/preview/{norz_event_id}?channel=sms",
            headers=norz_admin_headers,
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/notifications/simulate",
            json={"event_id": norz_event_id, "channel": "email"},
            headers=norz_admin_headers,
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/alerts/{norz_alert_id}/notify-test",
            json={"channel": "sms"},
            headers=norz_admin_headers,
        ).status_code
        == 200
    )

    # Municipal user cannot override timeline municipality filter via query param
    tl_resp = client.get(
        "/imagery/timeline?from=2026-01-01&to=2026-01-02&municipality=drt",
        headers=norz_admin_headers,
    )
    assert tl_resp.status_code == 200
    assert tl_resp.json()["municipality"] == "norzagaray"

    # Municipal viewer can read same-municipality secondary GET routes, blocked (403) on mutations
    assert (
        client.get(
            f"/imagery/before-after/{norz_event_id}",
            headers=norz_viewer_headers,
        ).status_code
        == 200
    )
    assert (
        client.get(
            f"/notifications/preview/{norz_event_id}?channel=sms",
            headers=norz_viewer_headers,
        ).status_code
        == 200
    )
    assert (
        client.get(
            f"/imagery/before-after/{drt_event_id}",
            headers=norz_viewer_headers,
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/notifications/simulate",
            json={"event_id": norz_event_id, "channel": "email"},
            headers=norz_viewer_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/alerts/{norz_alert_id}/notify-test",
            json={"channel": "sms"},
            headers=norz_viewer_headers,
        ).status_code
        == 403
    )


def test_login_rate_limiter_uses_x_real_ip_header(monkeypatch: pytest.MonkeyPatch):
    """Target 5c: Login rate limiting buckets by reverse-proxy X-Real-IP before socket host."""
    class _ReqStub:
        def __init__(self, headers: dict[str, str], host: str | None) -> None:
            self.headers = headers
            self.client = type("Client", (), {"host": host})() if host is not None else None

    assert extract_client_ip(_ReqStub({"X-Real-IP": " 203.0.113.10 "}, "127.0.0.1")) == "203.0.113.10"
    assert extract_client_ip(_ReqStub({"X-Real-IP": "   "}, "10.0.0.5")) == "10.0.0.5"
    assert extract_client_ip(_ReqStub({}, None)) == "unknown"

    monkeypatch.setenv("AUTH_RATE_LIMIT_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("AUTH_RATE_LIMIT_WINDOW_SECONDS", "60")

    payload = {"email": "pdrrmo@tanaw.gov.ph", "password": "WrongPassword!"}
    for _ in range(2):
        r = client.post("/auth/login", json=payload, headers={"X-Real-IP": "203.0.113.10"})
        assert r.status_code == 401

    blocked = client.post("/auth/login", json=payload, headers={"X-Real-IP": "203.0.113.10"})
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1

    # Different client IP behind Caddy is unaffected for the same target email
    other_ip = client.post(
        "/auth/login",
        json={"email": "pdrrmo@tanaw.gov.ph", "password": "Tanaw@2026!"},
        headers={"X-Real-IP": "203.0.113.99"},
    )
    assert other_ip.status_code == 200


def test_copernicus_dem_collection_updated_and_backend_ci_installs_ml_requirements():
    """Targets 5a & 5b: GEE DEM uses GLO30_2024_1 and backend CI installs both requirement files."""
    from ingestion.fetch_scenes import COPERNICUS_DEM_COLLECTION

    assert COPERNICUS_DEM_COLLECTION == "COPERNICUS/DEM/GLO30_2024_1"
    fetch_scenes_src = (REPO_ROOT / "ml" / "ingestion" / "fetch_scenes.py").read_text(
        encoding="utf-8"
    )
    assert "COPERNICUS/DEM/GLO30_2024_1" in fetch_scenes_src
    assert (
        fetch_scenes_src.replace("COPERNICUS/DEM/GLO30_2024_1", "").find("COPERNICUS/DEM/GLO30")
        == -1
    )

    ci_yml = (REPO_ROOT / ".github" / "workflows" / "backend-ci.yml").read_text(encoding="utf-8")
    assert "backend/requirements.txt" in ci_yml
    assert "ml/requirements.txt" in ci_yml
    assert "pip install -r requirements.txt -r ../ml/requirements.txt" in ci_yml
    assert "pip install ruff pytest" in ci_yml
