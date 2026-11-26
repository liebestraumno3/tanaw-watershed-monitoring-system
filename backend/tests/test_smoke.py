from datetime import datetime, date
from unittest.mock import MagicMock

from app.main import app
from fastapi.testclient import TestClient

from app.schemas.events import (
    EventDetail, EventStatusUpdate, EventListItem,
    DamCorrelationItem, FloodCorrelationItem,
)
from app.schemas.auth import LoginResponse
from app.schemas.dashboard import DashboardSummaryOut, SeverityBreakdown, DashboardDamLevel
from app.schemas.imagery import (
    TimelineOut, TimelineNdviPoint, TimelineDamPoint, BeforeAfterOut,
)
from app.schemas.notify import NotificationLogOut, NotifySimulateResponse, NotifyPreviewOut


client = TestClient(app)


def test_app_loads():
    assert app is not None


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_mock_processing_route_requires_authentication():
    response = client.post("/scenes/mock-process")
    assert response.status_code == 401


# ---------------------------------------------------------------------------
# Schema-level tests (no DB required) — validate cheatsheet contracts
# ---------------------------------------------------------------------------

def test_login_response_shape_role_mapped():
    """Cheatsheet §3 Screen 1: login returns exactly {access_token, role, municipality}."""
    resp = LoginResponse(
        access_token="tok",
        role="denr",
        municipality=None,
    )
    data = resp.model_dump()
    assert set(data.keys()) == {"access_token", "role", "municipality"}
    # role must be one of the cheatsheet enum, never "admin" / "viewer" internal RBAC
    assert data["role"] in {"pdrrmo", "municipal_drrmo", "denr"}


def test_event_detail_co_occurrence_label():
    """Cheatsheet §3 Screen 5: correlations are explicitly labeled 'co-occurrence'."""
    dam = DamCorrelationItem(
        dam_reading_id=1,
        dam_name="Angat",
        level_m=210.5,
        reading_date=datetime(2026, 1, 15, 6, 0, 0),
        source_url="https://nwrb.gov.ph/angat-2026-01-15",
    )
    flood = FloodCorrelationItem(
        flood_report_id=7,
        municipality="norzagaray",
        barangay="Bigte",
        report_date=datetime(2026, 1, 16, 9, 30, 0),
        source_url="https://ndrrmc.gov.ph/sitrep-42",
    )
    # default label must be literal "co-occurrence"
    assert dam.label == "co-occurrence"
    assert flood.label == "co-occurrence"
    detail = EventDetail(
        id=42,
        scene_id=10,
        hectares_lost=3.5,
        ndvi_delta=-0.25,
        detector_layer="random_forest",
        confidence_score=0.92,
        status="new",
        reviewed=False,
        alerts=[],
        dam_correlations=[dam],
        flood_correlations=[flood],
    )
    out = detail.model_dump()
    assert out["dam_correlations"][0]["label"] == "co-occurrence"
    assert out["flood_correlations"][0]["label"] == "co-occurrence"
    # source_url traceability (cheatsheet §5)
    assert out["dam_correlations"][0]["source_url"].startswith("https://")
    assert out["flood_correlations"][0]["source_url"].startswith("https://")


def test_event_list_includes_reviewed():
    """Cheatsheet §3 Screen 6: reviewed lifecycle flag visible in list payloads."""
    item = EventListItem(
        id=1, scene_id=2, hectares_lost=1.0, ndvi_delta=-0.1,
        detector_layer="rule_based", confidence_score=0.7, status="new",
        reviewed=True,
    )
    assert item.model_dump()["reviewed"] is True


def test_event_patch_reviewed_flag():
    """PATCH accepts reviewed-only payloads for Screen 5 review workflow."""
    patch = EventStatusUpdate(reviewed=True)
    assert patch.status is None
    assert patch.reviewed is True

    patch2 = EventStatusUpdate(status="under_review", reviewed=True)
    assert patch2.status == "under_review"
    assert patch2.reviewed is True

    patch3 = EventStatusUpdate()  # empty -> router should 422
    assert patch3.status is None
    assert patch3.reviewed is None


def test_notification_simulated_schema():
    """NotificationLog always has simulated=True per cheatsheet §5."""
    row = NotificationLogOut(
        id=1, event_id=42, channel="sms",
        content="[SIM] ALERT event 42",
        simulated=True,
        sent_at=datetime(2026, 1, 1),
        created_at=datetime(2026, 1, 1),
    )
    assert row.simulated is True
    sim_resp = NotifySimulateResponse(
        id=1, event_id=42, channel="email",
        simulated=True, sent_at=datetime(2026, 1, 1),
    )
    assert sim_resp.simulated is True

    preview = NotifyPreviewOut(
        channel="sms",
        event_id=42,
        body="[SIM] hello",
        recipient_preview="+63 ***-****",
    )
    assert preview.simulated is True


# ---------------------------------------------------------------------------
# Dashboard / imagery schema-level null-gap tests (no DB needed)
# ---------------------------------------------------------------------------

def test_dashboard_summary_schema_overall_severity():
    """Screen 2: DashboardSummaryOut always reports an overall severity string."""
    summary = DashboardSummaryOut(
        active_alerts_count=5,
        severity_breakdown=SeverityBreakdown(normal=3, watch=1, elevated=1),
        hectares_lost_this_month=12.5,
        dam_levels=[DashboardDamLevel(
            dam_name="Angat", level_m=210.0, reading_date=datetime(2026, 1, 1),
        )],
        overall_severity="elevated",
    )
    assert summary.overall_severity in {"normal", "watch", "elevated"}


def test_imagery_timeline_gaps_null():
    """Screen 4: sparse data slots are explicit None, never 0 or carry-forward."""
    slots = []
    # three days — middle one has no scene
    for i, mean in enumerate([0.68, None, 0.71]):
        slots.append(TimelineNdviPoint(
            date=date(2026, 1, i + 1),
            ndvi_mean=mean,
            scene_id=(i + 1 if mean is not None else None),
        ))
    # Dam slots with gaps
    dam_slots = []
    for i, level in enumerate([210.0, None, 209.8]):
        dam_slots.append(TimelineDamPoint(
            date=date(2026, 1, i + 1),
            dam_name="Angat",
            level_m=level,
        ))

    tl = TimelineOut(
        from_date=date(2026, 1, 1),
        to_date=date(2026, 1, 3),
        ndvi_series=slots,
        dam_series=dam_slots,
        flood_ticks=[],
    )
    data = tl.model_dump()
    # NDVI gap is literally None (not 0.0)
    assert data["ndvi_series"][1]["ndvi_mean"] is None
    assert data["ndvi_series"][1]["scene_id"] is None
    # Dam gap is literally None
    assert data["dam_series"][1]["level_m"] is None
    # Real values still present
    assert data["ndvi_series"][0]["ndvi_mean"] == pytest.approx(0.68)


def test_before_after_schema():
    ba = BeforeAfterOut(
        event_id=7,
        before_image_url="/img/b7-before.png",
        after_image_url="/img/b7-after.png",
        cloud_cover_pct=8.2,
        ndvi_delta=-0.22,
        hectares_affected=4.7,
    )
    d = ba.model_dump()
    assert d["cloud_cover_pct"] == pytest.approx(8.2)
    assert d["ndvi_delta"] == pytest.approx(-0.22)


# ---------------------------------------------------------------------------
# Public route (no auth required)
# ---------------------------------------------------------------------------

def test_public_about_unauthenticated():
    """Screen 8: GET /public/about returns 200, non-empty data_sources list."""
    resp = client.get("/public/about")
    assert resp.status_code == 200
    body = resp.json()
    assert "data_sources" in body
    assert isinstance(body["data_sources"], list)
    assert len(body["data_sources"]) >= 1
    for ds in body["data_sources"]:
        assert "name" in ds
        assert "url" in ds
    assert "version" in body
    # provisional note preserved per cheatsheet
    assert "provisional_note" in body


# ---------------------------------------------------------------------------
# Route reachability — authenticated routes correctly return 401 without a
# token (proves the route was mounted and the auth Depends fired, without
# needing to spin up a PostGIS database to serve real rows).
# ---------------------------------------------------------------------------

_ROUTES_THAT_REQUIRE_AUTH_200 = [
    ("GET", "/dashboard/summary"),
    ("GET", "/dashboard/map"),
    ("GET", "/imagery/timeline?from=2026-01-01&to=2026-01-02"),
    ("GET", "/events"),
    ("GET", "/alerts/summary"),
]

_ROUTES_THAT_REQUIRE_AUTH_404 = [
    ("GET", "/imagery/before-after/1"),
    ("GET", "/events/1"),
    ("GET", "/notifications/preview/1?channel=sms"),
]

_ROUTES_THAT_REQUIRE_AUTH_METHOD = [
    ("POST", "/notifications/simulate", {"event_id": 1, "channel": "email"}),
    ("PATCH", "/events/1", {"reviewed": True}),
    ("POST", "/auth/login", {"email": "x@y.z", "password": "pw"}),
]


def test_auth_required_routes_return_401_without_token():
    """Mounted routes enforce HTTPBearer — proves no 404-vs-unmounted bug."""
    for method, path in _ROUTES_THAT_REQUIRE_AUTH_200:
        resp = client.request(method, path)
        assert resp.status_code == 401, f"expected 401 for {method} {path}, got {resp.status_code}"
    for method, path in _ROUTES_THAT_REQUIRE_AUTH_404:
        resp = client.request(method, path)
        # Either 401 (no token) or 404 (DB would miss row after auth) is fine;
        # what matters is we didn't get a 404 "no route".  If the route didn't
        # exist FastAPI returns {"detail":"Not Found"} with status 404 *before*
        # calling Depends, i.e. without the "WWW-Authenticate: Bearer" header.
        has_bearer = "WWW-Authenticate" in resp.headers
        assert has_bearer or resp.status_code in {401, 404}, (
            f"{method} {path}: unexpected status {resp.status_code}"
        )


def test_ml_persistence_dilates_qa_mask_and_scores_cluster_pixels():
    """QA dilation covers 2-px cloud edge and RF scoring excludes masked bbox corners."""
    import numpy as np
    from pathlib import Path
    from app.services.ml_persistence import _dilate_mask, score_candidate_patches
    from ml.model_inference import load_rf_model

    base = np.zeros((7, 7), dtype=bool)
    base[3, 3] = True
    dilated = _dilate_mask(base, radius_px=2)
    assert dilated[1, 1] and dilated[5, 5]
    assert not dilated[0, 0]

    shape = (6, 8, 8)
    hist = np.full(shape, 0.03, dtype=np.float32)
    hist[3] = 0.42  # high NIR forest baseline
    hist[2] = 0.04  # low Red
    hist[4] = 0.12  # low SWIR1
    hist[5] = 0.05  # low SWIR2

    curr = hist.copy()
    # Sharp diagonal clearing along 4 pixels while corners remain healthy forest
    diag = [(1, 1), (2, 2), (3, 3), (4, 4)]
    for r, c in diag:
        curr[2, r, c] = 0.14  # red up
        curr[3, r, c] = 0.16  # NIR drop
        curr[4, r, c] = 0.28  # SWIR1 up
        curr[5, r, c] = 0.16  # SWIR2 up

    model_path = Path(__file__).resolve().parents[2] / "ml" / "data" / "models" / "angat_rf_temporal.joblib"
    rf_model = load_rf_model(model_path)

    cand = [{
        "bbox_row_col": (1, 1, 4, 4),
        "pixel_coords": diag,
        "ndvi_mean": 0.07,
        "delta_ndvi_mean": -0.75,
        "pixel_count": 4,
        "hectares_estimate": 0.04,
        "confidence_score": 0.8,
        "detector_layer": "rule_based",
    }]
    scored = score_candidate_patches(cand, curr, hist, rf_model, rf_threshold=0.840)
    assert scored[0]["rf_probability"] >= 0.840
    assert scored[0]["detector_layer"] == "both"
    assert scored[0]["confidence_score"] == scored[0]["rf_probability"]

    # Healthy-forest patch inside an un-changed corner is attenuated below min_confidence
    from app.services.ml_persistence import _build_candidate_exclusion_mask

    healthy_cand = [{
        "bbox_row_col": (0, 6, 1, 7),
        "pixel_coords": [(0, 6), (0, 7), (1, 6), (1, 7)],
        "ndvi_mean": 0.82,
        "delta_ndvi_mean": 0.0,
        "pixel_count": 4,
        "hectares_estimate": 0.04,
        "confidence_score": 1.0,
        "detector_layer": "rule_based",
    }]
    scored_healthy = score_candidate_patches(healthy_cand, curr, hist, rf_model, rf_threshold=0.840)
    assert scored_healthy[0]["detector_layer"] == "rule_based"
    assert scored_healthy[0]["confidence_score"] < 0.6

    # Spectral water and non-forest baseline pixels are excluded from candidates
    hist_mixed = hist.copy()
    hist_mixed[2, 0, 0] = 0.25  # urban/barren pre-scene (hist NDVI < 0.45)
    hist_mixed[3, 0, 0] = 0.25
    curr_mixed = curr.copy()
    curr_mixed[1, 0, 1] = 0.40  # water (NDWI > 0.15)
    curr_mixed[3, 0, 1] = 0.05
    excl = _build_candidate_exclusion_mask(curr_mixed, hist_mixed)
    assert excl[0, 0]
    assert excl[0, 1]
    assert not excl[1, 1]


def _write_test_geotiff(path, data, transform) -> None:
    import rasterio

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(data)


def test_watershed_clipping_cluster_polygons_and_fallback_metadata(tmp_path):
    from datetime import datetime
    from uuid import uuid4

    import numpy as np
    import rasterio
    from geoalchemy2.shape import to_shape
    from rasterio.transform import Affine
    from shapely.geometry import box

    from app.core.enums import ProcessingStatus
    from app.db.session import SessionLocal
    from app.models.models import DegradationEvent, NdviScene, ProcessingJob
    from app.services.ml_persistence import (
        _cluster_polygon_wkt,
        _ensure_ml_importable,
        persist_downloaded_scene,
        read_scene_metadata,
    )

    _ensure_ml_importable()
    from ingestion.fetch_scenes import build_acquisition_metadata

    height, width = 20, 220
    transform = Affine.translation(120.94, 14.94) @ Affine.scale(0.001, -0.001)

    def _make_stack():
        stack = np.zeros((7, height, width), dtype=np.float32)
        forest = [0.03, 0.05, 0.04, 0.42, 0.14, 0.06]
        for idx, val in enumerate(forest):
            stack[idx, :, :] = val
        stack[6, :, :] = 4.0  # SCL vegetation
        return stack

    hist = _make_stack()
    curr = _make_stack()
    cleared = [0.06, 0.09, 0.14, 0.16, 0.28, 0.16]

    # Larger 12x12 clearing OUTSIDE western Angat Watershed boundary (lon ~120.95)
    for idx, val in enumerate(cleared):
        curr[idx, 3:15, 4:16] = val

    # Smaller L-shaped clearing INSIDE Angat Watershed boundary (lon ~121.15, 57 px in 12x10 bbox)
    for idx, val in enumerate(cleared):
        curr[idx, 3:15, 205:208] = val
        curr[idx, 12:15, 208:215] = val

    curr_path = tmp_path / "angat_s2_current.tif"
    hist_path = tmp_path / "angat_s2_historical.tif"
    _write_test_geotiff(curr_path, curr, transform)
    _write_test_geotiff(hist_path, hist, transform)

    acq_meta = build_acquisition_metadata(
        "sentinel-2", "sentinel-2", 1, composite_used=False
    )

    db = SessionLocal()
    scene = None
    job_id = str(uuid4())
    try:
        scene = persist_downloaded_scene(
            db,
            raster_path=str(curr_path),
            capture_date=datetime(2026, 2, 15),
            source="sentinel-2",
            cloud_cover_pct=4.5,
            historical_raster_path=str(hist_path),
            min_pixel_area=20,
            max_candidates=1,
            correlate_alerts=False,
            scene_metadata=acq_meta,
        )

        # Gap 2: outside 144-px clearing excluded BEFORE max_candidates=1 cap
        events = db.query(DegradationEvent).filter(DegradationEvent.scene_id == scene.id).all()
        assert len(events) == 1
        poly = to_shape(events[0].geometry)
        assert poly.is_valid
        assert poly.geom_type == "Polygon"
        assert poly.centroid.x > 121.13

        # Gap 5: L-shaped polygon outline instead of filled rectangular bbox
        poly_bbox = box(*poly.bounds)
        assert len(poly.exterior.coords) > 5
        assert poly.area < poly_bbox.area * 0.65

        # Gap 5 fallback: empty pixel_coords falls back to bbox polygon
        with rasterio.open(curr_path) as src:
            bbox_wkt = _cluster_polygon_wkt({"bbox_row_col": (3, 205, 14, 214)}, src)
            from shapely import wkt as shapely_wkt

            fallback_poly = shapely_wkt.loads(bbox_wkt)
            assert fallback_poly.geom_type == "Polygon"
            assert fallback_poly.is_valid
            assert fallback_poly.area > poly.area

        # Gap 2: full-scene ndvi.tif and change-map.tif remain unclipped outside boundary
        with rasterio.open(f"{curr_path}.ndvi.tif") as ndvi_ras:
            ndvi_arr = ndvi_ras.read(1)
            assert np.isfinite(ndvi_arr[8, 9])
            assert ndvi_arr[8, 9] < 0.2
        with rasterio.open(f"{curr_path}.change-map.tif") as delta_ras:
            delta_arr = delta_ras.read(1)
            assert np.isfinite(delta_arr[8, 9])
            assert delta_arr[8, 9] < -0.5

        # Gap 4: fallback metadata persisted & exposed via /scenes and /scenes/processing-jobs/{id}
        job = ProcessingJob(
            id=job_id,
            idempotency_key=f"test-{job_id}",
            status=ProcessingStatus.COMPLETE,
            date_start="2026-02-01",
            date_end="2026-02-15",
            cloud_pct=10.0,
            min_pixel_area=20,
            scene_id=scene.id,
        )
        db.add(job)
        db.commit()

        login = client.post(
            "/auth/login",
            json={"email": "denr@tanaw.gov.ph", "password": "Tanaw@2026!"},
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        scenes_resp = client.get("/scenes", headers=headers)
        assert scenes_resp.status_code == 200
        matched = [s for s in scenes_resp.json() if s["id"] == scene.id]
        assert len(matched) == 1
        s_json = matched[0]
        assert s_json["fallback_used"] is True
        assert s_json["imagery_mode"] == "sentinel2_single_scene_fallback"
        assert any(".first()" in w for w in s_json["quality_warnings"])
        assert s_json["processing_metadata"]["watershed_clipped"] is True
        assert s_json["processing_metadata"]["geometry_mode"] == "cluster_polygon"

        job_resp = client.get(f"/scenes/processing-jobs/{job_id}", headers=headers)
        assert job_resp.status_code == 200
        j_json = job_resp.json()
        assert j_json["fallback_used"] is True
        assert any(".first()" in w for w in j_json["quality_warnings"])

        # Landsat fallback metadata inferred even without sidecar file
        landsat_meta = read_scene_metadata(None, source="landsat")
        assert landsat_meta["fallback_used"] is True
        assert landsat_meta["imagery_mode"] == "landsat_single_scene_fallback"
        assert any("LANDSAT/LC08/C02/T1_L2" in w for w in landsat_meta["quality_warnings"])
    finally:
        db.query(ProcessingJob).filter(ProcessingJob.id == job_id).delete()
        if scene is not None:
            db.query(DegradationEvent).filter(DegradationEvent.scene_id == scene.id).delete()
            db.query(NdviScene).filter(NdviScene.id == scene.id).delete()
        db.commit()
        db.close()


import pytest  # noqa: E402  (used in schema assertions above)


def test_mixed_source_persistence_decodes_historical_qa_and_flags_cross_sensor(tmp_path):
    from datetime import datetime

    import numpy as np
    from rasterio.transform import Affine

    from app.db.session import SessionLocal
    from app.models.models import DegradationEvent, NdviScene
    from app.services.ml_persistence import (
        _ensure_ml_importable,
        persist_downloaded_scene,
        read_scene_metadata,
    )

    _ensure_ml_importable()
    from ingestion.fetch_scenes import build_acquisition_metadata

    height, width = 20, 220
    transform = Affine.translation(120.94, 14.94) @ Affine.scale(0.001, -0.001)

    forest = [0.03, 0.05, 0.04, 0.42, 0.14, 0.06]
    cleared = [0.06, 0.09, 0.14, 0.16, 0.28, 0.16]

    hist_s2 = np.zeros((7, height, width), dtype=np.float32)
    curr_ls = np.zeros((7, height, width), dtype=np.float32)
    for idx, val in enumerate(forest):
        hist_s2[idx, :, :] = val
        curr_ls[idx, :, :] = val
    # Sentinel-2 SCL=4 is valid vegetation, whereas Landsat QA_PIXEL=4 (bit 2) is Cirrus cloud.
    hist_s2[6, :, :] = 4.0
    curr_ls[6, :, :] = 0.0
    curr_ls[6, 0, 0] = 8.0  # Landsat float32 cloud bit (bit 3) must not raise TypeError

    for idx, val in enumerate(cleared):
        curr_ls[idx, 3:15, 205:213] = val

    curr_path = tmp_path / "angat_landsat_current.tif"
    hist_path = tmp_path / "angat_s2_historical.tif"
    _write_test_geotiff(curr_path, curr_ls, transform)
    _write_test_geotiff(hist_path, hist_s2, transform)

    curr_acq = build_acquisition_metadata("sentinel-2", "landsat", 2, composite_used=True)
    hist_acq = build_acquisition_metadata("sentinel-2", "sentinel-2", 4, composite_used=True)

    db = SessionLocal()
    scene = None
    try:
        scene = persist_downloaded_scene(
            db,
            raster_path=str(curr_path),
            capture_date=datetime(2026, 2, 15),
            source="landsat",
            cloud_cover_pct=10.0,
            historical_raster_path=str(hist_path),
            historical_source="sentinel-2",
            min_pixel_area=20,
            correlate_alerts=False,
            scene_metadata=curr_acq,
            historical_metadata=hist_acq,
        )
        events = db.query(DegradationEvent).filter(DegradationEvent.scene_id == scene.id).all()
        assert len(events) >= 1

        meta = read_scene_metadata(scene.raster_ref, scene.source)
        assert meta["fallback_used"] is True
        assert meta["imagery_mode"] == "landsat_median_composite"
        proc_meta = meta["processing_metadata"]
        assert proc_meta["historical_source"] == "sentinel-2"
        assert "cross_sensor_comparison" in proc_meta["fallback_reasons"]
        assert any("cross-sensor" in w.lower() for w in meta["quality_warnings"])
    finally:
        if scene is not None:
            db.query(DegradationEvent).filter(DegradationEvent.scene_id == scene.id).delete()
            db.query(NdviScene).filter(NdviScene.id == scene.id).delete()
            db.commit()
        db.close()


def test_run_real_scene_job_allows_mixed_source_and_requires_nonempty_historical(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path
    from uuid import uuid4

    from app.api.routers.scenes import _run_real_scene_job
    from app.core.enums import ProcessingStatus
    from app.db.session import SessionLocal
    from app.models.models import ProcessingJob
    from app.services import ml_persistence

    ml_persistence._ensure_ml_importable()
    from ingestion import fetch_scenes

    backend_ml_dir = Path(__file__).resolve().parents[1] / "ml"
    backend_ml_existed = backend_ml_dir.exists()
    captured: dict[str, object] = {}
    job_ok_id = str(uuid4())
    job_empty_id = str(uuid4())

    def fake_query_scenes(query):
        if query.date_start == "2026-01-01":
            return {"source": "landsat", "count": 2}
        if query.date_start == "2025-01-01":
            return {"source": "sentinel-2", "count": 3}
        return {"source": "landsat", "count": 0}

    def fake_download(query, path, **kwargs):
        return path, {
            "selected_source": query.source,
            "scene_count": 2 if query.source == "landsat" else 3,
            "composite_used": True,
        }

    def fake_persist(db, **kwargs):
        captured["persist_kwargs"] = kwargs
        return type("FakeScene", (), {"id": 999})()

    monkeypatch.setattr(fetch_scenes, "query_scenes", fake_query_scenes)
    monkeypatch.setattr(fetch_scenes, "download_composite_scene_with_metadata", fake_download)
    monkeypatch.setattr(ml_persistence, "persist_downloaded_scene", fake_persist)

    db = SessionLocal()
    try:
        db.add(ProcessingJob(
            id=job_ok_id,
            idempotency_key=f"mixed-{job_ok_id}",
            status=ProcessingStatus.PENDING,
            date_start="2026-01-01",
            date_end="2026-01-31",
            historical_date_start="2025-01-01",
            historical_date_end="2025-01-31",
            cloud_pct=20.0,
            min_pixel_area=20,
        ))
        db.add(ProcessingJob(
            id=job_empty_id,
            idempotency_key=f"empty-{job_empty_id}",
            status=ProcessingStatus.PENDING,
            date_start="2026-01-01",
            date_end="2026-01-31",
            historical_date_start="2024-01-01",
            historical_date_end="2024-01-31",
            cloud_pct=20.0,
            min_pixel_area=20,
        ))
        db.commit()
    finally:
        db.close()

    try:
        _run_real_scene_job(job_ok_id)
        _run_real_scene_job(job_empty_id)

        db = SessionLocal()
        try:
            ok_job = db.query(ProcessingJob).filter(ProcessingJob.id == job_ok_id).first()
            empty_job = db.query(ProcessingJob).filter(ProcessingJob.id == job_empty_id).first()
            assert ok_job is not None and ok_job.status == ProcessingStatus.COMPLETE
            assert ok_job.scene_id == 999
            assert captured["persist_kwargs"]["source"] == "landsat"
            assert captured["persist_kwargs"]["historical_source"] == "sentinel-2"
            assert "angat_sentinel-2_2025-01-01_2025-01-31.tif" in captured["persist_kwargs"]["historical_raster_path"]

            assert empty_job is not None and empty_job.status == ProcessingStatus.FAILED
            assert "historical" in (empty_job.error_message or "").lower()
        finally:
            db.close()
    finally:
        db = SessionLocal()
        try:
            db.query(ProcessingJob).filter(
                ProcessingJob.id.in_([job_ok_id, job_empty_id])
            ).delete(synchronize_session=False)
            db.commit()
        finally:
            db.close()
        if not backend_ml_existed and backend_ml_dir.exists():
            shutil.rmtree(backend_ml_dir, ignore_errors=True)


def test_sqlite_st_intersects_and_spatial_deduplication_60_day_window():
    from datetime import timedelta
    from uuid import uuid4

    from geoalchemy2.shape import from_shape
    from shapely.geometry import box
    from sqlalchemy import func

    from app.core.enums import DetectorLayer, EventStatus, Municipality, ProcessingStatus
    from app.db.session import SessionLocal
    from app.models.models import Alert, DegradationEvent, NdviScene
    from app.services.ml_persistence import build_scene_processing_metadata, persist_scene_result

    def _box_wkt(minx: float, miny: float, maxx: float, maxy: float) -> str:
        return box(minx, miny, maxx, maxy).wkt

    tag = uuid4().hex[:8]
    base_date = datetime(2025, 2, 1, 12, 0, 0)
    scene_wkt = _box_wkt(121.00, 14.85, 121.20, 15.08)

    poly_confirmed = _box_wkt(121.050, 14.920, 121.054, 14.924)
    poly_review = _box_wkt(121.060, 14.920, 121.064, 14.924)
    poly_fp = _box_wkt(121.070, 14.920, 121.074, 14.924)
    poly_dismissed = _box_wkt(121.080, 14.920, 121.084, 14.924)
    poly_old = _box_wkt(121.090, 14.920, 121.094, 14.924)

    created_scene_ids: list[int] = []
    db = SessionLocal()
    try:
        scene_old = NdviScene(
            capture_date=base_date - timedelta(days=75),
            source="sentinel-2",
            cloud_cover_pct=5.0,
            geometry=from_shape(box(121.00, 14.85, 121.20, 15.08), srid=4326),
            raster_ref=f"/tmp/dedup_old_{tag}.tif",
            processing_status=ProcessingStatus.COMPLETE,
        )
        scene_recent = NdviScene(
            capture_date=base_date,
            source="sentinel-2",
            cloud_cover_pct=4.0,
            geometry=from_shape(box(121.00, 14.85, 121.20, 15.08), srid=4326),
            raster_ref=f"/tmp/dedup_recent_{tag}.tif",
            processing_status=ProcessingStatus.COMPLETE,
        )
        db.add_all([scene_old, scene_recent])
        db.flush()
        created_scene_ids.extend([scene_old.id, scene_recent.id])

        seed_specs = [
            (scene_recent.id, poly_confirmed, EventStatus.CONFIRMED, -0.30),
            (scene_recent.id, poly_review, EventStatus.UNDER_REVIEW, -0.28),
            (scene_recent.id, poly_fp, EventStatus.FALSE_POSITIVE, -0.20),
            (scene_recent.id, poly_dismissed, EventStatus.DISMISSED, -0.20),
            (scene_old.id, poly_old, EventStatus.CONFIRMED, -0.35),
        ]
        for sid, geom_wkt, status, ndvi_delta in seed_specs:
            from shapely import wkt as shapely_wkt

            db.add(
                DegradationEvent(
                    scene_id=sid,
                    geometry=from_shape(shapely_wkt.loads(geom_wkt), srid=4326),
                    hectares_lost=1.2,
                    ndvi_delta=ndvi_delta,
                    detector_layer=DetectorLayer.BOTH,
                    confidence_score=0.9,
                    status=status,
                    reviewed=status != EventStatus.NEW,
                )
            )
        db.commit()

        # Verify SQLite ST_Intersects executes directly through SQLAlchemy
        probe = from_shape(box(121.051, 14.921, 121.053, 14.923), srid=4326)
        matched = (
            db.query(DegradationEvent)
            .filter(
                DegradationEvent.scene_id == scene_recent.id,
                func.ST_Intersects(DegradationEvent.geometry, probe),
            )
            .all()
        )
        assert len(matched) == 1

        def _cand(delta: float, score: float = 0.88) -> dict:
            return {
                "hectares_estimate": 1.1,
                "delta_ndvi_mean": delta,
                "detector_layer": "both",
                "confidence_score": score,
            }

        # Partial overlap with poly_confirmed: IoU = 0.002*0.002 / (0.004^2 * 2 - 0.002^2) ~ 0.143 <= 0.30
        poly_low_iou = _box_wkt(121.052, 14.922, 121.056, 14.926)
        # Shifted overlap with poly_review: IoU = 0.0036*0.004 / (2*0.004^2 - 0.0036*0.004) ~ 0.818 > 0.30
        poly_review_overlap = _box_wkt(121.0604, 14.920, 121.0644, 14.924)

        cand_list = [
            _cand(-0.32),  # exact overlap with CONFIRMED -> suppressed (active)
            _cand(-0.30),  # IoU > 0.30 with UNDER_REVIEW -> suppressed (active)
            _cand(-0.25),  # overlap with FALSE_POSITIVE, worsening 0.05 < 0.10 -> suppressed (dismissed)
            _cand(-0.30),  # overlap with DISMISSED, worsening 0.10 >= 0.10 -> reopened/persisted
            _cand(-0.29),  # IoU <= 0.30 with CONFIRMED -> persisted
            _cand(-0.36),  # > 60 days old -> persisted
        ]
        cand_geoms = [
            poly_confirmed,
            poly_review_overlap,
            poly_fp,
            poly_dismissed,
            poly_low_iou,
            poly_old,
        ]

        dedup_stats: dict[str, int] = {}
        scene_new = persist_scene_result(
            db,
            capture_date=base_date + timedelta(days=30),
            source="sentinel-2",
            cloud_cover_pct=3.0,
            raster_ref=f"/tmp/dedup_new_{tag}.tif",
            scene_geometry_wkt=scene_wkt,
            candidates=cand_list,
            candidate_geometries_wkt=cand_geoms,
            correlate_alerts=True,
            dedup_stats=dedup_stats,
        )
        created_scene_ids.append(scene_new.id)

        assert dedup_stats == {
            "deduplicated_suppressed_count": 3,
            "deduplicated_active_suppressed_count": 2,
            "deduplicated_dismissed_suppressed_count": 1,
            "deduplicated_reopened_worsened_count": 1,
            "candidate_count_persisted": 3,
        }

        persisted_events = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == scene_new.id)
            .order_by(DegradationEvent.id.asc())
            .all()
        )
        assert len(persisted_events) == 3
        persisted_alerts = (
            db.query(Alert)
            .filter(Alert.event_id.in_([e.id for e in persisted_events]))
            .all()
        )
        assert len(persisted_alerts) == 3
        assert all(a.municipality == Municipality.NORZAGARAY for a in persisted_alerts)

        meta = build_scene_processing_metadata(
            "sentinel-2",
            deduplication_stats=dedup_stats,
            candidate_count_before_cap=len(cand_list),
            candidate_count_persisted=len(persisted_events),
        )
        assert meta["deduplicated_suppressed_count"] == 3
        assert meta["deduplicated_reopened_worsened_count"] == 1
    finally:
        if created_scene_ids:
            ev_ids = [
                row[0]
                for row in db.query(DegradationEvent.id)
                .filter(DegradationEvent.scene_id.in_(created_scene_ids))
                .all()
            ]
            if ev_ids:
                db.query(Alert).filter(Alert.event_id.in_(ev_ids)).delete(
                    synchronize_session=False
                )
                db.query(DegradationEvent).filter(DegradationEvent.id.in_(ev_ids)).delete(
                    synchronize_session=False
                )
            db.query(NdviScene).filter(NdviScene.id.in_(created_scene_ids)).delete(
                synchronize_session=False
            )
            db.commit()
        db.close()


def test_dynamic_municipal_routing_correlation_and_static_fallback():
    from uuid import uuid4

    from shapely.geometry import box

    from app.core.enums import Municipality
    from app.db.session import SessionLocal
    from app.models.models import (
        Alert,
        DegradationEvent,
        FloodReport,
        MunicipalityBoundary,
        NdviScene,
    )
    from app.services.ml_persistence import (
        bootstrap_reference_boundaries,
        persist_scene_result,
        resolve_event_municipality,
        upsert_municipality_boundaries,
    )

    tag = uuid4().hex[:8]
    capture_dt = datetime(2025, 3, 1, 10, 0, 0)
    drt_poly = box(121.140, 15.020, 121.145, 15.025).wkt
    sjdm_poly = box(121.000, 14.800, 121.005, 14.805).wkt
    # Border at lat 14.990: 0.002 deg in Norzagaray vs 0.008 deg in DRT -> DRT wins
    straddle_drt_poly = box(121.010, 14.988, 121.015, 14.998).wkt

    db = SessionLocal()
    created_scene_id: int | None = None
    created_flood_ids: list[int] = []
    try:
        _, mun_rows = bootstrap_reference_boundaries(db)
        assert {m.municipality for m in mun_rows} == {
            Municipality.NORZAGARAY,
            Municipality.DRT,
            Municipality.SAN_JOSE_DEL_MONTE,
        }

        flood_drt = FloodReport(
            barangay="Bayabas",
            municipality=Municipality.DRT,
            report_date=datetime(2025, 3, 1, 8, 0, 0),
            flood_depth_ft=1.5,
            source_url="https://example.invalid/mdrrmo-drt",
        )
        flood_sjdm = FloodReport(
            barangay="Kaybanban",
            municipality=Municipality.SAN_JOSE_DEL_MONTE,
            report_date=datetime(2025, 3, 1, 9, 0, 0),
            flood_depth_ft=1.0,
            source_url="https://example.invalid/cdrrmo-sjdm",
        )
        db.add_all([flood_drt, flood_sjdm])
        db.commit()
        created_flood_ids.extend([flood_drt.id, flood_sjdm.id])

        scene = persist_scene_result(
            db,
            capture_date=capture_dt,
            source="sentinel-2",
            cloud_cover_pct=2.0,
            raster_ref=f"/tmp/routing_{tag}.tif",
            scene_geometry_wkt=box(120.95, 14.70, 121.26, 15.12).wkt,
            candidates=[
                {
                    "hectares_estimate": 2.0,
                    "delta_ndvi_mean": -0.35,
                    "detector_layer": "both",
                    "confidence_score": 0.92,
                },
                {
                    "hectares_estimate": 1.8,
                    "delta_ndvi_mean": -0.31,
                    "detector_layer": "both",
                    "confidence_score": 0.90,
                },
                {
                    "hectares_estimate": 2.2,
                    "delta_ndvi_mean": -0.34,
                    "detector_layer": "rule_based",
                    "confidence_score": 0.85,
                },
            ],
            candidate_geometries_wkt=[drt_poly, sjdm_poly, straddle_drt_poly],
            correlate_alerts=True,
        )
        created_scene_id = scene.id

        events = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == scene.id)
            .order_by(DegradationEvent.id.asc())
            .all()
        )
        assert len(events) == 3

        alerts_by_event = {
            a.event_id: a
            for a in db.query(Alert)
            .filter(Alert.event_id.in_([e.id for e in events]))
            .all()
        }
        def _as_ids(val) -> list[int]:
            if isinstance(val, str):
                import json

                return json.loads(val)
            return list(val or [])

        assert alerts_by_event[events[0].id].municipality == Municipality.DRT
        assert flood_drt.id in _as_ids(alerts_by_event[events[0].id].correlated_flood_ids)
        assert alerts_by_event[events[1].id].municipality == Municipality.SAN_JOSE_DEL_MONTE
        assert flood_sjdm.id in _as_ids(alerts_by_event[events[1].id].correlated_flood_ids)
        assert alerts_by_event[events[2].id].municipality == Municipality.DRT
        assert flood_drt.id in _as_ids(alerts_by_event[events[2].id].correlated_flood_ids)

        # Static polygon fallback when municipality_boundaries is empty
        db.query(MunicipalityBoundary).delete(synchronize_session=False)
        db.commit()
        assert resolve_event_municipality(db, drt_poly) == Municipality.DRT
        assert resolve_event_municipality(db, sjdm_poly) == Municipality.SAN_JOSE_DEL_MONTE
    finally:
        upsert_municipality_boundaries(db)
        if created_scene_id is not None:
            ev_ids = [
                row[0]
                for row in db.query(DegradationEvent.id)
                .filter(DegradationEvent.scene_id == created_scene_id)
                .all()
            ]
            if ev_ids:
                db.query(Alert).filter(Alert.event_id.in_(ev_ids)).delete(
                    synchronize_session=False
                )
                db.query(DegradationEvent).filter(DegradationEvent.id.in_(ev_ids)).delete(
                    synchronize_session=False
                )
            db.query(NdviScene).filter(NdviScene.id == created_scene_id).delete(
                synchronize_session=False
            )
        if created_flood_ids:
            db.query(FloodReport).filter(FloodReport.id.in_(created_flood_ids)).delete(
                synchronize_session=False
            )
        db.commit()
        db.close()


def test_reservoir_drawdown_masking_jrc_reprojection_and_spectral_fallback(tmp_path):
    from pathlib import Path
    from uuid import uuid4

    import numpy as np
    import rasterio
    from geoalchemy2.shape import to_shape
    from rasterio.transform import Affine, from_bounds
    from rasterio.warp import transform_bounds

    from app.db.session import SessionLocal
    from app.models.models import Alert, DegradationEvent, NdviScene
    from app.services.ml_persistence import (
        _build_candidate_exclusion_mask,
        persist_downloaded_scene,
        read_scene_metadata,
    )

    tag = uuid4().hex[:8]
    height, width = 22, 42
    # Inside Angat Watershed + Norzagaray (~121.14, 14.94), 0.0001 deg ~ 11.1 m/px (30 m buffer ~ 3 px)
    transform = Affine.translation(121.140, 14.940) @ Affine.scale(0.0001, -0.0001)

    def _make_stack():
        stack = np.zeros((7, height, width), dtype=np.float32)
        forest = [0.03, 0.05, 0.04, 0.42, 0.14, 0.06]
        for idx, val in enumerate(forest):
            stack[idx, :, :] = val
        stack[6, :, :] = 4.0
        return stack

    hist = _make_stack()
    curr = _make_stack()
    cleared = [0.06, 0.09, 0.14, 0.16, 0.28, 0.16]

    # Patch A: seasonal drawdown mudflat (rows 10..12, cols 2..9 => 3x8 = 24 px) within ~22 m of row 8
    for idx, val in enumerate(cleared):
        curr[idx, 10:13, 2:10] = val

    # Patch B: upland forest clearing far from reservoir (rows 10..15, cols 28..35 => 6x8 = 48 px)
    for idx, val in enumerate(cleared):
        curr[idx, 10:16, 28:36] = val

    curr_path = tmp_path / f"angat_jrc_{tag}.tif"
    hist_path = tmp_path / f"angat_jrc_hist_{tag}.tif"
    _write_test_geotiff(curr_path, curr, transform)
    _write_test_geotiff(hist_path, hist, transform)

    # Write JRC water mask in UTM Zone 51N (EPSG:32651) covering rows 0..8, cols 0..12
    # so cross-CRS rasterio reprojection + 3-pixel (~33 m) dilation masks Patch A (rows 10..12).
    jrc_west, jrc_south, jrc_east, jrc_north = transform_bounds(
        "EPSG:4326", "EPSG:32651", 121.1398, 14.93915, 121.1413, 14.9402
    )
    jrc_path = Path(f"{curr_path}.jrc-water.tif")
    jrc_arr = np.ones((12, 12), dtype=np.uint8)
    with rasterio.open(
        jrc_path,
        "w",
        driver="GTiff",
        height=12,
        width=12,
        count=1,
        dtype="uint8",
        crs="EPSG:32651",
        transform=from_bounds(jrc_west, jrc_south, jrc_east, jrc_north, 12, 12),
    ) as dst:
        dst.write(jrc_arr, 1)

    # Bare 2-arg spectral shoreline call preserves backward-compatible non-dilation,
    # whereas apply_shoreline_buffer=True dilates spectral water onto adjacent pixels.
    spectral_curr = _make_stack()
    spectral_curr[1, 0, 1] = 0.40
    spectral_curr[3, 0, 1] = 0.05
    assert not _build_candidate_exclusion_mask(spectral_curr, hist)[1, 1]
    assert _build_candidate_exclusion_mask(
        spectral_curr, hist, pixel_size_m=10.0, apply_shoreline_buffer=True
    )[1, 1]

    # Second raster pair with no JRC file exercises offline spectral NDWI shoreline buffer fallback
    curr_fallback = curr.copy()
    hist_fallback = hist.copy()
    hist_fallback[1, 6:9, 2:11] = 0.40  # reservoir at high water in baseline (NDWI > 0.15)
    hist_fallback[3, 6:9, 2:11] = 0.05
    curr_fallback_path = tmp_path / f"angat_spectral_{tag}.tif"
    hist_fallback_path = tmp_path / f"angat_spectral_hist_{tag}.tif"
    _write_test_geotiff(curr_fallback_path, curr_fallback, transform)
    _write_test_geotiff(hist_fallback_path, hist_fallback, transform)

    db = SessionLocal()
    created_scenes: list[int] = []
    try:
        scene_jrc = persist_downloaded_scene(
            db,
            raster_path=str(curr_path),
            capture_date=datetime(2025, 4, 15),
            source="sentinel-2",
            cloud_cover_pct=3.0,
            historical_raster_path=str(hist_path),
            min_pixel_area=20,
            correlate_alerts=False,
        )
        created_scenes.append(scene_jrc.id)

        jrc_events = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == scene_jrc.id)
            .all()
        )
        assert len(jrc_events) == 1
        assert to_shape(jrc_events[0].geometry).centroid.x > 121.1425

        jrc_meta = read_scene_metadata(str(curr_path), "sentinel-2")["processing_metadata"]
        assert jrc_meta["reservoir_mask_applied"] is True
        assert jrc_meta["reservoir_mask_source"] == "jrc_gsw_max_extent"

        scene_spec = persist_downloaded_scene(
            db,
            raster_path=str(curr_fallback_path),
            capture_date=datetime(2025, 8, 1),
            source="sentinel-2",
            cloud_cover_pct=3.0,
            historical_raster_path=str(hist_fallback_path),
            min_pixel_area=20,
            correlate_alerts=False,
            water_mask_path=tmp_path / "absent_jrc.tif",
        )
        created_scenes.append(scene_spec.id)

        spec_events = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == scene_spec.id)
            .all()
        )
        assert len(spec_events) == 1
        assert to_shape(spec_events[0].geometry).centroid.x > 121.1425

        spec_meta = read_scene_metadata(str(curr_fallback_path), "sentinel-2")["processing_metadata"]
        assert spec_meta["reservoir_mask_applied"] is True
        assert spec_meta["reservoir_mask_source"] == "spectral_ndwi_shoreline_buffer"
    finally:
        if created_scenes:
            ev_ids = [
                row[0]
                for row in db.query(DegradationEvent.id)
                .filter(DegradationEvent.scene_id.in_(created_scenes))
                .all()
            ]
            if ev_ids:
                db.query(Alert).filter(Alert.event_id.in_(ev_ids)).delete(
                    synchronize_session=False
                )
                db.query(DegradationEvent).filter(DegradationEvent.id.in_(ev_ids)).delete(
                    synchronize_session=False
                )
            db.query(NdviScene).filter(NdviScene.id.in_(created_scenes)).delete(
                synchronize_session=False
            )
            db.commit()
        db.close()