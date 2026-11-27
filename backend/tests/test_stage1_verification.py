"""Focused Stage 1 end-to-end verification tests for backend & ML integration."""
from __future__ import annotations

import shutil
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape, to_shape
from rasterio.transform import Affine, from_bounds
from rasterio.warp import transform_bounds
from shapely.geometry import box

from app.api.routers.scenes import _run_real_scene_job
from app.core.enums import (
    DetectorLayer,
    EventStatus,
    Municipality,
    ProcessingStatus,
)
from app.db.session import SessionLocal
from app.main import app
from app.models.models import (
    Alert,
    DegradationEvent,
    MunicipalityBoundary,
    NdviScene,
    ProcessingJob,
)
from app.services import ml_persistence
from app.services.ml_persistence import (
    _build_candidate_exclusion_mask,
    _ensure_ml_importable,
    bootstrap_reference_boundaries,
    persist_downloaded_scene,
    persist_scene_result,
    read_scene_metadata,
    resolve_event_municipality,
    upsert_municipality_boundaries,
)

client = TestClient(app)

_FOREST_REFLECTANCE = (0.03, 0.05, 0.04, 0.42, 0.14, 0.06)
_CLEARED_REFLECTANCE = (0.06, 0.09, 0.14, 0.16, 0.28, 0.16)
_BACKEND_DIR = Path(__file__).resolve().parents[1]


def _login_headers(email: str, password: str = "Tanaw@2026!") -> dict[str, str]:
    resp = client.post("/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, f"Login failed for {email}: {resp.text}"
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def _make_7band_stack(
    height: int,
    width: int,
    *,
    qa_default: float,
) -> np.ndarray:
    stack = np.zeros((7, height, width), dtype=np.float32)
    for idx, val in enumerate(_FOREST_REFLECTANCE):
        stack[idx, :, :] = val
    stack[6, :, :] = qa_default
    return stack


def _paint_clearing(
    stack: np.ndarray,
    rows: slice,
    cols: slice,
    *,
    qa_value: float | None = None,
) -> None:
    for idx, val in enumerate(_CLEARED_REFLECTANCE):
        stack[idx, rows, cols] = val
    if qa_value is not None:
        stack[6, rows, cols] = qa_value


def _write_geotiff(
    path: Path,
    data: np.ndarray,
    transform: Affine,
    *,
    crs: str = "EPSG:4326",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=str(data.dtype),
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(data)


def _cleanup_scene_rows(db, scene_ids: list[int], job_ids: list[str] = ()) -> None:
    if job_ids:
        db.query(ProcessingJob).filter(ProcessingJob.id.in_(job_ids)).delete(
            synchronize_session=False
        )
    if scene_ids:
        ev_ids = [
            row[0]
            for row in db.query(DegradationEvent.id)
            .filter(DegradationEvent.scene_id.in_(scene_ids))
            .all()
        ]
        if ev_ids:
            db.query(Alert).filter(Alert.event_id.in_(ev_ids)).delete(
                synchronize_session=False
            )
            db.query(DegradationEvent).filter(DegradationEvent.id.in_(ev_ids)).delete(
                synchronize_session=False
            )
        db.query(NdviScene).filter(NdviScene.id.in_(scene_ids)).delete(
            synchronize_session=False
        )
    db.commit()


def test_real_scene_job_mixed_sentinel2_baseline_landsat_current_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mixed S2 baseline + Landsat current runs end-to-end with QA decoding and warnings."""
    _ensure_ml_importable()
    from ingestion import fetch_scenes

    backend_ml_dir = _BACKEND_DIR / "ml"
    backend_ml_existed = backend_ml_dir.exists()
    written_paths: list[Path] = []
    job_id = str(uuid4())
    created_scene_id: int | None = None

    # Raster inside Angat Watershed (Norzagaray sector), 0.0001 deg (~11.1 m/px)
    height, width = 20, 60
    transform = Affine.translation(121.140, 14.940) @ Affine.scale(0.0001, -0.0001)

    hist_s2 = _make_7band_stack(height, width, qa_default=4.0)  # S2 SCL=4 (Vegetation, valid)
    curr_ls = _make_7band_stack(height, width, qa_default=0.0)  # Landsat QA_PIXEL=0 (Clear, valid)

    # Patch 1 (cols 4..10): cleared values, but S2 baseline has SCL=9 (cloud) -> MUST be masked
    _paint_clearing(curr_ls, slice(4, 10), slice(4, 10), qa_value=0.0)
    hist_s2[6, 4:10, 4:10] = 9.0

    # Patch 2 (cols 22..28): cleared values, but Landsat QA_PIXEL=4 (bit 2 Cirrus!) -> MUST be masked
    # Note: 4 is valid Vegetation in S2 SCL, proving Landsat QA decoding is sensor-specific.
    _paint_clearing(curr_ls, slice(4, 10), slice(22, 28), qa_value=4.0)

    # Patch 3 (cols 42..49, 6x7=42 px): genuine clearing, S2 SCL=4 & Landsat QA_PIXEL=0 -> DETECTED
    _paint_clearing(curr_ls, slice(4, 10), slice(42, 49), qa_value=0.0)

    def fake_query_scenes(query):
        if query.date_start == "2026-02-01":
            return {"source": "landsat", "count": 2}
        return {"source": "sentinel-2", "count": 4}

    def fake_download(query, path, **kwargs):
        dest = Path(path)
        written_paths.append(dest)
        if query.source == "landsat":
            _write_geotiff(dest, curr_ls, transform)
            return dest, {"selected_source": "landsat", "scene_count": 2, "composite_used": True}
        _write_geotiff(dest, hist_s2, transform)
        return dest, {"selected_source": "sentinel-2", "scene_count": 4, "composite_used": True}

    def fake_jrc_unavailable(*args, **kwargs):
        raise RuntimeError("JRC offline during test")

    monkeypatch.setattr(fetch_scenes, "query_scenes", fake_query_scenes)
    monkeypatch.setattr(fetch_scenes, "download_composite_scene_with_metadata", fake_download)
    monkeypatch.setattr(fetch_scenes, "fetch_jrc_max_extent_mask", fake_jrc_unavailable)
    monkeypatch.setattr(
        ml_persistence,
        "_resolve_water_mask_path",
        lambda *, raster=None, water_mask_path=None: None,
    )

    db = SessionLocal()
    try:
        db.add(
            ProcessingJob(
                id=job_id,
                idempotency_key=f"stage1-mixed-{job_id}",
                status=ProcessingStatus.PENDING,
                date_start="2026-02-01",
                date_end="2026-02-28",
                historical_date_start="2025-02-01",
                historical_date_end="2025-02-28",
                cloud_pct=20.0,
                min_pixel_area=20,
            )
        )
        db.commit()
    finally:
        db.close()

    try:
        _run_real_scene_job(job_id)

        db = SessionLocal()
        try:
            job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
            assert job is not None
            assert job.status == ProcessingStatus.COMPLETE, f"Unexpected error: {job.error_message}"
            assert job.scene_id is not None
            created_scene_id = job.scene_id

            events = (
                db.query(DegradationEvent)
                .filter(DegradationEvent.scene_id == created_scene_id)
                .all()
            )
            # Only Patch 3 (cols 42..49 => lon >= 121.1442) survives sensor-specific QA masking
            assert len(events) == 1
            centroid_lon = to_shape(events[0].geometry).centroid.x
            assert centroid_lon > 121.1440
        finally:
            db.close()

        headers = _login_headers("denr@tanaw.gov.ph")
        job_resp = client.get(f"/scenes/processing-jobs/{job_id}", headers=headers)
        assert job_resp.status_code == 200
        job_json = job_resp.json()
        assert job_json["status"] == "complete"
        assert job_json["fallback_used"] is True
        assert any("cross-sensor" in w.lower() for w in job_json["quality_warnings"])

        scenes_resp = client.get("/scenes", headers=headers)
        assert scenes_resp.status_code == 200
        matched = [s for s in scenes_resp.json() if s["id"] == created_scene_id]
        assert len(matched) == 1
        s_json = matched[0]
        assert s_json["source"] == "landsat"
        assert s_json["fallback_used"] is True
        assert any("cross-sensor" in w.lower() for w in s_json["quality_warnings"])
        proc_meta = s_json["processing_metadata"]
        assert proc_meta["historical_source"] == "sentinel-2"
        assert proc_meta["cross_sensor_comparison"] is True
        assert "cross_sensor_comparison" in proc_meta["fallback_reasons"]
        assert proc_meta["reservoir_mask_applied"] is True
        assert proc_meta["reservoir_mask_source"] == "spectral_ndwi_shoreline_buffer"
    finally:
        db = SessionLocal()
        try:
            _cleanup_scene_rows(
                db,
                [created_scene_id] if created_scene_id is not None else [],
                [job_id],
            )
        finally:
            db.close()
        for p in written_paths:
            for sidecar in p.parent.glob(f"{p.name}*"):
                sidecar.unlink(missing_ok=True)
        if not backend_ml_existed and backend_ml_dir.exists():
            shutil.rmtree(backend_ml_dir, ignore_errors=True)


def test_spatial_deduplication_active_dismissed_and_reopen_thresholds(tmp_path: Path) -> None:
    """Verify 60-day IoU>0.30 dedup suppresses active/unchanged FP & opens worsened clearings."""
    tag = uuid4().hex[:8]
    base_date = datetime(2025, 6, 1, 12, 0, 0)
    scene_wkt = box(121.00, 14.85, 121.20, 15.08).wkt

    poly_confirmed = box(121.040, 14.920, 121.044, 14.924).wkt
    poly_review = box(121.050, 14.920, 121.054, 14.924).wkt
    poly_fp_unchanged = box(121.060, 14.920, 121.064, 14.924).wkt
    poly_dismissed_unchanged = box(121.070, 14.920, 121.074, 14.924).wkt
    poly_fp_worsened = box(121.080, 14.920, 121.084, 14.924).wkt
    poly_dismissed_exact = box(121.090, 14.920, 121.094, 14.924).wkt
    poly_stale = box(121.100, 14.920, 121.104, 14.924).wkt

    db = SessionLocal()
    created_scene_ids: list[int] = []
    try:
        scene_prior = NdviScene(
            capture_date=base_date - timedelta(days=20),
            source="sentinel-2",
            cloud_cover_pct=3.0,
            geometry=from_shape(box(121.00, 14.85, 121.20, 15.08), srid=4326),
            raster_ref=f"/tmp/stage1_dedup_prior_{tag}.tif",
            processing_status=ProcessingStatus.COMPLETE,
        )
        scene_stale = NdviScene(
            capture_date=base_date - timedelta(days=61),
            source="sentinel-2",
            cloud_cover_pct=3.0,
            geometry=from_shape(box(121.00, 14.85, 121.20, 15.08), srid=4326),
            raster_ref=f"/tmp/stage1_dedup_stale_{tag}.tif",
            processing_status=ProcessingStatus.COMPLETE,
        )
        db.add_all([scene_prior, scene_stale])
        db.flush()
        created_scene_ids.extend([scene_prior.id, scene_stale.id])

        from shapely import wkt as shapely_wkt

        prior_specs = [
            (scene_prior.id, poly_confirmed, EventStatus.CONFIRMED, -0.32),
            (scene_prior.id, poly_review, EventStatus.UNDER_REVIEW, -0.28),
            (scene_prior.id, poly_fp_unchanged, EventStatus.FALSE_POSITIVE, -0.20),
            (scene_prior.id, poly_dismissed_unchanged, EventStatus.DISMISSED, -0.20),
            (scene_prior.id, poly_fp_worsened, EventStatus.FALSE_POSITIVE, -0.20),
            (scene_prior.id, poly_dismissed_exact, EventStatus.DISMISSED, -0.20),
            (scene_stale.id, poly_stale, EventStatus.CONFIRMED, -0.35),
        ]
        for sid, gwkt, st, delta in prior_specs:
            db.add(
                DegradationEvent(
                    scene_id=sid,
                    geometry=from_shape(shapely_wkt.loads(gwkt), srid=4326),
                    hectares_lost=1.5,
                    ndvi_delta=delta,
                    detector_layer=DetectorLayer.BOTH,
                    confidence_score=0.90,
                    status=st,
                    reviewed=True,
                )
            )
        db.commit()

        def _cand(delta: float) -> dict:
            return {
                "hectares_estimate": 1.4,
                "delta_ndvi_mean": delta,
                "detector_layer": "both",
                "confidence_score": 0.91,
            }

        # IoU with poly_confirmed = 0.002^2 / (2*0.004^2 - 0.002^2) = 0.143 <= 0.30 -> persisted
        poly_low_iou = box(121.042, 14.922, 121.046, 14.926).wkt
        # IoU with poly_review = 0.003*0.004 / (2*0.004^2 - 0.003*0.004) = 0.60 > 0.30 -> suppressed
        poly_high_iou_review = box(121.051, 14.920, 121.055, 14.924).wkt

        candidates = [
            _cand(-0.33),  # overlaps CONFIRMED -> suppressed (active)
            _cand(-0.31),  # overlaps UNDER_REVIEW with IoU 0.60 -> suppressed (active)
            _cand(-0.29),  # overlaps FALSE_POSITIVE, delta worsened by 0.09 < 0.10 -> suppressed
            _cand(-0.25),  # overlaps DISMISSED, delta worsened by 0.05 < 0.10 -> suppressed
            _cand(-0.36),  # overlaps FALSE_POSITIVE, delta worsened by 0.16 >= 0.10 -> allowed
            _cand(-0.30),  # overlaps DISMISSED, exact worsening 0.10 >= 0.10 -> allowed
            _cand(-0.30),  # overlaps CONFIRMED with IoU <= 0.30 -> allowed
            _cand(-0.40),  # overlaps CONFIRMED > 60 days old (61 days) -> allowed
        ]
        geoms = [
            poly_confirmed,
            poly_high_iou_review,
            poly_fp_unchanged,
            poly_dismissed_unchanged,
            poly_fp_worsened,
            poly_dismissed_exact,
            poly_low_iou,
            poly_stale,
        ]

        dedup_stats: dict[str, int] = {}
        new_scene = persist_scene_result(
            db,
            capture_date=base_date,
            source="sentinel-2",
            cloud_cover_pct=2.0,
            raster_ref=f"/tmp/stage1_dedup_new_{tag}.tif",
            scene_geometry_wkt=scene_wkt,
            candidates=candidates,
            candidate_geometries_wkt=geoms,
            correlate_alerts=True,
            dedup_stats=dedup_stats,
        )
        created_scene_ids.append(new_scene.id)

        assert dedup_stats == {
            "deduplicated_suppressed_count": 4,
            "deduplicated_active_suppressed_count": 2,
            "deduplicated_dismissed_suppressed_count": 2,
            "deduplicated_reopened_worsened_count": 2,
            "candidate_count_persisted": 4,
        }

        persisted_events = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == new_scene.id)
            .order_by(DegradationEvent.id.asc())
            .all()
        )
        assert len(persisted_events) == 4
        persisted_alerts = (
            db.query(Alert)
            .filter(Alert.event_id.in_([e.id for e in persisted_events]))
            .all()
        )
        assert len(persisted_alerts) == 4
        # Confirm no duplicate alerts leaked onto prior scene events
        prior_event_ids = [
            row[0]
            for row in db.query(DegradationEvent.id)
            .filter(DegradationEvent.scene_id.in_([scene_prior.id, scene_stale.id]))
            .all()
        ]
        assert db.query(Alert).filter(Alert.event_id.in_(prior_event_ids)).count() == 0

        # End-to-end sequential persist_downloaded_scene deduplication with real GeoTIFFs
        transform = Affine.translation(121.135, 14.945) @ Affine.scale(0.0001, -0.0001)
        hist = _make_7band_stack(20, 20, qa_default=4.0)
        curr = _make_7band_stack(20, 20, qa_default=4.0)
        _paint_clearing(curr, slice(4, 10), slice(4, 10))
        hist_p = tmp_path / f"hist_{tag}.tif"
        curr_p1 = tmp_path / f"curr1_{tag}.tif"
        curr_p2 = tmp_path / f"curr2_{tag}.tif"
        _write_geotiff(hist_p, hist, transform)
        _write_geotiff(curr_p1, curr, transform)
        _write_geotiff(curr_p2, curr, transform)

        s1 = persist_downloaded_scene(
            db,
            raster_path=str(curr_p1),
            capture_date=datetime(2025, 7, 1),
            source="sentinel-2",
            cloud_cover_pct=1.0,
            historical_raster_path=str(hist_p),
            min_pixel_area=20,
            correlate_alerts=True,
        )
        created_scene_ids.append(s1.id)
        assert db.query(DegradationEvent).filter(DegradationEvent.scene_id == s1.id).count() == 1

        s2 = persist_downloaded_scene(
            db,
            raster_path=str(curr_p2),
            capture_date=datetime(2025, 7, 20),
            source="sentinel-2",
            cloud_cover_pct=1.0,
            historical_raster_path=str(hist_p),
            min_pixel_area=20,
            correlate_alerts=True,
        )
        created_scene_ids.append(s2.id)
        assert db.query(DegradationEvent).filter(DegradationEvent.scene_id == s2.id).count() == 0
        s2_meta = read_scene_metadata(str(curr_p2), "sentinel-2")["processing_metadata"]
        assert s2_meta["deduplicated_suppressed_count"] == 1
        assert s2_meta["candidate_count_persisted"] == 0
    finally:
        _cleanup_scene_rows(db, created_scene_ids)
        db.close()


def test_dynamic_municipal_routing_and_norzagaray_scoping(tmp_path: Path) -> None:
    """Verify DRT/SJDM clearing routing, MDRRMO Norzagaray exclusion, and empty-table fallback."""
    tag = uuid4().hex[:8]
    capture_dt = datetime(2025, 5, 10, 10, 0, 0)

    def _run_raster_for_zone(
        db,
        name: str,
        west: float,
        north: float,
    ) -> tuple[int, int, Municipality]:
        hist = _make_7band_stack(20, 20, qa_default=4.0)
        curr = _make_7band_stack(20, 20, qa_default=4.0)
        _paint_clearing(curr, slice(5, 12), slice(5, 12))
        transform = Affine.translation(west, north) @ Affine.scale(0.00015, -0.00015)
        h_path = tmp_path / f"{name}_{tag}_hist.tif"
        c_path = tmp_path / f"{name}_{tag}_curr.tif"
        _write_geotiff(h_path, hist, transform)
        _write_geotiff(c_path, curr, transform)

        scene = persist_downloaded_scene(
            db,
            raster_path=str(c_path),
            capture_date=capture_dt,
            source="sentinel-2",
            cloud_cover_pct=2.0,
            historical_raster_path=str(h_path),
            min_pixel_area=20,
            correlate_alerts=True,
        )
        events = db.query(DegradationEvent).filter(DegradationEvent.scene_id == scene.id).all()
        assert len(events) == 1
        alert = db.query(Alert).filter(Alert.event_id == events[0].id).first()
        assert alert is not None
        return scene.id, events[0].id, alert.municipality

    db = SessionLocal()
    created_scene_ids: list[int] = []
    try:
        bootstrap_reference_boundaries(db)

        # All 3 centroids are inside BOTH ANGAT_WATERSHED_COORDINATES and their LGU polygon
        s_drt, ev_drt_id, mun_drt = _run_raster_for_zone(db, "drt", 121.137, 15.046)
        s_sjdm, ev_sjdm_id, mun_sjdm = _run_raster_for_zone(db, "sjdm", 121.059, 14.859)
        s_norz, ev_norz_id, mun_norz = _run_raster_for_zone(db, "norz", 121.140, 14.940)
        created_scene_ids.extend([s_drt, s_sjdm, s_norz])

        assert mun_drt == Municipality.DRT
        assert mun_sjdm == Municipality.SAN_JOSE_DEL_MONTE
        assert mun_norz == Municipality.NORZAGARAY

        # API RBAC scoping check: MDRRMO Norzagaray sees Norzagaray event and excludes DRT/SJDM
        pdrrmo_hdrs = _login_headers("pdrrmo@tanaw.gov.ph")
        norz_hdrs = _login_headers("drrmo.norzagaray@tanaw.gov.ph")
        drt_hdrs = _login_headers("drrmo.drt@tanaw.gov.ph")
        sjdm_hdrs = _login_headers("drrmo.sjdm@tanaw.gov.ph")

        pdrrmo_ids = {item["id"] for item in client.get("/events", headers=pdrrmo_hdrs).json()}
        assert {ev_drt_id, ev_sjdm_id, ev_norz_id}.issubset(pdrrmo_ids)

        norz_ids = {item["id"] for item in client.get("/events", headers=norz_hdrs).json()}
        assert ev_norz_id in norz_ids
        assert ev_drt_id not in norz_ids
        assert ev_sjdm_id not in norz_ids

        # Direct detail access to DRT / SJDM events is blocked (404) for Norzagaray MDRRMO
        assert client.get(f"/events/{ev_drt_id}", headers=norz_hdrs).status_code == 404
        assert client.get(f"/events/{ev_sjdm_id}", headers=norz_hdrs).status_code == 404
        assert client.get(f"/events/{ev_norz_id}", headers=norz_hdrs).status_code == 200

        # Dashboard map pins are similarly scoped
        norz_map_ids = {p["event_id"] for p in client.get("/dashboard/map", headers=norz_hdrs).json()}
        assert ev_norz_id in norz_map_ids
        assert ev_drt_id not in norz_map_ids
        assert ev_sjdm_id not in norz_map_ids

        # DRT and SJDM MDRRMO/CDRRMO accounts see their own events only
        drt_ids = {item["id"] for item in client.get("/events", headers=drt_hdrs).json()}
        assert ev_drt_id in drt_ids and ev_sjdm_id not in drt_ids and ev_norz_id not in drt_ids
        sjdm_ids = {item["id"] for item in client.get("/events", headers=sjdm_hdrs).json()}
        assert ev_sjdm_id in sjdm_ids and ev_drt_id not in sjdm_ids and ev_norz_id not in sjdm_ids

        # Graceful fallback when municipality_boundaries table is empty
        db.query(MunicipalityBoundary).delete(synchronize_session=False)
        db.commit()

        drt_wkt = box(121.138, 15.042, 121.142, 15.046).wkt
        sjdm_wkt = box(121.059, 14.856, 121.062, 14.859).wkt
        outside_wkt = box(122.000, 16.000, 122.010, 16.010).wkt
        assert resolve_event_municipality(db, drt_wkt) == Municipality.DRT
        assert resolve_event_municipality(db, sjdm_wkt) == Municipality.SAN_JOSE_DEL_MONTE
        assert resolve_event_municipality(db, outside_wkt) == Municipality.NORZAGARAY
        assert resolve_event_municipality(db, "NOT A VALID WKT") == Municipality.NORZAGARAY

        fallback_scene = persist_scene_result(
            db,
            capture_date=capture_dt + timedelta(days=5),
            source="sentinel-2",
            cloud_cover_pct=1.0,
            raster_ref=f"/tmp/stage1_empty_bounds_{tag}.tif",
            scene_geometry_wkt=box(120.95, 14.70, 121.26, 15.12).wkt,
            candidates=[
                {
                    "hectares_estimate": 1.2,
                    "delta_ndvi_mean": -0.35,
                    "detector_layer": "both",
                    "confidence_score": 0.90,
                },
                {
                    "hectares_estimate": 1.1,
                    "delta_ndvi_mean": -0.32,
                    "detector_layer": "both",
                    "confidence_score": 0.89,
                },
            ],
            candidate_geometries_wkt=[drt_wkt, sjdm_wkt],
            correlate_alerts=True,
        )
        created_scene_ids.append(fallback_scene.id)
        fb_events = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == fallback_scene.id)
            .order_by(DegradationEvent.id.asc())
            .all()
        )
        fb_alerts = {
            a.event_id: a
            for a in db.query(Alert).filter(Alert.event_id.in_([e.id for e in fb_events])).all()
        }
        assert fb_alerts[fb_events[0].id].municipality == Municipality.DRT
        assert fb_alerts[fb_events[1].id].municipality == Municipality.SAN_JOSE_DEL_MONTE
    finally:
        upsert_municipality_boundaries(db)
        _cleanup_scene_rows(db, created_scene_ids)
        db.close()


def test_reservoir_jrc_shoreline_buffer_suppresses_mudflat_and_fallback_works(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify JRC max_extent + ~30m buffer suppresses drawdown mudflats and handles missing JRC."""
    tag = uuid4().hex[:8]
    height, width = 22, 42
    # Inside Angat Watershed (Norzagaray), 0.0001 deg ~ 11.1 m/px -> 30 m buffer = 3 px
    transform = Affine.translation(121.140, 14.940) @ Affine.scale(0.0001, -0.0001)

    hist = _make_7band_stack(height, width, qa_default=4.0)
    curr = _make_7band_stack(height, width, qa_default=4.0)

    # Mudflat false positive near reservoir margin (rows 10..12, cols 2..9 => 24 px, <= 22 m from water)
    _paint_clearing(curr, slice(10, 13), slice(2, 10))
    # Upland forest clearing far from reservoir (rows 10..16, cols 28..36 => 48 px, > 150 m away)
    _paint_clearing(curr, slice(10, 17), slice(28, 36))

    curr_jrc_path = tmp_path / f"jrc_curr_{tag}.tif"
    hist_path = tmp_path / f"jrc_hist_{tag}.tif"
    _write_geotiff(curr_jrc_path, curr, transform)
    _write_geotiff(hist_path, hist, transform)

    # JRC max_extent mask in UTM Zone 51N covering rows 0..8, cols 0..12
    jrc_west, jrc_south, jrc_east, jrc_north = transform_bounds(
        "EPSG:4326", "EPSG:32651", 121.1398, 14.93915, 121.1413, 14.9402
    )
    jrc_mask_path = tmp_path / f"angat_jrc_{tag}.tif"
    _write_geotiff(
        jrc_mask_path,
        np.ones((1, 12, 12), dtype=np.uint8),
        from_bounds(jrc_west, jrc_south, jrc_east, jrc_north, 12, 12),
        crs="EPSG:32651",
    )

    # Verify ~30 m buffer adapts to 10 m Sentinel-2 (3 px) vs 30 m Landsat (1 px)
    jrc_same_grid = tmp_path / f"jrc_same_grid_{tag}.tif"
    jrc_arr = np.zeros((1, 10, 10), dtype=np.uint8)
    jrc_arr[0, 1, 1] = 1
    _write_geotiff(
        jrc_same_grid,
        jrc_arr,
        Affine.translation(121.140, 14.940) @ Affine.scale(0.0001, -0.0001),
    )
    probe_stack = _make_7band_stack(10, 10, qa_default=4.0)[:6]
    excl_10m = _build_candidate_exclusion_mask(
        probe_stack, probe_stack, water_mask_path=jrc_same_grid, pixel_size_m=10.0
    )
    assert excl_10m[4, 4] and not excl_10m[5, 5]  # radius 3 px at 10 m
    excl_30m = _build_candidate_exclusion_mask(
        probe_stack, probe_stack, water_mask_path=jrc_same_grid, pixel_size_m=30.0
    )
    assert excl_30m[2, 2] and not excl_30m[3, 3]  # radius 1 px at 30 m

    # Ensure uncached default JRC path does not accidentally satisfy fallback check
    monkeypatch.setattr(
        ml_persistence,
        "_resolve_water_mask_path",
        lambda *, raster=None, water_mask_path=None: (
            Path(water_mask_path)
            if water_mask_path is not None and Path(water_mask_path).is_file()
            else None
        ),
    )

    db = SessionLocal()
    created_scene_ids: list[int] = []
    try:
        # 1. With JRC max_extent mask: mudflat clearing suppressed, upland clearing preserved
        scene_jrc = persist_downloaded_scene(
            db,
            raster_path=str(curr_jrc_path),
            capture_date=datetime(2025, 8, 10),
            source="sentinel-2",
            cloud_cover_pct=2.0,
            historical_raster_path=str(hist_path),
            min_pixel_area=20,
            correlate_alerts=True,
            water_mask_path=jrc_mask_path,
        )
        created_scene_ids.append(scene_jrc.id)

        jrc_events = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == scene_jrc.id)
            .all()
        )
        assert len(jrc_events) == 1
        assert to_shape(jrc_events[0].geometry).centroid.x > 121.1425
        assert db.query(Alert).filter(Alert.event_id == jrc_events[0].id).count() == 1

        jrc_meta = read_scene_metadata(str(curr_jrc_path), "sentinel-2")["processing_metadata"]
        assert jrc_meta["reservoir_mask_applied"] is True
        assert jrc_meta["reservoir_mask_source"] == "jrc_gsw_max_extent"

        # 2. Without JRC file (unavailable): spectral NDWI shoreline buffer suppresses mudflat too
        hist_spec = hist.copy()
        hist_spec[1, 6:9, 2:11] = 0.40  # high NDWI > 0.15 in baseline reservoir
        hist_spec[3, 6:9, 2:11] = 0.05
        curr_spec_path = tmp_path / f"spec_curr_{tag}.tif"
        hist_spec_path = tmp_path / f"spec_hist_{tag}.tif"
        _write_geotiff(curr_spec_path, curr, transform)
        _write_geotiff(hist_spec_path, hist_spec, transform)

        scene_spec = persist_downloaded_scene(
            db,
            raster_path=str(curr_spec_path),
            capture_date=datetime(2025, 11, 10),
            source="sentinel-2",
            cloud_cover_pct=2.0,
            historical_raster_path=str(hist_spec_path),
            min_pixel_area=20,
            correlate_alerts=True,
            water_mask_path=tmp_path / "does_not_exist.tif",
        )
        created_scene_ids.append(scene_spec.id)

        spec_events = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == scene_spec.id)
            .all()
        )
        assert len(spec_events) == 1
        assert to_shape(spec_events[0].geometry).centroid.x > 121.1425

        spec_meta = read_scene_metadata(str(curr_spec_path), "sentinel-2")["processing_metadata"]
        assert spec_meta["reservoir_mask_applied"] is True
        assert spec_meta["reservoir_mask_source"] == "spectral_ndwi_shoreline_buffer"
        assert spec_meta["deduplicated_suppressed_count"] == 0
    finally:
        _cleanup_scene_rows(db, created_scene_ids)
        db.close()
