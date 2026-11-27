"""Stage 3 end-to-end verification tests.

Covers:
1. 19-feature snapshot persistence via ``persist_downloaded_scene``, ``EventDetail`` exposure,
   active-learning CSV export (``export_verified_feedback``), and ``ml/export_verified_feedback.py``.
2. Cloud-blindness telemetry (``compute_usable_coverage_pct``, ``low_usable_coverage``,
   ``quality_warnings``, non-conflation with ``fallback_used``, and ``GET /scenes`` surfacing).
3. Outbound webhook payload construction (Discord, Slack, Generic JSON) and scheduled worker/job
   dispatch gating + timeout/HTTP-500 resilience.
"""
from __future__ import annotations

import json
import logging
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import numpy as np
import pandas as pd
import pytest
import rasterio
from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
from rasterio.transform import Affine
from shapely.geometry import box
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app import worker as worker_module
from app.core.enums import DetectorLayer, EventStatus, ProcessingStatus
from app.db import session as db_session
from app.db.base import Base
from app.db.session import SessionLocal, setup_sqlite_spatial
from app.main import app
from app.models.models import Alert, DegradationEvent, NdviScene, ProcessingJob
from app.services import ml_persistence, scene_jobs
from app.services.feedback_export import export_verified_feedback
from app.services.ml_persistence import (
    _ensure_ml_importable,
    bootstrap_reference_boundaries,
    persist_downloaded_scene,
    read_scene_metadata,
)
from app.services.notification_dispatcher import (
    build_webhook_payload,
    detect_webhook_format,
)


_FOREST_REFLECTANCE = (0.03, 0.05, 0.04, 0.42, 0.14, 0.06)
_CLEARED_REFLECTANCE = (0.06, 0.09, 0.14, 0.16, 0.28, 0.16)


def _create_isolated_session_factory(db_path: Path) -> tuple[Any, sessionmaker]:
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    event.listen(engine, "connect", setup_sqlite_spatial)
    Base.metadata.create_all(bind=engine)
    return engine, sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _make_7band_stack(height: int, width: int, *, qa_default: float) -> np.ndarray:
    stack = np.zeros((7, height, width), dtype=np.float32)
    for idx, val in enumerate(_FOREST_REFLECTANCE):
        stack[idx, :, :] = val
    stack[6, :, :] = qa_default
    return stack


def _paint_clearing(stack: np.ndarray, rows: slice, cols: slice) -> None:
    for idx, val in enumerate(_CLEARED_REFLECTANCE):
        stack[idx, rows, cols] = val


def _write_geotiff(path: Path, data: np.ndarray, transform: Affine) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=str(data.dtype),
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(data)


def _cleanup_scene_rows(db: Any, scene_ids: list[int]) -> None:
    if not scene_ids:
        return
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


def _sample_snapshot(
    feature_columns: list[str],
    *,
    imagery_mode: str = "sentinel2_median_composite",
    fallback_used: bool = False,
    rf_probability: float | None = 0.91,
    delta_ndvi: float = -0.58,
) -> dict[str, Any]:
    snap: dict[str, Any] = {col: 0.15 for col in feature_columns}
    snap["delta_ndvi"] = delta_ndvi
    snap["rf_probability"] = rf_probability
    snap["rf_threshold"] = 0.840
    snap["imagery_mode"] = imagery_mode
    snap["fallback_used"] = fallback_used
    snap["source"] = "sentinel-2"
    snap["historical_source"] = "sentinel-2"
    snap["usable_coverage_pct"] = 92.5
    return snap


# ---------------------------------------------------------------------------
# 1. 19-Feature Snapshot Persistence, Active-Learning CSV Export & CLI
# ---------------------------------------------------------------------------


def test_persist_downloaded_scene_stores_19_feature_snapshot_and_exposes_event_detail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_ml_importable()
    from feature_contract import TEMPORAL_V2_FEATURE_COLUMNS
    from ingestion.fetch_scenes import build_acquisition_metadata

    height, width = 20, 40
    transform = Affine.translation(121.140, 14.940) @ Affine.scale(0.0001, -0.0001)
    hist = _make_7band_stack(height, width, qa_default=4.0)
    curr = _make_7band_stack(height, width, qa_default=4.0)
    _paint_clearing(curr, slice(4, 12), slice(10, 18))

    tag = uuid4().hex[:8]
    curr_path = tmp_path / f"s2_change_{tag}.tif"
    hist_path = tmp_path / f"s2_hist_{tag}.tif"
    _write_geotiff(curr_path, curr, transform)
    _write_geotiff(hist_path, hist, transform)

    monkeypatch.setattr(
        ml_persistence,
        "_resolve_water_mask_path",
        lambda *, raster=None, water_mask_path=None: None,
    )

    db = SessionLocal()
    created_scene_ids: list[int] = []
    try:
        s2_meta = build_acquisition_metadata("sentinel-2", "sentinel-2", 3, composite_used=True)
        scene = persist_downloaded_scene(
            db,
            raster_path=str(curr_path),
            capture_date=datetime(2026, 2, 18, 9, 0, 0),
            source="sentinel-2",
            cloud_cover_pct=4.0,
            historical_raster_path=str(hist_path),
            historical_source="sentinel-2",
            min_pixel_area=20,
            correlate_alerts=True,
            scene_metadata=s2_meta,
            historical_metadata=s2_meta,
        )
        created_scene_ids.append(scene.id)

        events = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == scene.id)
            .all()
        )
        assert len(events) == 1
        ev = events[0]
        snap = ev.feature_snapshot
        assert isinstance(snap, dict)
        assert len(TEMPORAL_V2_FEATURE_COLUMNS) == 19
        for col in TEMPORAL_V2_FEATURE_COLUMNS:
            assert col in snap
            assert isinstance(snap[col], float)
            assert math.isfinite(snap[col])

        # Verify snapshot spectral values represent the cleared patch rather than forest background
        expected_pre_ndvi = (0.42 - 0.04) / (0.42 + 0.04)
        expected_cur_ndvi = (0.16 - 0.14) / (0.16 + 0.14)
        assert snap["B4"] == pytest.approx(0.14, abs=1e-4)
        assert snap["B8"] == pytest.approx(0.16, abs=1e-4)
        assert snap["B11"] == pytest.approx(0.28, abs=1e-4)
        assert snap["B12"] == pytest.approx(0.16, abs=1e-4)
        assert snap["pre_ndvi"] == pytest.approx(expected_pre_ndvi, abs=1e-4)
        assert snap["ndvi"] == pytest.approx(expected_cur_ndvi, abs=1e-4)
        assert snap["delta_ndvi"] == pytest.approx(expected_cur_ndvi - expected_pre_ndvi, abs=1e-4)

        assert isinstance(snap["rf_probability"], float)
        assert 0.0 <= snap["rf_probability"] <= 1.0
        assert snap["rf_probability"] == pytest.approx(ev.confidence_score)
        assert snap["imagery_mode"] == "sentinel2_median_composite"
        assert snap["fallback_used"] is False
        scene_meta = read_scene_metadata(scene.raster_ref, scene.source)
        assert snap["usable_coverage_pct"] == pytest.approx(scene_meta["usable_coverage_pct"])

        client = TestClient(app)
        login_res = client.post(
            "/auth/login",
            json={"email": "pdrrmo@tanaw.gov.ph", "password": "Tanaw@2026!"},
        )
        assert login_res.status_code == 200
        headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}
        detail_res = client.get(f"/events/{ev.id}", headers=headers)
        assert detail_res.status_code == 200
        assert detail_res.json()["feature_snapshot"] == snap

        # No-RF single-scene fallback still persists all 19 finite floats + metadata
        curr_fb_path = tmp_path / f"s2_fb_{tag}.tif"
        _write_geotiff(curr_fb_path, curr, transform)
        fb_meta = build_acquisition_metadata("sentinel-2", "sentinel-2", 1, composite_used=False)
        monkeypatch.setattr(ml_persistence, "_load_temporal_rf_model", lambda *_a, **_kw: None)
        scene_fb = persist_downloaded_scene(
            db,
            raster_path=str(curr_fb_path),
            capture_date=datetime(2026, 5, 1, 9, 0, 0),
            source="sentinel-2",
            cloud_cover_pct=12.0,
            historical_raster_path=str(hist_path),
            historical_source="sentinel-2",
            min_pixel_area=20,
            correlate_alerts=False,
            scene_metadata=fb_meta,
            historical_metadata=s2_meta,
        )
        created_scene_ids.append(scene_fb.id)
        events_fb = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == scene_fb.id)
            .all()
        )
        assert len(events_fb) == 1
        snap_fb = events_fb[0].feature_snapshot
        assert isinstance(snap_fb, dict)
        assert all(
            isinstance(snap_fb[c], float) and math.isfinite(snap_fb[c])
            for c in TEMPORAL_V2_FEATURE_COLUMNS
        )
        assert snap_fb["rf_probability"] is None
        assert snap_fb["imagery_mode"] == "sentinel2_single_scene_fallback"
        assert snap_fb["fallback_used"] is True
        assert isinstance(snap_fb["usable_coverage_pct"], float)
    finally:
        _cleanup_scene_rows(db, created_scene_ids)
        db.close()


def test_export_verified_feedback_filtering_and_temporal_v2_validation(
    tmp_path: Path,
) -> None:
    _ensure_ml_importable()
    from feature_contract import TEMPORAL_V2_FEATURE_COLUMNS, validate_temporal_v2_features

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "feedback_verify.db")
    try:
        with SessionFactory() as db:
            poly = from_shape(box(121.14, 14.94, 121.15, 14.95), srid=4326)
            s2_clean_path = tmp_path / "s2_clean.tif"
            s2_clean_path.write_bytes(b"clean")
            s2_sidecar_fb_path = tmp_path / "s2_sidecar_fb.tif"
            s2_sidecar_fb_path.write_bytes(b"sidecar")
            Path(f"{s2_sidecar_fb_path}.metadata.json").write_text(
                json.dumps(
                    {
                        "selected_source": "sentinel-2",
                        "imagery_mode": "sentinel2_single_scene_fallback",
                        "fallback_used": True,
                    }
                ),
                encoding="utf-8",
            )

            scene_clean = NdviScene(
                capture_date=datetime(2026, 2, 15, 8, 0, 0),
                source="sentinel-2",
                cloud_cover_pct=3.0,
                geometry=poly,
                raster_ref=str(s2_clean_path),
                processing_status=ProcessingStatus.COMPLETE,
            )
            scene_landsat = NdviScene(
                capture_date=datetime(2026, 2, 16, 8, 0, 0),
                source="landsat",
                cloud_cover_pct=4.0,
                geometry=poly,
                raster_ref=str(tmp_path / "landsat_fb.tif"),
                processing_status=ProcessingStatus.COMPLETE,
            )
            scene_sidecar_fb = NdviScene(
                capture_date=datetime(2026, 2, 17, 8, 0, 0),
                source="sentinel-2",
                cloud_cover_pct=5.0,
                geometry=poly,
                raster_ref=str(s2_sidecar_fb_path),
                processing_status=ProcessingStatus.COMPLETE,
            )
            db.add_all([scene_clean, scene_landsat, scene_sidecar_fb])
            db.flush()

            def _ev(
                scene: NdviScene,
                *,
                status: EventStatus,
                reviewed: bool,
                snapshot: dict[str, Any] | None,
            ) -> DegradationEvent:
                return DegradationEvent(
                    scene_id=scene.id,
                    geometry=poly,
                    hectares_lost=1.8,
                    ndvi_delta=-0.52,
                    detector_layer=DetectorLayer.BOTH,
                    confidence_score=0.91,
                    status=status,
                    reviewed=reviewed,
                    feature_snapshot=snapshot,
                )

            included_confirmed = _ev(
                scene_clean,
                status=EventStatus.CONFIRMED,
                reviewed=True,
                snapshot=_sample_snapshot(
                    TEMPORAL_V2_FEATURE_COLUMNS,
                    rf_probability=0.94,
                    delta_ndvi=-0.62,
                ),
            )
            included_fp = _ev(
                scene_clean,
                status=EventStatus.FALSE_POSITIVE,
                reviewed=True,
                snapshot=_sample_snapshot(
                    TEMPORAL_V2_FEATURE_COLUMNS,
                    rf_probability=0.86,
                    delta_ndvi=-0.19,
                ),
            )
            unreviewed_confirmed = _ev(
                scene_clean,
                status=EventStatus.CONFIRMED,
                reviewed=False,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS),
            )
            unreviewed_fp = _ev(
                scene_clean,
                status=EventStatus.FALSE_POSITIVE,
                reviewed=False,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS),
            )
            reviewed_dismissed = _ev(
                scene_clean,
                status=EventStatus.DISMISSED,
                reviewed=True,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS),
            )
            reviewed_new = _ev(
                scene_clean,
                status=EventStatus.NEW,
                reviewed=True,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS),
            )
            reviewed_under_review = _ev(
                scene_clean,
                status=EventStatus.UNDER_REVIEW,
                reviewed=True,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS),
            )
            fb_snapshot_flag = _ev(
                scene_clean,
                status=EventStatus.CONFIRMED,
                reviewed=True,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS, fallback_used=True),
            )
            fb_snapshot_mode = _ev(
                scene_clean,
                status=EventStatus.FALSE_POSITIVE,
                reviewed=True,
                snapshot=_sample_snapshot(
                    TEMPORAL_V2_FEATURE_COLUMNS,
                    imagery_mode="sentinel2_single_scene_fallback",
                    fallback_used=False,
                ),
            )
            fb_scene_landsat = _ev(
                scene_landsat,
                status=EventStatus.CONFIRMED,
                reviewed=True,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS, fallback_used=False),
            )
            fb_scene_sidecar = _ev(
                scene_sidecar_fb,
                status=EventStatus.CONFIRMED,
                reviewed=True,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS, fallback_used=False),
            )
            missing_snapshot = _ev(
                scene_clean,
                status=EventStatus.CONFIRMED,
                reviewed=True,
                snapshot=None,
            )
            bad_feature_snapshot = _sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS)
            del bad_feature_snapshot["delta_nbr"]
            missing_col_event = _ev(
                scene_clean,
                status=EventStatus.FALSE_POSITIVE,
                reviewed=True,
                snapshot=bad_feature_snapshot,
            )

            db.add_all(
                [
                    included_confirmed,
                    included_fp,
                    unreviewed_confirmed,
                    unreviewed_fp,
                    reviewed_dismissed,
                    reviewed_new,
                    reviewed_under_review,
                    fb_snapshot_flag,
                    fb_snapshot_mode,
                    fb_scene_landsat,
                    fb_scene_sidecar,
                    missing_snapshot,
                    missing_col_event,
                ]
            )
            db.commit()

            out_csv = tmp_path / "verified_feedback.csv"
            summary = export_verified_feedback(db, out_csv)
            assert summary == {
                "exported_rows": 2,
                "confirmed_rows": 1,
                "false_positive_rows": 1,
                "skipped_unreviewed": 5,
                "skipped_fallback": 4,
                "skipped_missing_features": 2,
                "output_path": str(out_csv),
            }

            df = pd.read_csv(out_csv)
            assert len(df) == 2
            assert list(df["label"]) == [1, 0]
            assert list(df["event_id"]) == [included_confirmed.id, included_fp.id]
            validated = validate_temporal_v2_features(df)
            assert validated.shape == (2, 19)
            assert list(df["imagery_mode"]) == [
                "sentinel2_median_composite",
                "sentinel2_median_composite",
            ]
            assert df["rf_probability"].tolist() == pytest.approx([0.94, 0.86])
    finally:
        engine.dispose()


def test_export_verified_feedback_cli_against_temp_sqlite_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ensure_ml_importable()
    import export_verified_feedback as cli_mod
    from feature_contract import TEMPORAL_V2_FEATURE_COLUMNS, validate_temporal_v2_features

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "cli_feedback.db")
    try:
        with SessionFactory() as db:
            poly = from_shape(box(121.14, 14.94, 121.15, 14.95), srid=4326)
            raster_file = tmp_path / "cli_clean_s2.tif"
            raster_file.write_bytes(b"tif")
            scene = NdviScene(
                capture_date=datetime(2026, 3, 1, 10, 0, 0),
                source="sentinel-2",
                cloud_cover_pct=2.0,
                geometry=poly,
                raster_ref=str(raster_file),
                processing_status=ProcessingStatus.COMPLETE,
            )
            db.add(scene)
            db.flush()

            db.add_all(
                [
                    DegradationEvent(
                        scene_id=scene.id,
                        geometry=poly,
                        hectares_lost=2.1,
                        ndvi_delta=-0.60,
                        detector_layer=DetectorLayer.BOTH,
                        confidence_score=0.95,
                        status=EventStatus.CONFIRMED,
                        reviewed=True,
                        feature_snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS),
                    ),
                    DegradationEvent(
                        scene_id=scene.id,
                        geometry=poly,
                        hectares_lost=0.9,
                        ndvi_delta=-0.16,
                        detector_layer=DetectorLayer.BOTH,
                        confidence_score=0.85,
                        status=EventStatus.FALSE_POSITIVE,
                        reviewed=True,
                        feature_snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS),
                    ),
                    DegradationEvent(
                        scene_id=scene.id,
                        geometry=poly,
                        hectares_lost=1.0,
                        ndvi_delta=-0.20,
                        detector_layer=DetectorLayer.BOTH,
                        confidence_score=0.88,
                        status=EventStatus.DISMISSED,
                        reviewed=True,
                        feature_snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS),
                    ),
                    DegradationEvent(
                        scene_id=scene.id,
                        geometry=poly,
                        hectares_lost=1.2,
                        ndvi_delta=-0.35,
                        detector_layer=DetectorLayer.BOTH,
                        confidence_score=0.89,
                        status=EventStatus.CONFIRMED,
                        reviewed=True,
                        feature_snapshot=_sample_snapshot(
                            TEMPORAL_V2_FEATURE_COLUMNS,
                            fallback_used=True,
                        ),
                    ),
                ]
            )
            db.commit()

            direct_csv = tmp_path / "direct_export.csv"
            direct_summary = cli_mod.run_export(direct_csv, db=db)
            assert direct_summary["exported_rows"] == 2
            assert direct_csv.is_file()

        # Exercise main(argv) opening & closing its own session from monkeypatched SessionLocal
        monkeypatch.setattr(db_session, "SessionLocal", SessionFactory)
        cli_csv = tmp_path / "cli_main_export.csv"
        cli_mod.main(["--output", str(cli_csv)])

        captured = capsys.readouterr()
        cli_summary = json.loads(captured.out)
        assert cli_summary == {
            "exported_rows": 2,
            "confirmed_rows": 1,
            "false_positive_rows": 1,
            "skipped_unreviewed": 1,
            "skipped_fallback": 1,
            "skipped_missing_features": 0,
            "output_path": str(cli_csv),
        }
        assert cli_csv.is_file()
        df = pd.read_csv(cli_csv)
        assert list(df["label"]) == [1, 0]
        assert validate_temporal_v2_features(df).shape == (2, 19)
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 2. Cloud-Blindness Telemetry (usable_coverage_pct & low_usable_coverage)
# ---------------------------------------------------------------------------


def test_compute_usable_coverage_pct_direct_and_threshold_boundary() -> None:
    _ensure_ml_importable()
    from ingestion import LOW_USABLE_COVERAGE_THRESHOLD_PCT, compute_usable_coverage_pct

    assert LOW_USABLE_COVERAGE_THRESHOLD_PCT == 25.0

    # 10x10 inside region, 10x10 outside region (outside is 100% clear)
    usable = np.ones((10, 20), dtype=bool)
    region = np.zeros((10, 20), dtype=bool)
    region[:, 10:] = True

    # Set only 24 of 100 inside-region pixels usable -> 24.0% (< 25.0)
    usable[:, 10:] = False
    usable[:2, 10:] = True  # 20 pixels
    usable[2, 10:14] = True  # +4 = 24 pixels
    assert compute_usable_coverage_pct(usable, region_mask=region) == 24.0

    # Add 1 more inside-region pixel -> 25.0% (>= 25.0)
    usable[2, 14] = True
    assert compute_usable_coverage_pct(usable, region_mask=region) == 25.0

    # Full-grid fallback when region_mask is None or empty
    assert compute_usable_coverage_pct(np.ones((4, 4), dtype=bool)) == 100.0
    assert compute_usable_coverage_pct(np.zeros((4, 4), dtype=bool)) == 0.0
    assert compute_usable_coverage_pct(np.empty((0, 0), dtype=bool)) == 0.0

    with pytest.raises(ValueError, match="region_mask shape"):
        compute_usable_coverage_pct(usable, region_mask=np.ones((2, 2), dtype=bool))


def test_persist_downloaded_scene_cloud_blindness_and_clear_telemetry_on_get_scenes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_ml_importable()
    from ingestion.fetch_scenes import build_acquisition_metadata

    # Wide grid spanning outside watershed (cols 0..39) and inside watershed (cols 45..79)
    height, width = 24, 80
    transform = Affine.translation(120.900, 14.960) @ Affine.scale(0.002, -0.002)

    hist = _make_7band_stack(height, width, qa_default=4.0)

    # Scene A: heavily clouded inside watershed (<25% clear inside), clear outside watershed
    curr_clouded = _make_7band_stack(height, width, qa_default=9.0)
    curr_clouded[6, :, 0:40] = 4.0  # Clear outside watershed must not mask cloud blindness
    _paint_clearing(curr_clouded, slice(5, 15), slice(55, 65))
    curr_clouded[6, 5:15, 55:65] = 4.0

    # Scene B: clear raster (>=25% clear inside watershed)
    curr_clear = _make_7band_stack(height, width, qa_default=4.0)
    _paint_clearing(curr_clear, slice(5, 15), slice(55, 65))

    tag = uuid4().hex[:8]
    clouded_path = tmp_path / f"clouded_{tag}.tif"
    clear_path = tmp_path / f"clear_{tag}.tif"
    hist_path = tmp_path / f"hist_{tag}.tif"
    _write_geotiff(clouded_path, curr_clouded, transform)
    _write_geotiff(clear_path, curr_clear, transform)
    _write_geotiff(hist_path, hist, transform)

    monkeypatch.setattr(
        ml_persistence,
        "_resolve_water_mask_path",
        lambda *, raster=None, water_mask_path=None: None,
    )

    db = SessionLocal()
    created_scene_ids: list[int] = []
    try:
        s2_meta = build_acquisition_metadata("sentinel-2", "sentinel-2", 3, composite_used=True)

        scene_clouded = persist_downloaded_scene(
            db,
            raster_path=str(clouded_path),
            capture_date=datetime(2026, 7, 15, 10, 0, 0),
            source="sentinel-2",
            cloud_cover_pct=88.0,
            historical_raster_path=str(hist_path),
            historical_source="sentinel-2",
            min_pixel_area=20,
            correlate_alerts=False,
            scene_metadata=s2_meta,
            historical_metadata=s2_meta,
        )
        created_scene_ids.append(scene_clouded.id)

        meta_clouded = read_scene_metadata(scene_clouded.raster_ref, scene_clouded.source)
        assert meta_clouded["usable_coverage_pct"] is not None
        assert 0.0 < meta_clouded["usable_coverage_pct"] < 25.0
        assert meta_clouded["low_usable_coverage"] is True
        assert any("low_usable_coverage" in w for w in meta_clouded["quality_warnings"])
        assert meta_clouded["fallback_used"] is False
        assert meta_clouded["imagery_mode"] == "sentinel2_median_composite"

        scene_clear = persist_downloaded_scene(
            db,
            raster_path=str(clear_path),
            capture_date=datetime(2026, 8, 15, 10, 0, 0),
            source="sentinel-2",
            cloud_cover_pct=2.0,
            historical_raster_path=str(hist_path),
            historical_source="sentinel-2",
            min_pixel_area=20,
            correlate_alerts=False,
            scene_metadata=s2_meta,
            historical_metadata=s2_meta,
        )
        created_scene_ids.append(scene_clear.id)

        meta_clear = read_scene_metadata(scene_clear.raster_ref, scene_clear.source)
        assert meta_clear["usable_coverage_pct"] is not None
        assert meta_clear["usable_coverage_pct"] >= 25.0
        assert meta_clear["low_usable_coverage"] is False
        assert meta_clear["fallback_used"] is False
        assert not any("low_usable_coverage" in w for w in meta_clear["quality_warnings"])

        client = TestClient(app)
        login_res = client.post(
            "/auth/login",
            json={"email": "pdrrmo@tanaw.gov.ph", "password": "Tanaw@2026!"},
        )
        assert login_res.status_code == 200
        headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}
        scenes_res = client.get("/scenes", headers=headers)
        assert scenes_res.status_code == 200

        by_id = {row["id"]: row for row in scenes_res.json()}
        clouded_api = by_id[scene_clouded.id]
        assert clouded_api["usable_coverage_pct"] == pytest.approx(
            meta_clouded["usable_coverage_pct"]
        )
        assert clouded_api["usable_coverage_pct"] < 25.0
        assert clouded_api["low_usable_coverage"] is True
        assert clouded_api["fallback_used"] is False
        assert any("low_usable_coverage" in w for w in clouded_api["quality_warnings"])

        clear_api = by_id[scene_clear.id]
        assert clear_api["usable_coverage_pct"] == pytest.approx(
            meta_clear["usable_coverage_pct"]
        )
        assert clear_api["usable_coverage_pct"] >= 25.0
        assert clear_api["low_usable_coverage"] is False
        assert clear_api["fallback_used"] is False
        assert not any("low_usable_coverage" in w for w in clear_api["quality_warnings"])
    finally:
        _cleanup_scene_rows(db, created_scene_ids)
        db.close()


# ---------------------------------------------------------------------------
# 3. Outbound Webhook Payloads & Worker/Job Dispatch Gating + Resilience
# ---------------------------------------------------------------------------


def test_webhook_payloads_discord_slack_and_generic_contain_all_telemetry_fields() -> None:
    scene = NdviScene(
        id=42,
        capture_date=datetime(2026, 9, 10, 10, 30, 0),
        source="landsat",
        cloud_cover_pct=81.0,
        geometry=from_shape(box(121.10, 14.90, 121.20, 15.00), srid=4326),
        raster_ref="/tmp/angat_landsat_test.tif",
        processing_status=ProcessingStatus.COMPLETE,
    )
    events = [
        {
            "event_id": 108,
            "scene_id": 42,
            "municipality": "norzagaray",
            "hectares_lost": 4.25,
            "ndvi_delta": -0.52,
            "detector_layer": "both",
            "rf_confidence": 0.9123,
            "confidence_score": 0.9123,
        }
    ]
    scene_meta = {
        "imagery_mode": "landsat_single_scene_fallback",
        "usable_coverage_pct": 19.25,
        "low_usable_coverage": True,
        "fallback_used": True,
        "quality_warnings": [
            "Landsat-8/9 fallback single-scene (.first()) imagery used",
            "low_usable_coverage: only 19.25% usable cloud-free coverage inside the watershed",
        ],
    }

    assert detect_webhook_format("https://discord.com/api/webhooks/123/abc") == "discord"
    assert detect_webhook_format("https://hooks.slack.com/services/T1/B1/S1") == "slack"
    assert detect_webhook_format("https://alerts.example.gov.ph/webhook") == "generic"

    # Generic JSON
    generic = build_webhook_payload(
        "generic",
        scene=scene,
        trigger_source="scheduled_yoy",
        events=events,
        scene_meta=scene_meta,
    )
    assert generic["usable_coverage_pct"] == 19.25
    assert generic["low_usable_coverage"] is True
    assert generic["fallback_used"] is True
    assert generic["quality_warnings"] == scene_meta["quality_warnings"]
    assert generic["events"][0]["municipality"] == "norzagaray"
    assert generic["events"][0]["hectares_lost"] == 4.25
    assert generic["events"][0]["rf_confidence"] == 0.9123

    # Discord Embed
    discord_payload = build_webhook_payload(
        "discord",
        scene=scene,
        trigger_source="scheduled_yoy",
        events=events,
        scene_meta=scene_meta,
    )
    discord_text = json.dumps(discord_payload)
    assert "embeds" in discord_payload and len(discord_payload["embeds"]) == 1
    assert "norzagaray" in discord_text
    assert "4.25" in discord_text
    assert "hectares_lost" in discord_text
    assert "0.9123" in discord_text
    assert "19.25%" in discord_text
    assert "fallback_used: True" in discord_text
    assert "Landsat-8/9 fallback" in discord_text
    assert "low_usable_coverage" in discord_text

    # Slack Block Kit
    slack_payload = build_webhook_payload(
        "slack",
        scene=scene,
        trigger_source="scheduled_yoy",
        events=events,
        scene_meta=scene_meta,
    )
    slack_text = json.dumps(slack_payload)
    assert "text" in slack_payload and "blocks" in slack_payload
    assert "norzagaray" in slack_text
    assert "4.25" in slack_text
    assert "hectares_lost" in slack_text
    assert "0.9123" in slack_text
    assert "19.25%" in slack_text
    assert "fallback_used: True" in slack_text
    assert "Landsat-8/9 fallback" in slack_text
    assert "low_usable_coverage" in slack_text


def test_worker_cycle_and_real_job_webhook_dispatch_gating_and_resilience(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ensure_ml_importable()
    from ingestion import fetch_scenes

    storage_root = tmp_path / "worker_rasters"
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(storage_root))
    monkeypatch.setenv("SCAN_INTERVAL_DAYS", "4")
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://discord.com/api/webhooks/777/stage3")

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "worker_webhook.db")
    monkeypatch.setattr(worker_module, "SessionLocal", SessionFactory)
    monkeypatch.setattr(scene_jobs, "SessionLocal", SessionFactory)

    with SessionFactory() as db:
        bootstrap_reference_boundaries(db)

    height, width = 20, 40
    # Controllable active location and download metadata per test stage
    scenario: dict[str, Any] = {
        "origin": (121.140, 14.940),  # Norzagaray
        "source": "sentinel-2",
        "count": 2,
        "composite_used": True,
    }

    def fake_query_scenes(_query: Any) -> dict[str, Any]:
        return {"source": scenario["source"], "count": scenario["count"]}

    def fake_download(query: Any, path: str | Path, **_kwargs: Any) -> tuple[Path, dict[str, Any]]:
        dest = Path(path)
        lon0, lat0 = scenario["origin"]
        transform = Affine.translation(lon0, lat0) @ Affine.scale(0.0001, -0.0001)
        is_historical = query.date_start.startswith("2025-")
        stack = _make_7band_stack(height, width, qa_default=4.0)
        if not is_historical:
            _paint_clearing(stack, slice(4, 12), slice(10, 18))
        _write_geotiff(dest, stack, transform)
        return dest, {
            "selected_source": scenario["source"],
            "scene_count": scenario["count"],
            "composite_used": scenario["composite_used"],
        }

    monkeypatch.setattr(fetch_scenes, "query_scenes", fake_query_scenes)
    monkeypatch.setattr(fetch_scenes, "download_composite_scene_with_metadata", fake_download)
    monkeypatch.setattr(
        fetch_scenes,
        "fetch_jrc_max_extent_mask",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("JRC offline")),
    )
    monkeypatch.setattr(
        ml_persistence,
        "_resolve_water_mask_path",
        lambda *, raster=None, water_mask_path=None: None,
    )

    webhook_calls: list[dict[str, Any]] = []
    webhook_behavior: dict[str, Any] = {"mode": "ok"}

    def fake_httpx_post(url: str, *, json: dict[str, Any], timeout: float):
        webhook_calls.append({"url": url, "json": json, "timeout": timeout})
        mode = webhook_behavior["mode"]
        req = httpx.Request("POST", url)
        if mode == "timeout":
            raise httpx.TimeoutException("webhook post timed out", request=req)
        if mode == "http_500":
            return httpx.Response(500, request=req)
        return httpx.Response(204, request=req)

    monkeypatch.setattr(httpx, "post", fake_httpx_post)
    monkeypatch.setattr("app.services.notification_dispatcher.time.sleep", lambda _secs: None)

    try:
        # 1. Cold-start backfill via run_worker_cycle -> newly persisted BOTH event in Norzagaray fires webhook
        summary_1 = worker_module.run_worker_cycle(today=date(2026, 2, 15))
        assert summary_1["backfill_job_id"] is not None
        assert summary_1["executed_job_status"] == "complete"
        assert len(webhook_calls) == 1
        assert webhook_calls[0]["timeout"] == 15.0
        payload_1 = json.dumps(webhook_calls[0]["json"])
        assert "norzagaray" in payload_1
        assert "hectares_lost" in payload_1
        assert "rf_confidence" in payload_1
        assert "usable_coverage_pct" in payload_1
        assert "fallback_used: False" in payload_1
        assert "quality_warnings" in payload_1

        # 2. Scheduled YoY scan via run_worker_cycle at distinct DRT location -> fires webhook
        scenario["origin"] = (121.140, 15.040)  # DRT
        summary_2 = worker_module.run_worker_cycle(today=date(2026, 2, 20))
        assert summary_2["scheduled_job_id"] is not None
        assert summary_2["executed_job_status"] == "complete"
        assert len(webhook_calls) == 2
        assert webhook_calls[1]["timeout"] == 15.0
        assert "drt" in json.dumps(webhook_calls[1]["json"])

        # 3. Repeat scheduled YoY scan over identical DRT clearing within 60 days -> deduplicated empty -> NO webhook
        summary_3 = worker_module.run_worker_cycle(today=date(2026, 2, 25))
        assert summary_3["scheduled_job_id"] is not None
        assert summary_3["executed_job_status"] == "complete"
        assert len(webhook_calls) == 2
        with SessionFactory() as db:
            job_3 = db.query(ProcessingJob).filter(ProcessingJob.id == summary_3["claimed_job_id"]).one()
            dedup_events = (
                db.query(DegradationEvent)
                .filter(DegradationEvent.scene_id == job_3.scene_id)
                .all()
            )
            assert dedup_events == []

        # 4. Scheduled YoY scan yielding RULE_BASED-only event -> NO webhook
        class _RuleOnlyModel:
            feature_contract_version = "sentinel2-change-v2"

            def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
                return np.tile(np.array([[0.28, 0.72]], dtype=float), (len(df), 1))

        scenario["origin"] = (121.160, 14.940)  # Fresh Norzagaray location
        real_loader = ml_persistence._load_temporal_rf_model
        monkeypatch.setattr(ml_persistence, "_load_temporal_rf_model", lambda *_a, **_kw: _RuleOnlyModel())
        summary_4 = worker_module.run_worker_cycle(today=date(2026, 3, 2))
        assert summary_4["scheduled_job_id"] is not None
        assert summary_4["executed_job_status"] == "complete"
        assert len(webhook_calls) == 2
        with SessionFactory() as db:
            job_4 = db.query(ProcessingJob).filter(ProcessingJob.id == summary_4["claimed_job_id"]).one()
            rb_events = (
                db.query(DegradationEvent)
                .filter(DegradationEvent.scene_id == job_4.scene_id)
                .all()
            )
            assert len(rb_events) == 1
            assert rb_events[0].detector_layer == DetectorLayer.RULE_BASED

        # Restore real production RF model loader for remaining BOTH tests
        monkeypatch.setattr(ml_persistence, "_load_temporal_rf_model", real_loader)

        # 5. Manual trigger source yielding newly persisted BOTH event -> NO webhook
        scenario["origin"] = (121.180, 14.940)  # Fresh Norzagaray East location
        with SessionFactory() as db:
            manual_job, created = scene_jobs.enqueue_processing_job(
                db,
                date_start="2026-02-12",
                date_end="2026-03-04",
                historical_date_start="2025-02-01",
                historical_date_end="2025-03-01",
                cloud_pct=20.0,
                min_pixel_area=20,
                trigger_source="manual",
            )
            assert created is True
            manual_job_id = manual_job.id
        summary_manual = worker_module.run_worker_cycle(today=date(2026, 3, 4))
        assert summary_manual["claimed_job_id"] == manual_job_id
        assert summary_manual["executed_job_status"] == "complete"
        assert len(webhook_calls) == 2
        with SessionFactory() as db:
            m_job = db.query(ProcessingJob).filter(ProcessingJob.id == manual_job_id).one()
            assert m_job.status == ProcessingStatus.COMPLETE
            m_events = (
                db.query(DegradationEvent)
                .filter(DegradationEvent.scene_id == m_job.scene_id)
                .all()
            )
            assert len(m_events) == 1
            assert m_events[0].detector_layer == DetectorLayer.BOTH

        # 6. Timeout exception on httpx.post logs warning and leaves ProcessingJob COMPLETE
        scenario["origin"] = (121.100, 15.040)  # Fresh DRT West location
        webhook_behavior["mode"] = "timeout"
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            summary_timeout = worker_module.run_worker_cycle(today=date(2026, 3, 10))
        assert summary_timeout["scheduled_job_id"] is not None
        assert summary_timeout["executed_job_status"] == "complete"
        assert len(webhook_calls) == 5
        assert any("Outbound webhook dispatch failed" in r.message for r in caplog.records)
        with SessionFactory() as db:
            t_job = (
                db.query(ProcessingJob)
                .filter(ProcessingJob.id == summary_timeout["claimed_job_id"])
                .one()
            )
            assert t_job.status == ProcessingStatus.COMPLETE
            assert t_job.error_message is None

        # 7. HTTP 500 response on httpx.post logs warning and leaves ProcessingJob COMPLETE
        scenario["origin"] = (121.180, 15.040)  # Fresh DRT East location
        webhook_behavior["mode"] = "http_500"
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            summary_500 = worker_module.run_worker_cycle(today=date(2026, 3, 16))
        assert summary_500["scheduled_job_id"] is not None
        assert summary_500["executed_job_status"] == "complete"
        assert len(webhook_calls) == 8
        assert any("Outbound webhook dispatch failed" in r.message for r in caplog.records)
        with SessionFactory() as db:
            f_job = (
                db.query(ProcessingJob)
                .filter(ProcessingJob.id == summary_500["claimed_job_id"])
                .one()
            )
            assert f_job.status == ProcessingStatus.COMPLETE
            assert f_job.error_message is None
    finally:
        engine.dispose()
