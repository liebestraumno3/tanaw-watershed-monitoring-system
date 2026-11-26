"""Stage 3 Step 1 tests: feature_snapshot persistence, Alembic migration, and feedback export."""
from __future__ import annotations

import importlib.util
import json
import math
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
import rasterio
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
from rasterio.transform import Affine
from shapely.geometry import box
from sklearn.ensemble import RandomForestClassifier
from sqlalchemy import create_engine, event, inspect as sa_inspect, text
from sqlalchemy.orm import sessionmaker

from app.core.enums import DetectorLayer, EventStatus, ProcessingStatus
from app.db.base import Base
from app.db.session import SessionLocal, setup_sqlite_spatial
from app.main import app
from app.models.models import Alert, DegradationEvent, NdviScene
from app.services import ml_persistence
from app.services.feedback_export import export_verified_feedback
from app.services.ml_persistence import (
    _ensure_ml_importable,
    attach_candidate_feature_snapshots,
    persist_downloaded_scene,
    score_candidate_patches,
)


_FOREST_REFLECTANCE = (0.03, 0.05, 0.04, 0.42, 0.14, 0.06)
_CLEARED_REFLECTANCE = (0.06, 0.09, 0.14, 0.16, 0.28, 0.16)


def _create_isolated_session_factory(db_path: Path) -> tuple[object, sessionmaker]:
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


def _cleanup_scene_rows(db, scene_ids: list[int]) -> None:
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


# ---------------------------------------------------------------------------
# 1. Alembic Migration e5f9c2d4a8b1
# ---------------------------------------------------------------------------


def test_alembic_e5f9c2d4a8b1_feature_snapshot_upgrade_downgrade(tmp_path: Path) -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    cfg = Config(str(backend_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    script = ScriptDirectory.from_config(cfg)

    heads = script.get_heads()
    assert heads == ["f1a4b9c8d2e7"]
    revs = [rev.revision for rev in script.walk_revisions()]
    assert "e5f9c2d4a8b1" in revs

    migration_path = (
        backend_dir
        / "alembic"
        / "versions"
        / "e5f9c2d4a8b1_add_feature_snapshot_to_degradation_events.py"
    )
    spec = importlib.util.spec_from_file_location("mig_e5f9c2d4a8b1", migration_path)
    assert spec is not None and spec.loader is not None
    mig_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig_mod)
    assert mig_mod.revision == "e5f9c2d4a8b1"
    assert mig_mod.down_revision == "d4e2b8f1a9c3"

    db_path = tmp_path / "alembic_stage3_step1.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    CREATE TABLE degradation_events (
                        id INTEGER NOT NULL PRIMARY KEY,
                        scene_id INTEGER NOT NULL,
                        geometry BLOB NOT NULL,
                        hectares_lost FLOAT NOT NULL,
                        ndvi_delta FLOAT NOT NULL,
                        detector_layer VARCHAR NOT NULL,
                        confidence_score FLOAT NOT NULL,
                        status VARCHAR NOT NULL,
                        reviewed BOOLEAN NOT NULL
                    )
                    """
                )
            )
            conn.execute(
                text(
                    """
                    INSERT INTO degradation_events (
                        id, scene_id, geometry, hectares_lost, ndvi_delta,
                        detector_layer, confidence_score, status, reviewed
                    ) VALUES (
                        1, 10, X'00', 2.5, -0.45, 'both', 0.91, 'new', 0
                    )
                    """
                )
            )

            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                mig_mod.upgrade()

            cols = {c["name"]: c for c in sa_inspect(conn).get_columns("degradation_events")}
            assert "feature_snapshot" in cols
            assert cols["feature_snapshot"]["nullable"] is True

            legacy_val = conn.execute(
                text("SELECT feature_snapshot FROM degradation_events WHERE id = 1")
            ).scalar_one()
            assert legacy_val is None

            payload = json.dumps({"delta_ndvi": -0.45, "fallback_used": False})
            conn.execute(
                text("UPDATE degradation_events SET feature_snapshot = :snap WHERE id = 1"),
                {"snap": payload},
            )
            stored = conn.execute(
                text("SELECT feature_snapshot FROM degradation_events WHERE id = 1")
            ).scalar_one()
            assert json.loads(stored) == {"delta_ndvi": -0.45, "fallback_used": False}

            with Operations.context(ctx):
                mig_mod.downgrade()

            cols_after = {c["name"] for c in sa_inspect(conn).get_columns("degradation_events")}
            assert "feature_snapshot" not in cols_after
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 2. Feature Snapshot Extraction (v2, v1, None, NaN resilience)
# ---------------------------------------------------------------------------


def test_feature_snapshot_helper_supports_v2_v1_and_none_models(tmp_path: Path) -> None:
    _ensure_ml_importable()
    from feature_contract import TEMPORAL_FEATURE_COLUMNS, TEMPORAL_V2_FEATURE_COLUMNS
    from model_inference import load_rf_model

    hist = _make_7band_stack(10, 10, qa_default=4.0)[:6]
    curr = hist.copy()
    _paint_clearing(curr, slice(2, 6), slice(2, 6))
    # Inject NaN in one cluster pixel to verify nan_to_num / fillna resilience
    curr[2, 2, 2] = np.nan

    coords = [(r, c) for r in range(2, 6) for c in range(2, 6)]
    base_candidate = {
        "bbox_row_col": (2, 2, 5, 5),
        "pixel_coords": coords,
        "ndvi_mean": 0.08,
        "delta_ndvi_mean": -0.72,
        "pixel_count": len(coords),
        "hectares_estimate": 0.16,
        "confidence_score": 0.78,
        "detector_layer": DetectorLayer.RULE_BASED.value,
    }

    # 1. Production v2 RF model
    model_path = (
        Path(__file__).resolve().parents[2]
        / "ml"
        / "data"
        / "models"
        / "angat_rf_temporal.joblib"
    )
    v2_model = load_rf_model(model_path)
    scored_v2 = score_candidate_patches(
        [dict(base_candidate)],
        curr,
        hist,
        v2_model,
        rf_threshold=0.840,
        source="sentinel-2",
        historical_source="sentinel-2",
        imagery_mode="sentinel2_median_composite",
        fallback_used=False,
    )
    snap_v2 = scored_v2[0]["feature_snapshot"]
    assert set(TEMPORAL_V2_FEATURE_COLUMNS).issubset(snap_v2.keys())
    for col in TEMPORAL_V2_FEATURE_COLUMNS:
        assert isinstance(snap_v2[col], float)
        assert math.isfinite(snap_v2[col])
    assert snap_v2["rf_probability"] == pytest.approx(scored_v2[0]["rf_probability"])
    assert snap_v2["rf_threshold"] == pytest.approx(0.840)
    assert snap_v2["imagery_mode"] == "sentinel2_median_composite"
    assert snap_v2["fallback_used"] is False
    assert snap_v2["source"] == "sentinel-2"
    assert snap_v2["historical_source"] == "sentinel-2"

    # 2. Legacy 9-feature v1 RF model still persists all 19 v2 features
    rng = np.random.default_rng(7)
    v1_x = pd.DataFrame(
        rng.uniform(-0.5, 0.8, size=(20, len(TEMPORAL_FEATURE_COLUMNS))),
        columns=TEMPORAL_FEATURE_COLUMNS,
    )
    v1_y = [0] * 10 + [1] * 10
    v1_model = RandomForestClassifier(n_estimators=10, random_state=7).fit(v1_x, v1_y)
    scored_v1 = score_candidate_patches(
        [dict(base_candidate)],
        curr,
        hist,
        v1_model,
        rf_threshold=0.840,
        source="sentinel-2",
        historical_source="sentinel-2",
        imagery_mode="sentinel2_median_composite",
        fallback_used=False,
    )
    snap_v1 = scored_v1[0]["feature_snapshot"]
    assert len(TEMPORAL_V2_FEATURE_COLUMNS) == 19
    assert set(TEMPORAL_V2_FEATURE_COLUMNS).issubset(snap_v1.keys())
    assert all(math.isfinite(snap_v1[col]) for col in TEMPORAL_V2_FEATURE_COLUMNS)
    assert isinstance(snap_v1["rf_probability"], float)

    # 3. rf_model=None helper preserves rule-based score and records rf_probability=None
    no_rf_cands = attach_candidate_feature_snapshots(
        [dict(base_candidate)],
        curr,
        hist,
        rf_threshold=0.840,
        source="sentinel-2",
        historical_source="sentinel-2",
        imagery_mode="sentinel2_median_composite",
        fallback_used=False,
    )
    snap_none = no_rf_cands[0]["feature_snapshot"]
    assert set(TEMPORAL_V2_FEATURE_COLUMNS).issubset(snap_none.keys())
    assert all(math.isfinite(snap_none[col]) for col in TEMPORAL_V2_FEATURE_COLUMNS)
    assert snap_none["rf_probability"] is None
    assert no_rf_cands[0]["confidence_score"] == pytest.approx(0.78)


# ---------------------------------------------------------------------------
# 3. End-to-End Scene Persistence & EventDetail Exposure
# ---------------------------------------------------------------------------


def test_persist_downloaded_scene_stores_accurate_feature_snapshot_and_exposes_event_detail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_ml_importable()
    from feature_contract import TEMPORAL_V2_FEATURE_COLUMNS
    from ingestion.fetch_scenes import build_acquisition_metadata

    height, width = 20, 40
    # Inside Angat Watershed (Norzagaray)
    transform = Affine.translation(121.140, 14.940) @ Affine.scale(0.0001, -0.0001)
    hist = _make_7band_stack(height, width, qa_default=4.0)
    curr = _make_7band_stack(height, width, qa_default=4.0)
    _paint_clearing(curr, slice(4, 12), slice(10, 18))  # 64 pixels inside watershed

    tag = uuid4().hex[:8]
    curr_path = tmp_path / f"s2_curr_{tag}.tif"
    hist_path = tmp_path / f"s2_hist_{tag}.tif"
    _write_geotiff(curr_path, curr, transform)
    _write_geotiff(hist_path, hist, transform)

    # Prevent local cache JRC lookup differences across environments
    monkeypatch.setattr(
        ml_persistence,
        "_resolve_water_mask_path",
        lambda *, raster=None, water_mask_path=None: None,
    )

    db = SessionLocal()
    created_scene_ids: list[int] = []
    try:
        # Case A: Clean Sentinel-2 median composite
        s2_meta = build_acquisition_metadata("sentinel-2", "sentinel-2", 3, composite_used=True)
        scene_clean = persist_downloaded_scene(
            db,
            raster_path=str(curr_path),
            capture_date=datetime(2026, 2, 15),
            source="sentinel-2",
            cloud_cover_pct=3.0,
            historical_raster_path=str(hist_path),
            historical_source="sentinel-2",
            min_pixel_area=20,
            correlate_alerts=True,
            scene_metadata=s2_meta,
            historical_metadata=s2_meta,
        )
        created_scene_ids.append(scene_clean.id)
        events_clean = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == scene_clean.id)
            .all()
        )
        assert len(events_clean) == 1
        snap_clean = events_clean[0].feature_snapshot
        assert isinstance(snap_clean, dict)
        assert set(TEMPORAL_V2_FEATURE_COLUMNS).issubset(snap_clean.keys())
        assert all(math.isfinite(snap_clean[c]) for c in TEMPORAL_V2_FEATURE_COLUMNS)
        assert snap_clean["imagery_mode"] == "sentinel2_median_composite"
        assert snap_clean["fallback_used"] is False
        assert snap_clean["source"] == "sentinel-2"
        assert snap_clean["historical_source"] == "sentinel-2"
        assert isinstance(snap_clean["rf_probability"], float)
        assert snap_clean["rf_threshold"] == pytest.approx(0.840)

        # Verify EventDetail API exposes feature_snapshot
        client = TestClient(app)
        login_res = client.post(
            "/auth/login",
            json={"email": "pdrrmo@tanaw.gov.ph", "password": "Tanaw@2026!"},
        )
        assert login_res.status_code == 200
        headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}
        detail_res = client.get(f"/events/{events_clean[0].id}", headers=headers)
        assert detail_res.status_code == 200
        detail_json = detail_res.json()
        assert detail_json["feature_snapshot"] == snap_clean

        # Case B: Sentinel-2 single-scene fallback + rf_model=None still persists snapshot
        curr_fb_path = tmp_path / f"s2_fb_curr_{tag}.tif"
        _write_geotiff(curr_fb_path, curr, transform)
        fb_meta = build_acquisition_metadata("sentinel-2", "sentinel-2", 1, composite_used=False)
        monkeypatch.setattr(ml_persistence, "_load_temporal_rf_model", lambda *_a, **_kw: None)
        scene_fb = persist_downloaded_scene(
            db,
            raster_path=str(curr_fb_path),
            capture_date=datetime(2026, 4, 25),
            source="sentinel-2",
            cloud_cover_pct=8.0,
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
        assert set(TEMPORAL_V2_FEATURE_COLUMNS).issubset(snap_fb.keys())
        assert snap_fb["rf_probability"] is None
        assert snap_fb["imagery_mode"] == "sentinel2_single_scene_fallback"
        assert snap_fb["fallback_used"] is True
    finally:
        _cleanup_scene_rows(db, created_scene_ids)
        db.close()


# ---------------------------------------------------------------------------
# 4. Active-Learning Feedback Dataset Export & CLI
# ---------------------------------------------------------------------------


def _sample_snapshot(
    feature_columns: list[str],
    *,
    imagery_mode: str = "sentinel2_median_composite",
    fallback_used: bool = False,
    rf_probability: float | None = 0.90,
    delta_ndvi: float = -0.55,
) -> dict:
    snap = {col: 0.15 for col in feature_columns}
    snap["delta_ndvi"] = delta_ndvi
    snap["rf_probability"] = rf_probability
    snap["rf_threshold"] = 0.840
    snap["imagery_mode"] = imagery_mode
    snap["fallback_used"] = fallback_used
    snap["source"] = "sentinel-2"
    snap["historical_source"] = "sentinel-2"
    return snap


def test_export_verified_feedback_filters_and_writes_validated_csv(tmp_path: Path) -> None:
    _ensure_ml_importable()
    from feature_contract import TEMPORAL_V2_FEATURE_COLUMNS, validate_temporal_v2_features

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "feedback_export.db")
    try:
        with SessionFactory() as db:
            # Empty DB -> clean header-only CSV
            empty_csv = tmp_path / "empty_feedback.csv"
            empty_summary = export_verified_feedback(db, empty_csv)
            assert empty_summary == {
                "exported_rows": 0,
                "confirmed_rows": 0,
                "false_positive_rows": 0,
                "skipped_unreviewed": 0,
                "skipped_fallback": 0,
                "skipped_missing_features": 0,
                "output_path": str(empty_csv),
            }
            empty_df = pd.read_csv(empty_csv)
            expected_cols = [
                *TEMPORAL_V2_FEATURE_COLUMNS,
                "label",
                "event_id",
                "scene_id",
                "clearing_id",
                "dataset",
                "capture_date",
                "imagery_mode",
                "rf_probability",
            ]
            assert list(empty_df.columns) == expected_cols
            assert len(empty_df) == 0

            # Build scenes: clean S2, Landsat fallback, and S2 with fallback sidecar metadata
            poly = from_shape(box(121.14, 14.94, 121.15, 14.95), srid=4326)
            s2_clean_path = tmp_path / "clean_s2.tif"
            s2_clean_path.write_bytes(b"tif")
            s2_sidecar_fb_path = tmp_path / "sidecar_fb_s2.tif"
            s2_sidecar_fb_path.write_bytes(b"tif")
            Path(f"{s2_sidecar_fb_path}.metadata.json").write_text(
                json.dumps({"selected_source": "sentinel-2", "fallback_used": True}),
                encoding="utf-8",
            )

            scene_clean = NdviScene(
                capture_date=datetime(2026, 2, 15, 10, 30, 0),
                source="sentinel-2",
                cloud_cover_pct=4.0,
                geometry=poly,
                raster_ref=str(s2_clean_path),
                processing_status=ProcessingStatus.COMPLETE,
            )
            scene_landsat = NdviScene(
                capture_date=datetime(2026, 2, 16, 10, 30, 0),
                source="landsat",
                cloud_cover_pct=5.0,
                geometry=poly,
                raster_ref=str(tmp_path / "landsat.tif"),
                processing_status=ProcessingStatus.COMPLETE,
            )
            scene_sidecar_fb = NdviScene(
                capture_date=datetime(2026, 2, 17, 10, 30, 0),
                source="sentinel-2",
                cloud_cover_pct=6.0,
                geometry=poly,
                raster_ref=str(s2_sidecar_fb_path),
                processing_status=ProcessingStatus.COMPLETE,
            )
            db.add_all([scene_clean, scene_landsat, scene_sidecar_fb])
            db.flush()

            def _make_event(
                scene: NdviScene,
                *,
                status: EventStatus,
                reviewed: bool,
                snapshot: dict | None,
            ) -> DegradationEvent:
                return DegradationEvent(
                    scene_id=scene.id,
                    geometry=poly,
                    hectares_lost=1.5,
                    ndvi_delta=-0.5,
                    detector_layer=DetectorLayer.BOTH,
                    confidence_score=0.9,
                    status=status,
                    reviewed=reviewed,
                    feature_snapshot=snapshot,
                )

            valid_confirmed = _make_event(
                scene_clean,
                status=EventStatus.CONFIRMED,
                reviewed=True,
                snapshot=_sample_snapshot(
                    TEMPORAL_V2_FEATURE_COLUMNS,
                    rf_probability=0.93,
                    delta_ndvi=-0.61,
                ),
            )
            valid_fp = _make_event(
                scene_clean,
                status=EventStatus.FALSE_POSITIVE,
                reviewed=True,
                snapshot=_sample_snapshot(
                    TEMPORAL_V2_FEATURE_COLUMNS,
                    rf_probability=0.85,
                    delta_ndvi=-0.18,
                ),
            )
            unreviewed_confirmed = _make_event(
                scene_clean,
                status=EventStatus.CONFIRMED,
                reviewed=False,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS),
            )
            reviewed_dismissed = _make_event(
                scene_clean,
                status=EventStatus.DISMISSED,
                reviewed=True,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS),
            )
            reviewed_under_review = _make_event(
                scene_clean,
                status=EventStatus.UNDER_REVIEW,
                reviewed=True,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS),
            )
            fb_via_snapshot = _make_event(
                scene_clean,
                status=EventStatus.CONFIRMED,
                reviewed=True,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS, fallback_used=True),
            )
            fb_via_mode = _make_event(
                scene_clean,
                status=EventStatus.FALSE_POSITIVE,
                reviewed=True,
                snapshot=_sample_snapshot(
                    TEMPORAL_V2_FEATURE_COLUMNS,
                    imagery_mode="sentinel2_single_scene_fallback",
                    fallback_used=False,
                ),
            )
            fb_via_landsat = _make_event(
                scene_landsat,
                status=EventStatus.CONFIRMED,
                reviewed=True,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS, fallback_used=False),
            )
            fb_via_sidecar = _make_event(
                scene_sidecar_fb,
                status=EventStatus.CONFIRMED,
                reviewed=True,
                snapshot=_sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS, fallback_used=False),
            )
            missing_snapshot = _make_event(
                scene_clean,
                status=EventStatus.CONFIRMED,
                reviewed=True,
                snapshot=None,
            )
            incomplete_snapshot = _sample_snapshot(TEMPORAL_V2_FEATURE_COLUMNS)
            del incomplete_snapshot["delta_bsi"]
            missing_feature = _make_event(
                scene_clean,
                status=EventStatus.FALSE_POSITIVE,
                reviewed=True,
                snapshot=incomplete_snapshot,
            )

            db.add_all(
                [
                    valid_confirmed,
                    valid_fp,
                    unreviewed_confirmed,
                    reviewed_dismissed,
                    reviewed_under_review,
                    fb_via_snapshot,
                    fb_via_mode,
                    fb_via_landsat,
                    fb_via_sidecar,
                    missing_snapshot,
                    missing_feature,
                ]
            )
            db.commit()

            out_csv = tmp_path / "verified_angat_feedback.csv"
            summary = export_verified_feedback(db, out_csv)
            assert summary == {
                "exported_rows": 2,
                "confirmed_rows": 1,
                "false_positive_rows": 1,
                "skipped_unreviewed": 3,
                "skipped_fallback": 4,
                "skipped_missing_features": 2,
                "output_path": str(out_csv),
            }

            df = pd.read_csv(out_csv)
            assert list(df.columns) == expected_cols
            assert len(df) == 2
            validated = validate_temporal_v2_features(df)
            assert validated.shape == (2, 19)
            assert list(df["label"]) == [1, 0]
            assert list(df["event_id"]) == [valid_confirmed.id, valid_fp.id]
            assert df["clearing_id"].nunique() == 2
            assert all(str(v).strip() for v in df["capture_date"])
            assert list(df["imagery_mode"]) == [
                "sentinel2_median_composite",
                "sentinel2_median_composite",
            ]
            assert df["rf_probability"].tolist() == pytest.approx([0.93, 0.85])

            # Thin CLI runner smoke test against the same isolated session
            import export_verified_feedback as cli_mod

            cli_csv = tmp_path / "cli_feedback.csv"
            cli_summary = cli_mod.run_export(cli_csv, db=db)
            assert cli_summary["exported_rows"] == 2
            assert cli_csv.is_file()
    finally:
        engine.dispose()
