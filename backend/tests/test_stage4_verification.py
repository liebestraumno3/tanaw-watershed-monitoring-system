"""Stage 4 backend verification tests: schema, co-occurrence hazard, evidence PNG, webhook."""
from __future__ import annotations

import importlib.util
import json
import struct
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
import rasterio
from alembic.config import Config
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
from rasterio.transform import Affine
from shapely.geometry import box
from sqlalchemy import create_engine, inspect, text

from app.core.enums import DetectorLayer, EventStatus
from app.db.session import SessionLocal
from app.main import app
from app.models.models import Alert, DegradationEvent, NdviScene
from app.services import ml_persistence, raster_storage
from app.services.correlation import (
    COMPOUND_HAZARD_CO_OCCURRENCE_NOTE,
    compute_compound_hazard_score,
)
from app.services.notification_dispatcher import (
    build_webhook_payload,
    dispatch_scheduled_degradation_alerts,
)

_FOREST_REFLECTANCE = (0.03, 0.05, 0.04, 0.42, 0.14, 0.06)
_CLEARED_REFLECTANCE = (0.06, 0.09, 0.14, 0.16, 0.28, 0.16)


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
        db.query(Alert).filter(Alert.event_id.in_(ev_ids)).delete(synchronize_session=False)
        db.query(DegradationEvent).filter(DegradationEvent.id.in_(ev_ids)).delete(
            synchronize_session=False
        )
    db.query(NdviScene).filter(NdviScene.id.in_(scene_ids)).delete(synchronize_session=False)
    db.commit()


def test_single_alembic_head_and_compound_hazard_co_occurrence_scoring(
    tmp_path: Path,
) -> None:
    backend_root = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(backend_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_root / "alembic"))
    script = ScriptDirectory.from_config(alembic_cfg)
    heads = script.get_heads()
    assert len(heads) == 1
    assert heads[0] == "f1a4b9c8d2e7"

    rev = script.get_revision("f1a4b9c8d2e7")
    assert rev is not None and rev.down_revision == "e5f9c2d4a8b1"

    mig_path = (
        backend_root
        / "alembic"
        / "versions"
        / "f1a4b9c8d2e7_add_compound_hazard_and_evidence_fields.py"
    )
    spec = importlib.util.spec_from_file_location("mig_f1a4b9c8d2e7", mig_path)
    assert spec is not None and spec.loader is not None
    mig_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig_mod)

    db_path = tmp_path / "alembic_stage4.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE degradation_events (id INTEGER PRIMARY KEY, scene_id INTEGER NOT NULL)"
                )
            )
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                mig_mod.upgrade()
            cols = {col["name"] for col in inspect(conn).get_columns("degradation_events")}
            assert {
                "slope_deg",
                "elevation_m",
                "rainfall_7d_mm",
                "rainfall_30d_mm",
                "compound_hazard_score",
                "thermal_hotspot_detected",
                "embedding_drift_score",
                "evidence_image_path",
            }.issubset(cols)
            with Operations.context(ctx):
                mig_mod.downgrade()
            cols_after = {col["name"] for col in inspect(conn).get_columns("degradation_events")}
            assert "compound_hazard_score" not in cols_after
    finally:
        engine.dispose()

    assert "co-occurrence" in COMPOUND_HAZARD_CO_OCCURRENCE_NOTE.lower()
    assert "not establish causal" in COMPOUND_HAZARD_CO_OCCURRENCE_NOTE.lower()

    low = compute_compound_hazard_score(hectares_lost=1.0, slope_deg=None, rainfall_7d_mm=None)
    mid = compute_compound_hazard_score(hectares_lost=1.0, slope_deg=15.0, rainfall_7d_mm=60.0)
    high = compute_compound_hazard_score(hectares_lost=10.0, slope_deg=30.0, rainfall_7d_mm=180.0)
    saturated = compute_compound_hazard_score(
        hectares_lost=100.0, slope_deg=60.0, rainfall_7d_mm=500.0
    )

    assert 0.0 <= low < mid < high <= 1.0
    assert saturated == pytest.approx(1.0)
    assert compute_compound_hazard_score(hectares_lost=0.0, slope_deg=0.0, rainfall_7d_mm=0.0) == 0.0


def test_stage4_persistence_evidence_png_api_and_retention_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raster_root = tmp_path / "rasters"
    raster_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(raster_root))
    monkeypatch.setattr(
        ml_persistence,
        "_resolve_water_mask_path",
        lambda *, raster=None, water_mask_path=None: None,
    )

    height, width = 20, 40
    transform = Affine.translation(121.140, 14.940) @ Affine.scale(0.0001, -0.0001)
    hist = _make_7band_stack(height, width, qa_default=4.0)
    curr = _make_7band_stack(height, width, qa_default=4.0)
    _paint_clearing(curr, slice(4, 12), slice(10, 18))

    tag = uuid4().hex[:8]
    curr_path = raster_root / f"angat_sentinel-2_2025-05-01_2025-05-20_{tag}.tif"
    hist_path = raster_root / f"angat_sentinel-2_2024-05-01_2024-05-20_{tag}.tif"
    _write_geotiff(curr_path, curr, transform)
    _write_geotiff(hist_path, hist, transform)

    supplied_signals = {
        "watershed_precipitation": {"rainfall_7d_mm": 112.5, "rainfall_30d_mm": 340.0},
        "candidates": [
            {
                "elevation_m": 284.2,
                "slope_deg": 21.8,
                "rainfall_7d_mm": 112.5,
                "rainfall_30d_mm": 340.0,
                "thermal_hotspot_detected": True,
                "firms_max_brightness": 329.4,
                "embedding_drift_score": 0.42,
            }
        ],
    }

    db = SessionLocal()
    created_scene_ids: list[int] = []
    try:
        scene = ml_persistence.persist_downloaded_scene(
            db,
            raster_path=str(curr_path),
            capture_date=datetime(2025, 5, 20, 9, 0, 0),
            source="sentinel-2",
            cloud_cover_pct=5.0,
            historical_raster_path=str(hist_path),
            historical_source="sentinel-2",
            min_pixel_area=20,
            correlate_alerts=True,
            compound_signals=supplied_signals,
        )
        created_scene_ids.append(scene.id)

        events = db.query(DegradationEvent).filter(DegradationEvent.scene_id == scene.id).all()
        assert len(events) == 1
        ev = events[0]
        assert ev.elevation_m == pytest.approx(284.2)
        assert ev.slope_deg == pytest.approx(21.8)
        assert ev.rainfall_7d_mm == pytest.approx(112.5)
        assert ev.rainfall_30d_mm == pytest.approx(340.0)
        assert ev.thermal_hotspot_detected is True
        assert ev.embedding_drift_score == pytest.approx(0.42)
        expected_hazard = compute_compound_hazard_score(
            hectares_lost=ev.hectares_lost,
            slope_deg=21.8,
            rainfall_7d_mm=112.5,
        )
        assert ev.compound_hazard_score == pytest.approx(expected_hazard)

        assert ev.evidence_image_path is not None
        png_path = Path(ev.evidence_image_path)
        assert png_path.is_file()
        assert raster_root.resolve() in png_path.resolve().parents
        png_bytes = png_path.read_bytes()
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        width_px, height_px = struct.unpack("!II", png_bytes[16:24])
        assert width_px == 268 and height_px == 296

        scene_meta = json.loads(Path(f"{curr_path}.metadata.json").read_text(encoding="utf-8"))
        assert "co-occurrence" in scene_meta["compound_hazard_co_occurrence_note"].lower()

        # Verify Event API exposes Stage 4 fields + evidence PNG download
        client = TestClient(app)
        login_res = client.post(
            "/auth/login",
            json={"email": "pdrrmo@tanaw.gov.ph", "password": "Tanaw@2026!"},
        )
        assert login_res.status_code == 200
        headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

        detail_res = client.get(f"/events/{ev.id}", headers=headers)
        assert detail_res.status_code == 200
        detail_json = detail_res.json()
        assert detail_json["slope_deg"] == pytest.approx(21.8)
        assert detail_json["rainfall_7d_mm"] == pytest.approx(112.5)
        assert detail_json["compound_hazard_score"] == pytest.approx(expected_hazard)
        assert detail_json["thermal_hotspot_detected"] is True
        assert detail_json["embedding_drift_score"] == pytest.approx(0.42)
        assert detail_json["evidence_image_path"] == str(png_path)

        png_res = client.get(f"/events/{ev.id}/evidence", headers=headers)
        assert png_res.status_code == 200
        assert png_res.headers["content-type"] == "image/png"
        assert png_res.content[:8] == b"\x89PNG\r\n\x1a\n"

        # Retention cleanup protects active evidence PNG while expiring orphan old PNGs
        orphan_png = raster_root / "angat_sentinel-2_2020-01-01_2020-01-20.tif.event-999.evidence.png"
        orphan_png.write_bytes(png_bytes)
        future_now = datetime(2030, 1, 1)
        cleanup = raster_storage.cleanup_old_rasters(
            db,
            storage_root=raster_root,
            retention_days=90,
            now=future_now,
        )
        assert png_path.is_file()
        assert not orphan_png.is_file()
        assert str(orphan_png) in cleanup["deleted_paths"]
    finally:
        _cleanup_scene_rows(db, created_scene_ids)
        db.close()


def test_webhook_payloads_include_stage4_signals_across_formats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = SessionLocal()
    created_scene_ids: list[int] = []
    sent: list[tuple[str, dict[str, Any]]] = []

    def _fake_post(url: str, *, json: dict[str, Any], timeout: float):
        sent.append((url, json))

        class _Resp:
            status_code = 200

            def raise_for_status(self) -> None:
                return None

        return _Resp()

    monkeypatch.setattr("app.services.notification_dispatcher.httpx.post", _fake_post)

    try:
        raster_file = tmp_path / "angat_s2_webhook.tif"
        raster_file.write_bytes(b"stub")
        evidence_file = tmp_path / "angat_s2_webhook.tif.event-1.evidence.png"
        evidence_file.write_bytes(b"\x89PNG\r\n\x1a\n")

        scene = NdviScene(
            capture_date=datetime(2025, 6, 1, 9, 0, 0),
            source="sentinel-2",
            cloud_cover_pct=4.0,
            geometry=from_shape(box(121.13, 14.93, 121.16, 14.96), srid=4326),
            raster_ref=str(raster_file),
        )
        db.add(scene)
        db.flush()
        created_scene_ids.append(scene.id)

        ev = DegradationEvent(
            scene_id=scene.id,
            geometry=from_shape(box(121.14, 14.94, 121.145, 14.945), srid=4326),
            hectares_lost=6.25,
            ndvi_delta=-0.48,
            detector_layer=DetectorLayer.BOTH,
            confidence_score=0.91,
            status=EventStatus.NEW,
            reviewed=False,
            slope_deg=26.4,
            elevation_m=310.0,
            rainfall_7d_mm=134.0,
            rainfall_30d_mm=410.0,
            compound_hazard_score=0.5735,
            thermal_hotspot_detected=True,
            embedding_drift_score=0.3812,
            evidence_image_path=str(evidence_file),
        )
        db.add(ev)
        db.commit()

        result = dispatch_scheduled_degradation_alerts(
            db,
            scene=scene,
            trigger_source="scheduled_yoy",
            webhook_url="https://example.invalid/webhook",
        )
        assert result["dispatched"] is True
        assert len(sent) == 1
        generic_payload = sent[0][1]
        assert "co-occurrence" in generic_payload["co_occurrence_note"].lower()
        event_out = generic_payload["events"][0]
        assert event_out["slope_deg"] == pytest.approx(26.4)
        assert event_out["rainfall_7d_mm"] == pytest.approx(134.0)
        assert event_out["compound_hazard_score"] == pytest.approx(0.5735)
        assert event_out["thermal_hotspot_detected"] is True
        assert event_out["embedding_drift_score"] == pytest.approx(0.3812)
        assert event_out["evidence_image_path"] == str(evidence_file)

        discord_payload = build_webhook_payload(
            "discord",
            scene=scene,
            trigger_source="scheduled_yoy",
            events=[event_out],
            scene_meta={"quality_warnings": [], "fallback_used": False, "usable_coverage_pct": 95.0},
        )
        discord_val = discord_payload["embeds"][0]["fields"][0]["value"]
        assert "compound_hazard_score" in discord_val
        assert "26.40" in discord_val
        assert "134.00" in discord_val
        assert str(evidence_file) in discord_val

        slack_payload = build_webhook_payload(
            "slack",
            scene=scene,
            trigger_source="scheduled_yoy",
            events=[event_out],
            scene_meta={"quality_warnings": [], "fallback_used": False, "usable_coverage_pct": 95.0},
        )
        assert "0.3812" in slack_payload["text"]
        assert str(evidence_file) in slack_payload["text"]
    finally:
        _cleanup_scene_rows(db, created_scene_ids)
        db.close()
