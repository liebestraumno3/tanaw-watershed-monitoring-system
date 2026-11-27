"""Stage 3 Step 2 tests: cloud-blindness telemetry and outbound webhook dispatch."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
from rasterio.transform import Affine
from shapely.geometry import box
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.core.enums import DetectorLayer, EventStatus, Municipality, ProcessingStatus
from app.db.base import Base
from app.db.session import SessionLocal, setup_sqlite_spatial
from app.main import app
from app.models.models import Alert, DegradationEvent, NdviScene, ProcessingJob
from app.schemas.scenes import SceneOut
from app.services import ml_persistence, notification_dispatcher, scene_jobs
from app.services.ml_persistence import (
    _ensure_ml_importable,
    build_scene_processing_metadata,
    persist_downloaded_scene,
    read_scene_metadata,
)
from app.services.notification_dispatcher import (
    detect_webhook_format,
    dispatch_scheduled_degradation_alerts,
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


def _cleanup_scene_and_job_rows(db, scene_ids: list[int], job_ids: list[str] | None = None) -> None:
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


# ---------------------------------------------------------------------------
# 1. Cloud-Blindness Telemetry & SceneOut Schema
# ---------------------------------------------------------------------------


def test_cloud_blindness_metadata_separates_low_coverage_from_fallback() -> None:
    low_meta = build_scene_processing_metadata(
        "sentinel-2",
        scene_metadata={
            "selected_source": "sentinel-2",
            "imagery_mode": "sentinel2_median_composite",
            "fallback_used": False,
            "fallback_reasons": [],
            "quality_warnings": [],
        },
        usable_coverage_pct=18.25,
    )
    assert low_meta["usable_coverage_pct"] == 18.25
    assert low_meta["low_usable_coverage"] is True
    assert low_meta["fallback_used"] is False
    assert low_meta["fallback_reasons"] == []
    assert any("low_usable_coverage" in w for w in low_meta["quality_warnings"])
    assert any("18.25%" in w for w in low_meta["quality_warnings"])

    healthy_meta = build_scene_processing_metadata(
        "sentinel-2",
        usable_coverage_pct=25.0,
    )
    assert healthy_meta["usable_coverage_pct"] == 25.0
    assert healthy_meta["low_usable_coverage"] is False
    assert healthy_meta["fallback_used"] is False
    assert healthy_meta["quality_warnings"] == []

    legacy_meta = read_scene_metadata(None, source="sentinel-2")
    assert legacy_meta["usable_coverage_pct"] is None
    assert legacy_meta["low_usable_coverage"] is False

    # Backward-compatible SceneOut defaults
    compat_out = SceneOut(
        id=1,
        capture_date=datetime(2026, 2, 1),
        source="sentinel-2",
        cloud_cover_pct=5.0,
        raster_ref="mock://compat",
        processing_status="complete",
    )
    assert compat_out.usable_coverage_pct is None
    assert compat_out.low_usable_coverage is False


def test_persist_downloaded_scene_computes_watershed_coverage_even_when_unclipped_and_exposes_scenes_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_ml_importable()
    from ingestion.fetch_scenes import build_acquisition_metadata

    # Raster spans west of watershed (cols 0..14) and inside watershed (cols 25..59)
    height, width = 24, 60
    transform = Affine.translation(120.950, 14.960) @ Affine.scale(0.002, -0.002)

    hist = _make_7band_stack(height, width, qa_default=4.0)
    curr = _make_7band_stack(height, width, qa_default=9.0)  # Mostly dense cloud (SCL=9)
    # Keep a 10x10 clearing inside the watershed clear (SCL=4); after 2px cloud halo
    # dilation a 6x6 (36px) patch minus 1 NaN pixel (35px >= min_pixel_area=20) survives,
    # keeping usable watershed coverage well below 25%.
    _paint_clearing(curr, slice(5, 15), slice(35, 45))
    curr[6, 5:15, 35:45] = 4.0
    curr[2, 7, 37] = np.nan

    tag = uuid4().hex[:8]
    curr_low_path = tmp_path / f"low_cov_{tag}.tif"
    hist_path = tmp_path / f"hist_{tag}.tif"
    _write_geotiff(curr_low_path, curr, transform)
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
        # Even with clip_to_watershed=False, watershed coverage is computed and propagated
        scene_low = persist_downloaded_scene(
            db,
            raster_path=str(curr_low_path),
            capture_date=datetime(2026, 7, 15),
            source="sentinel-2",
            cloud_cover_pct=85.0,
            historical_raster_path=str(hist_path),
            historical_source="sentinel-2",
            min_pixel_area=20,
            clip_to_watershed=False,
            correlate_alerts=False,
            scene_metadata=s2_meta,
            historical_metadata=s2_meta,
        )
        created_scene_ids.append(scene_low.id)

        meta_low = read_scene_metadata(scene_low.raster_ref, scene_low.source)
        assert meta_low["usable_coverage_pct"] is not None
        assert 0.0 < meta_low["usable_coverage_pct"] < 25.0
        assert meta_low["low_usable_coverage"] is True
        assert meta_low["fallback_used"] is False
        assert any("low_usable_coverage" in w for w in meta_low["quality_warnings"])

        events_low = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.scene_id == scene_low.id)
            .all()
        )
        assert len(events_low) >= 1
        assert events_low[0].feature_snapshot["usable_coverage_pct"] == pytest.approx(
            meta_low["usable_coverage_pct"]
        )

        # Verify /scenes API exposes usable_coverage_pct and low_usable_coverage
        client = TestClient(app)
        login_res = client.post(
            "/auth/login",
            json={"email": "pdrrmo@tanaw.gov.ph", "password": "Tanaw@2026!"},
        )
        assert login_res.status_code == 200
        headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}
        scenes_res = client.get("/scenes", headers=headers)
        assert scenes_res.status_code == 200
        matched = [row for row in scenes_res.json() if row["id"] == scene_low.id]
        assert len(matched) == 1
        assert matched[0]["usable_coverage_pct"] == pytest.approx(
            meta_low["usable_coverage_pct"]
        )
        assert matched[0]["low_usable_coverage"] is True
        assert matched[0]["fallback_used"] is False
        assert any("low_usable_coverage" in w for w in matched[0]["quality_warnings"])
    finally:
        _cleanup_scene_and_job_rows(db, created_scene_ids)
        db.close()


# ---------------------------------------------------------------------------
# 2. Outbound Webhook Dispatcher & Scene Job Integration
# ---------------------------------------------------------------------------


def test_webhook_format_detection() -> None:
    assert (
        detect_webhook_format("https://discord.com/api/webhooks/12345/secret-token")
        == "discord"
    )
    assert (
        detect_webhook_format("https://discordapp.com/api/webhooks/12345/secret-token")
        == "discord"
    )
    assert (
        detect_webhook_format("https://hooks.slack.com/services/T000/B000/XXXX")
        == "slack"
    )
    assert detect_webhook_format("https://alerts.bulacan.gov.ph/tanaw/hook") == "generic"


def test_dispatcher_gating_payload_formats_and_error_resilience(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "dispatch.db")
    try:
        with SessionFactory() as db:
            raster_path = tmp_path / "scene_2026_08.tif"
            raster_path.write_bytes(b"placeholder")
            Path(f"{raster_path}.metadata.json").write_text(
                json.dumps(
                    {
                        "selected_source": "sentinel-2",
                        "imagery_mode": "sentinel2_median_composite",
                        "fallback_used": False,
                        "usable_coverage_pct": 14.5,
                        "quality_warnings": [],
                    }
                ),
                encoding="utf-8",
            )
            scene = NdviScene(
                capture_date=datetime(2026, 8, 15, 10, 0, 0),
                source="sentinel-2",
                cloud_cover_pct=78.0,
                geometry=from_shape(box(121.10, 14.90, 121.20, 15.00), srid=4326),
                raster_ref=str(raster_path),
                processing_status=ProcessingStatus.COMPLETE,
            )
            db.add(scene)
            db.flush()

            # Event 1: BOTH with Alert.municipality=DRT and feature_snapshot rf_probability
            ev_both_1 = DegradationEvent(
                scene_id=scene.id,
                geometry=from_shape(box(121.14, 15.02, 121.15, 15.03), srid=4326),
                hectares_lost=3.25,
                ndvi_delta=-0.48,
                detector_layer=DetectorLayer.BOTH,
                confidence_score=0.80,
                status=EventStatus.NEW,
                reviewed=False,
                feature_snapshot={"rf_probability": 0.9175},
            )
            # Event 2: BOTH without Alert -> resolves municipality via geometry (San Jose del Monte)
            # and falls back to event.confidence_score since rf_probability is None
            ev_both_2 = DegradationEvent(
                scene_id=scene.id,
                geometry=from_shape(box(121.02, 14.78, 121.03, 14.79), srid=4326),
                hectares_lost=1.75,
                ndvi_delta=-0.35,
                detector_layer=DetectorLayer.BOTH,
                confidence_score=0.865,
                status=EventStatus.NEW,
                reviewed=False,
                feature_snapshot={"rf_probability": None},
            )
            # Event 3: RULE_BASED only -> must be ignored by dispatcher
            ev_rule = DegradationEvent(
                scene_id=scene.id,
                geometry=from_shape(box(121.15, 14.92, 121.16, 14.93), srid=4326),
                hectares_lost=9.99,
                ndvi_delta=-0.22,
                detector_layer=DetectorLayer.RULE_BASED,
                confidence_score=0.65,
                status=EventStatus.NEW,
                reviewed=False,
                feature_snapshot={"rf_probability": 0.41},
            )
            db.add_all([ev_both_1, ev_both_2, ev_rule])
            db.flush()

            alert_1 = Alert(
                event_id=ev_both_1.id,
                municipality=Municipality.DRT,
                severity="watch",
                generated_at=datetime(2026, 8, 15, 10, 0, 0),
                correlated_dam_ids=[],
                correlated_flood_ids=[],
            )
            db.add(alert_1)
            db.commit()

            posted_calls: list[dict[str, Any]] = []

            class _FakeResponse:
                def __init__(self, status_code: int = 200) -> None:
                    self.status_code = status_code
                    self.raise_called = False

                def raise_for_status(self) -> None:
                    self.raise_called = True
                    if self.status_code >= 400:
                        req = httpx.Request("POST", "https://example.invalid")
                        resp = httpx.Response(self.status_code, request=req)
                        raise httpx.HTTPStatusError("HTTP error", request=req, response=resp)

            def fake_post(url: str, *, json: dict[str, Any], timeout: float):
                resp = _FakeResponse(200)
                posted_calls.append({"url": url, "json": json, "timeout": timeout, "resp": resp})
                return resp

            monkeypatch.setattr(httpx, "post", fake_post)

            # 1. Unset ALERT_WEBHOOK_URL -> zero HTTP calls, webhook_not_configured
            monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
            res_unset = dispatch_scheduled_degradation_alerts(
                db,
                scene=scene,
                trigger_source="scheduled_yoy",
            )
            assert res_unset["dispatched"] is False
            assert res_unset["reason"] == "webhook_not_configured"
            assert res_unset["event_count"] == 2
            assert posted_calls == []

            # 2. Manual trigger -> zero HTTP calls even with ALERT_WEBHOOK_URL configured
            monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://alerts.example.org/hook")
            res_manual = dispatch_scheduled_degradation_alerts(
                db,
                scene=scene,
                trigger_source="manual",
            )
            assert res_manual["dispatched"] is False
            assert res_manual["reason"] == "non_scheduled_trigger"
            assert posted_calls == []

            # 3. Generic JSON dispatch via dynamic env var (cold_start_backfill)
            res_generic = dispatch_scheduled_degradation_alerts(
                db,
                scene=scene,
                trigger_source="cold_start_backfill",
            )
            assert res_generic["dispatched"] is True
            assert res_generic["format"] == "generic"
            assert res_generic["event_count"] == 2
            assert len(posted_calls) == 1
            generic_call = posted_calls[-1]
            assert generic_call["timeout"] == 15.0
            assert generic_call["resp"].raise_called is True
            g_payload = generic_call["json"]
            assert g_payload["usable_coverage_pct"] == 14.5
            assert g_payload["low_usable_coverage"] is True
            assert g_payload["fallback_used"] is False
            assert any("low_usable_coverage" in w for w in g_payload["quality_warnings"])
            assert len(g_payload["events"]) == 2
            assert g_payload["events"][0]["municipality"] == "drt"
            assert g_payload["events"][0]["hectares_lost"] == pytest.approx(3.25)
            assert g_payload["events"][0]["rf_confidence"] == pytest.approx(0.9175)
            assert g_payload["events"][1]["municipality"] == "san_jose_del_monte"
            assert g_payload["events"][1]["hectares_lost"] == pytest.approx(1.75)
            assert g_payload["events"][1]["rf_confidence"] == pytest.approx(0.865)

            # 4. Discord webhook payload
            monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://discord.com/api/webhooks/111/tok")
            res_discord = dispatch_scheduled_degradation_alerts(
                db,
                scene=scene,
                trigger_source="scheduled_yoy",
            )
            assert res_discord["dispatched"] is True
            assert res_discord["format"] == "discord"
            d_payload = posted_calls[-1]["json"]
            assert "embeds" in d_payload and len(d_payload["embeds"]) == 1
            d_text = json.dumps(d_payload)
            assert "drt" in d_text
            assert "san_jose_del_monte" in d_text
            assert "3.25" in d_text
            assert "1.75" in d_text
            assert "0.9175" in d_text
            assert "0.865" in d_text
            assert "14.50%" in d_text
            assert "fallback_used: False" in d_text
            assert "low_usable_coverage" in d_text
            assert "9.99" not in d_text  # RULE_BASED event excluded

            # 5. Slack webhook payload
            monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://hooks.slack.com/services/T1/B1/S1")
            res_slack = dispatch_scheduled_degradation_alerts(
                db,
                scene=scene,
                trigger_source="scheduled_yoy",
            )
            assert res_slack["dispatched"] is True
            assert res_slack["format"] == "slack"
            s_payload = posted_calls[-1]["json"]
            assert "text" in s_payload and "blocks" in s_payload
            s_text = json.dumps(s_payload)
            assert "drt" in s_text
            assert "san_jose_del_monte" in s_text
            assert "3.25" in s_text
            assert "0.9175" in s_text
            assert "14.50%" in s_text
            assert "low_usable_coverage" in s_text

            # 6. HTTP 500 error caught cleanly after retries and logged without raising
            def failing_post(url: str, *, json: dict[str, Any], timeout: float):
                return _FakeResponse(500)

            monkeypatch.setattr(httpx, "post", failing_post)
            monkeypatch.setattr(notification_dispatcher.time, "sleep", lambda _secs: None)
            with caplog.at_level(logging.WARNING):
                res_err = dispatch_scheduled_degradation_alerts(
                    db,
                    scene=scene,
                    trigger_source="scheduled_yoy",
                )
            assert res_err["dispatched"] is False
            assert res_err["reason"] == "dispatch_error"
            assert "HTTP error" in res_err["error"]
            assert any("Outbound webhook dispatch failed" in r.message for r in caplog.records)

            # 7. Scene with only RULE_BASED events makes zero HTTP calls
            scene_rb = NdviScene(
                capture_date=datetime(2026, 8, 20, 10, 0, 0),
                source="sentinel-2",
                cloud_cover_pct=5.0,
                geometry=from_shape(box(121.10, 14.90, 121.20, 15.00), srid=4326),
                raster_ref=str(tmp_path / "rb_only.tif"),
                processing_status=ProcessingStatus.COMPLETE,
            )
            db.add(scene_rb)
            db.flush()
            db.add(
                DegradationEvent(
                    scene_id=scene_rb.id,
                    geometry=from_shape(box(121.14, 14.94, 121.15, 14.95), srid=4326),
                    hectares_lost=1.0,
                    ndvi_delta=-0.20,
                    detector_layer=DetectorLayer.RULE_BASED,
                    confidence_score=0.65,
                    status=EventStatus.NEW,
                    reviewed=False,
                )
            )
            db.commit()
            calls_before = len(posted_calls)
            res_rb = dispatch_scheduled_degradation_alerts(
                db,
                scene=scene_rb,
                trigger_source="scheduled_yoy",
                webhook_url="https://hooks.slack.com/services/T1/B1/S1",
            )
            assert res_rb["dispatched"] is False
            assert res_rb["reason"] == "no_qualifying_events"
            assert len(posted_calls) == calls_before
    finally:
        engine.dispose()


def test_run_real_scene_job_dispatches_for_scheduled_and_stays_complete_on_webhook_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_ml_importable()
    from ingestion import fetch_scenes

    storage_root = tmp_path / "job_rasters"
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(storage_root))
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://discord.com/api/webhooks/999/xyz")

    height, width = 20, 40
    transform = Affine.translation(121.140, 14.940) @ Affine.scale(0.0001, -0.0001)
    hist = _make_7band_stack(height, width, qa_default=4.0)
    curr = _make_7band_stack(height, width, qa_default=4.0)
    _paint_clearing(curr, slice(4, 12), slice(10, 18))

    def fake_query_scenes(query):
        return {"source": "sentinel-2", "count": 2}

    def fake_download(query, path, **kwargs):
        dest = Path(path)
        stack = hist if query.date_start == "2025-02-01" else curr
        _write_geotiff(dest, stack, transform)
        return dest, {
            "selected_source": "sentinel-2",
            "scene_count": 2,
            "composite_used": True,
        }

    monkeypatch.setattr(fetch_scenes, "query_scenes", fake_query_scenes)
    monkeypatch.setattr(fetch_scenes, "download_composite_scene_with_metadata", fake_download)
    monkeypatch.setattr(
        fetch_scenes,
        "fetch_jrc_max_extent_mask",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(
        ml_persistence,
        "_resolve_water_mask_path",
        lambda *, raster=None, water_mask_path=None: None,
    )

    webhook_posts: list[dict[str, Any]] = []

    def fake_httpx_post(url: str, *, json: dict[str, Any], timeout: float):
        webhook_posts.append({"url": url, "json": json, "timeout": timeout})
        req = httpx.Request("POST", url)
        return httpx.Response(503, request=req)

    monkeypatch.setattr(httpx, "post", fake_httpx_post)
    monkeypatch.setattr(notification_dispatcher.time, "sleep", lambda _secs: None)

    db = SessionLocal()
    created_scene_ids: list[int] = []
    created_job_ids: list[str] = []
    try:
        # Scheduled YoY job: even when webhook returns 503 (3 retry attempts), job stays COMPLETE
        sched_job, _ = scene_jobs.enqueue_processing_job(
            db,
            date_start="2026-02-01",
            date_end="2026-02-15",
            historical_date_start="2025-02-01",
            historical_date_end="2025-03-01",
            cloud_pct=20.0,
            min_pixel_area=20,
            trigger_source="scheduled_yoy",
        )
        created_job_ids.append(sched_job.id)
        scene_jobs.run_real_scene_job(sched_job.id, db=db)

        db.expire_all()
        refreshed = db.query(ProcessingJob).filter(ProcessingJob.id == sched_job.id).first()
        assert refreshed is not None
        assert refreshed.status == ProcessingStatus.COMPLETE
        assert refreshed.error_message is None
        assert refreshed.scene_id is not None
        created_scene_ids.append(refreshed.scene_id)
        assert len(webhook_posts) == 3
        assert webhook_posts[0]["url"] == "https://discord.com/api/webhooks/999/xyz"

        # Repeat scheduled scan over identical clearing within 60 days is spatially
        # deduplicated -> zero new DegradationEvent rows on scene_id -> zero webhook posts
        dedup_job, _ = scene_jobs.enqueue_processing_job(
            db,
            date_start="2026-02-20",
            date_end="2026-03-05",
            historical_date_start="2025-02-01",
            historical_date_end="2025-03-01",
            cloud_pct=20.0,
            min_pixel_area=20,
            trigger_source="scheduled_yoy",
        )
        created_job_ids.append(dedup_job.id)
        scene_jobs.run_real_scene_job(dedup_job.id, db=db)
        db.expire_all()
        dedup_refreshed = (
            db.query(ProcessingJob).filter(ProcessingJob.id == dedup_job.id).first()
        )
        assert dedup_refreshed is not None
        assert dedup_refreshed.status == ProcessingStatus.COMPLETE
        if dedup_refreshed.scene_id is not None:
            created_scene_ids.append(dedup_refreshed.scene_id)
            dedup_events = (
                db.query(DegradationEvent)
                .filter(DegradationEvent.scene_id == dedup_refreshed.scene_id)
                .all()
            )
            assert dedup_events == []
        assert len(webhook_posts) == 3

        # Even if dispatcher itself throws unexpectedly, job stays COMPLETE
        def exploding_dispatcher(*args, **kwargs):
            raise RuntimeError("unexpected dispatcher crash")

        monkeypatch.setattr(
            notification_dispatcher,
            "dispatch_scheduled_degradation_alerts",
            exploding_dispatcher,
        )
        sched_job_2, _ = scene_jobs.enqueue_processing_job(
            db,
            date_start="2026-03-01",
            date_end="2026-03-15",
            historical_date_start="2025-02-01",
            historical_date_end="2025-03-01",
            cloud_pct=20.0,
            min_pixel_area=20,
            trigger_source="cold_start_backfill",
        )
        created_job_ids.append(sched_job_2.id)
        scene_jobs.run_real_scene_job(sched_job_2.id, db=db)

        db.expire_all()
        refreshed_2 = db.query(ProcessingJob).filter(ProcessingJob.id == sched_job_2.id).first()
        assert refreshed_2 is not None
        assert refreshed_2.status == ProcessingStatus.COMPLETE
        assert refreshed_2.error_message is None
        if refreshed_2.scene_id is not None:
            created_scene_ids.append(refreshed_2.scene_id)
    finally:
        _cleanup_scene_and_job_rows(db, created_scene_ids, created_job_ids)
        db.close()


def test_env_example_and_docker_compose_document_alert_webhook_url() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    env_example = (repo_root / "backend" / ".env.example").read_text(encoding="utf-8")
    assert "ALERT_WEBHOOK_URL=" in env_example

    compose_text = (repo_root / "docker-compose.yml").read_text(encoding="utf-8")
    assert compose_text.count("ALERT_WEBHOOK_URL: ${ALERT_WEBHOOK_URL:-}") >= 2
