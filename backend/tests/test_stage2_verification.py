"""Comprehensive Stage 2 end-to-end verification tests.

Covers:
1. Idempotent zero-seed reference bootstrap and single-admin creation/preservation.
2. Stale-job watchdog recovery, max_retries=3 cutoff, and raster retention pruning.
3. Rolling YoY window calculation, cold-start backfill, scheduled YoY scans,
   POST /scenes/real-process queueing vs. run_inline=true, and worker cycle execution.
"""
from __future__ import annotations

import inspect
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
from rasterio.transform import Affine
from shapely.geometry import box
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app import bootstrap as bootstrap_module
from app import main as main_module
from app import worker as worker_module
from app.api.routers import scenes as scenes_router
from app.core.enums import Office, ProcessingStatus
from app.core.security import hash_password, verify_password
from app.db.base import Base
from app.db.session import SessionLocal, setup_sqlite_spatial
from app.models.models import (
    Alert,
    DamLevel,
    DegradationEvent,
    FloodReport,
    MunicipalityBoundary,
    NdviScene,
    ProcessingJob,
    User,
    WatershedBoundary,
)
from app.services import ml_persistence, raster_storage, scene_jobs


def _create_isolated_session_factory(
    db_path: Path,
    *,
    create_tables: bool = True,
) -> tuple[Any, sessionmaker]:
    """Create an isolated SQLite + spatial test engine and sessionmaker."""
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    event.listen(engine, "connect", setup_sqlite_spatial)
    if create_tables:
        Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return engine, factory


def _touch_with_age(path: Path, *, now: datetime, age_days: int) -> Path:
    """Create a test file and set its mtime to ``now - age_days``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"stage2-test-raster-bytes")
    ts = (now - timedelta(days=age_days)).timestamp()
    os.utime(path, (ts, ts))
    return path


def _write_7band_geotiff(path: Path) -> None:
    """Write a minimal valid 7-band GeoTIFF inside Angat Watershed."""
    height, width = 16, 16
    stack = np.zeros((7, height, width), dtype=np.float32)
    forest = (0.03, 0.05, 0.04, 0.42, 0.14, 0.06)
    for idx, val in enumerate(forest):
        stack[idx, :, :] = val
    stack[6, :, :] = 4.0
    transform = Affine.translation(121.140, 14.940) @ Affine.scale(0.0001, -0.0001)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=7,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(stack)


def _patch_mock_ingestion_and_persistence(
    monkeypatch: pytest.MonkeyPatch,
    *,
    call_log: list[str] | None = None,
) -> None:
    """Monkeypatch Earth Engine fetch_scenes and persist_downloaded_scene for deterministic tests."""
    ml_persistence._ensure_ml_importable()
    from ingestion import fetch_scenes

    def fake_query_scenes(query: Any) -> dict[str, Any]:
        if call_log is not None:
            call_log.append(f"query:{query.date_start}:{query.date_end}")
        return {"source": "sentinel-2", "count": 2}

    def fake_download(query: Any, path: str | Path, **kwargs: Any) -> tuple[Path, dict[str, Any]]:
        dest = Path(path)
        if call_log is not None:
            call_log.append(f"download:{dest.name}")
        _write_7band_geotiff(dest)
        return dest, {
            "selected_source": "sentinel-2",
            "scene_count": 2,
            "composite_used": True,
        }

    def fake_jrc_unavailable(*args: Any, **kwargs: Any) -> Path:
        raise RuntimeError("JRC offline in verification test")

    def fake_persist(db: Session, **kwargs: Any) -> NdviScene:
        if call_log is not None:
            call_log.append(f"persist:{Path(kwargs['raster_path']).name}")
        geom = from_shape(box(121.10, 14.90, 121.20, 15.00), srid=4326)
        scene = NdviScene(
            capture_date=kwargs["capture_date"],
            source=kwargs["source"],
            cloud_cover_pct=kwargs["cloud_cover_pct"],
            geometry=geom,
            raster_ref=kwargs["raster_path"],
            processing_status=ProcessingStatus.COMPLETE,
        )
        db.add(scene)
        db.commit()
        db.refresh(scene)
        return scene

    monkeypatch.setattr(fetch_scenes, "query_scenes", fake_query_scenes)
    monkeypatch.setattr(fetch_scenes, "download_composite_scene_with_metadata", fake_download)
    monkeypatch.setattr(fetch_scenes, "fetch_jrc_max_extent_mask", fake_jrc_unavailable)
    monkeypatch.setattr(ml_persistence, "persist_downloaded_scene", fake_persist)


def _assert_operational_tables_empty(db: Session) -> None:
    """Assert zero synthetic operational rows exist after production bootstrap."""
    assert db.query(NdviScene).count() == 0
    assert db.query(DegradationEvent).count() == 0
    assert db.query(Alert).count() == 0
    assert db.query(DamLevel).count() == 0
    assert db.query(FloodReport).count() == 0


# ---------------------------------------------------------------------------
# 1. Idempotent Zero-Seed Reference Bootstrap
# ---------------------------------------------------------------------------


def test_stage2_zero_seed_bootstrap_without_admin_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty DB receives reference boundaries only, zero users, and zero fake operational rows."""
    monkeypatch.delenv("BOOTSTRAP_ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_NAME", raising=False)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_OFFICE", raising=False)

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "zero_seed_no_admin.db")
    try:
        with SessionFactory() as db:
            summary = bootstrap_module.bootstrap_production_db(db)
            assert summary["municipality_boundaries_count"] == 3
            assert summary["admin_action"] == "skipped_missing_credentials"
            assert summary["admin_created"] is False
            assert summary["admin_user_id"] is None

            assert db.query(WatershedBoundary).count() == 1
            muns = {
                m.municipality.value if hasattr(m.municipality, "value") else str(m.municipality)
                for m in db.query(MunicipalityBoundary).all()
            }
            assert muns == {"norzagaray", "drt", "san_jose_del_monte"}
            assert db.query(User).count() == 0
            _assert_operational_tables_empty(db)
    finally:
        engine.dispose()


def test_stage2_bootstrap_admin_creation_password_verification_and_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bootstrap creates one verified admin when configured and never duplicates or overwrites."""
    admin_email = "bootstrap.admin@tanaw.gov.ph"
    admin_password = "BootstrapStrongPassword!2026"
    monkeypatch.setenv("BOOTSTRAP_ADMIN_EMAIL", admin_email)
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", admin_password)
    monkeypatch.setenv("BOOTSTRAP_ADMIN_NAME", "Bulacan Watershed Admin")
    monkeypatch.setenv("BOOTSTRAP_ADMIN_OFFICE", "pdrrmo")

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "zero_seed_admin.db")
    try:
        with SessionFactory() as db:
            first = bootstrap_module.bootstrap_production_db(db)
            assert first["admin_action"] == "created"
            assert first["admin_created"] is True

            assert db.query(WatershedBoundary).count() == 1
            assert db.query(MunicipalityBoundary).count() == 3
            assert db.query(User).count() == 1
            _assert_operational_tables_empty(db)

            admin = db.query(User).one()
            assert admin.email == admin_email
            assert admin.name == "Bulacan Watershed Admin"
            assert admin.office == Office.PDRRMO
            assert admin.role == "admin"
            assert verify_password(admin_password, admin.hashed_password) is True
            assert verify_password("wrong-password", admin.hashed_password) is False
            original_hash = admin.hashed_password

            # Repeated bootstrap calls with identical and changed env values stay strictly idempotent
            second = bootstrap_module.bootstrap_production_db(db)
            assert second["watershed_boundary_id"] == first["watershed_boundary_id"]
            assert second["admin_action"] == "skipped_existing_admin"
            assert second["admin_user_id"] == admin.id

            monkeypatch.setenv("BOOTSTRAP_ADMIN_EMAIL", "override.attempt@tanaw.gov.ph")
            monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", "OverridePassword!999")
            monkeypatch.setenv("BOOTSTRAP_ADMIN_NAME", "Overwritten Name")
            monkeypatch.setenv("BOOTSTRAP_ADMIN_OFFICE", "denr")
            third = bootstrap_module.bootstrap_production_db(db)
            assert third["admin_action"] == "skipped_existing_admin"
            assert third["admin_user_id"] == admin.id

            assert db.query(WatershedBoundary).count() == 1
            assert db.query(MunicipalityBoundary).count() == 3
            assert db.query(User).count() == 1
            db.refresh(admin)
            assert admin.email == admin_email
            assert admin.name == "Bulacan Watershed Admin"
            assert admin.office == Office.PDRRMO
            assert admin.hashed_password == original_hash
            assert verify_password(admin_password, admin.hashed_password) is True
            _assert_operational_tables_empty(db)
    finally:
        engine.dispose()


def test_stage2_bootstrap_preserves_preexisting_admin_when_env_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When another admin already exists, bootstrap neither adds nor overwrites admins."""
    monkeypatch.setenv("BOOTSTRAP_ADMIN_EMAIL", "new.bootstrap@tanaw.gov.ph")
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", "NewBootstrapPass!2026")

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "existing_admin.db")
    try:
        with SessionFactory() as db:
            existing = User(
                name="Original Admin",
                office=Office.DENR,
                municipality=None,
                email="original.admin@tanaw.gov.ph",
                role="admin",
                hashed_password=hash_password("OriginalSecret!2026"),
            )
            db.add(existing)
            db.commit()
            db.refresh(existing)
            original_hash = existing.hashed_password

            result = bootstrap_module.bootstrap_production_db(db)
            assert result["admin_action"] == "skipped_existing_admin"
            assert result["admin_created"] is False
            assert result["admin_user_id"] == existing.id

            assert db.query(WatershedBoundary).count() == 1
            assert db.query(MunicipalityBoundary).count() == 3
            assert db.query(User).count() == 1
            db.refresh(existing)
            assert existing.email == "original.admin@tanaw.gov.ph"
            assert existing.name == "Original Admin"
            assert existing.office == Office.DENR
            assert existing.hashed_password == original_hash
            assert verify_password("OriginalSecret!2026", existing.hashed_password) is True
            _assert_operational_tables_empty(db)
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 2. Stale-Job Watchdog & Raster Retention Pruning
# ---------------------------------------------------------------------------


def test_stage2_stale_job_watchdog_recovery_cleanup_and_max_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Watchdog resets hung jobs, preserves fresh/referenced files, and fails after max_retries=3."""
    monkeypatch.setenv("JOB_STALE_TIMEOUT_MINUTES", "30")
    storage_root = tmp_path / "watchdog_storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "watchdog_verify.db")

    now = datetime(2026, 11, 15, 12, 0, 0, tzinfo=timezone.utc)
    now_naive = now.replace(tzinfo=None)

    # Referenced and protected files
    referenced_scene_tif = storage_root / "angat_sentinel-2_2026-07-01_2026-07-20.tif"
    referenced_scene_tif.write_bytes(b"referenced-scene-tif")
    referenced_scene_ndvi = storage_root / "angat_sentinel-2_2026-07-01_2026-07-20.tif.ndvi.tif"
    referenced_scene_ndvi.write_bytes(b"referenced-scene-ndvi")
    jrc_mask = storage_root / "angat_jrc_max_extent.tif"
    jrc_mask.write_bytes(b"jrc-mask")
    fresh_active_part = storage_root / "angat_sentinel-2_2026-11-01_2026-11-15.tif.part"
    fresh_active_part.write_bytes(b"fresh-download-in-progress")

    # Unlinked stale raster + partial temp files that must be deleted
    stale_unlinked_tif = storage_root / "angat_sentinel-2_2026-09-01_2026-09-20.tif"
    stale_unlinked_tif.write_bytes(b"stale-unlinked-tif")
    stale_part = storage_root / "angat_sentinel-2_2026-09-01_2026-09-20.tif.abcd1234.part"
    stale_part.write_bytes(b"stale-part")
    stale_tmp = storage_root / "aborted-worker.tif.tmp"
    stale_tmp.write_bytes(b"stale-tmp")

    try:
        with SessionFactory() as db:
            db.add(
                NdviScene(
                    capture_date=datetime(2026, 7, 20),
                    source="sentinel-2",
                    cloud_cover_pct=4.0,
                    geometry=from_shape(box(121.0, 14.8, 121.2, 15.0), srid=4326),
                    raster_ref=str(referenced_scene_tif),
                    processing_status=ProcessingStatus.COMPLETE,
                )
            )
            stale_job, created = scene_jobs.enqueue_processing_job(
                db,
                date_start="2026-09-01",
                date_end="2026-09-20",
                trigger_source="manual",
            )
            assert created is True
            assert stale_job.max_retries == 3

            # Simulate worker claiming stale_job 45 minutes ago and hanging
            stale_job.status = ProcessingStatus.PROCESSING
            stale_job.started_at = now_naive - timedelta(minutes=45)
            stale_job.updated_at = now_naive - timedelta(minutes=45)

            # Fresh PROCESSING job started 10 minutes ago (< 30 min timeout)
            fresh_job = ProcessingJob(
                id="fresh-processing-job",
                idempotency_key="fresh-key",
                status=ProcessingStatus.PROCESSING,
                date_start="2026-11-01",
                date_end="2026-11-15",
                cloud_pct=20.0,
                min_pixel_area=20,
                retry_count=0,
                max_retries=3,
                started_at=now_naive - timedelta(minutes=10),
                updated_at=now_naive - timedelta(minutes=10),
                trigger_source="manual",
            )
            db.add(fresh_job)
            db.commit()

            # Stall 1 -> PENDING (retry_count=1), partial/unlinked files cleaned, referenced spared
            rec1 = scene_jobs.recover_stale_jobs(db, storage_root=storage_root, now=now)
            assert rec1["stale_timeout_minutes"] == 30
            assert rec1["stale_found"] == 1
            assert rec1["retried"] == 1
            assert rec1["failed"] == 0
            assert rec1["retried_job_ids"] == [stale_job.id]

            db.refresh(stale_job)
            db.refresh(fresh_job)
            assert stale_job.status == ProcessingStatus.PENDING
            assert stale_job.retry_count == 1
            assert stale_job.started_at is None
            assert fresh_job.status == ProcessingStatus.PROCESSING
            assert fresh_job.started_at == now_naive - timedelta(minutes=10)

            assert not stale_unlinked_tif.exists()
            assert not stale_part.exists()
            assert not stale_tmp.exists()
            assert referenced_scene_tif.exists()
            assert referenced_scene_ndvi.exists()
            assert jrc_mask.exists()
            assert fresh_active_part.exists()

            # Stalls 2 and 3 still transition back to PENDING up to max_retries=3
            for expected_retry in (2, 3):
                claimed = scene_jobs.claim_next_pending_job(db)
                assert claimed is not None and claimed.id == stale_job.id
                claimed.started_at = now_naive - timedelta(minutes=35)
                claimed.updated_at = now_naive - timedelta(minutes=35)
                db.commit()

                rec = scene_jobs.recover_stale_jobs(db, storage_root=storage_root, now=now)
                assert rec["retried"] == 1
                assert rec["failed"] == 0
                db.refresh(stale_job)
                assert stale_job.status == ProcessingStatus.PENDING
                assert stale_job.retry_count == expected_retry
                assert stale_job.started_at is None

            # Once retry_count == max_retries (3) and it stalls again -> FAILED (no infinite loop)
            claimed_final = scene_jobs.claim_next_pending_job(db)
            assert claimed_final is not None and claimed_final.id == stale_job.id
            claimed_final.started_at = now_naive - timedelta(minutes=31)
            claimed_final.updated_at = now_naive - timedelta(minutes=31)
            db.commit()

            rec_final = scene_jobs.recover_stale_jobs(db, storage_root=storage_root, now=now)
            assert rec_final["retried"] == 0
            assert rec_final["failed"] == 1
            assert rec_final["failed_job_ids"] == [stale_job.id]

            db.refresh(stale_job)
            assert stale_job.status == ProcessingStatus.FAILED
            assert stale_job.retry_count == 4
            assert stale_job.error_message is not None
            assert "timed out" in stale_job.error_message.lower()
            assert "max retries (3)" in stale_job.error_message.lower()
            assert scene_jobs.claim_next_pending_job(db) is None
    finally:
        engine.dispose()


def test_stage2_cleanup_old_rasters_prunes_expired_and_protects_required_rasters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cleanup_old_rasters enforces RASTER_RETENTION_DAYS while protecting JRC, scenes, and recent baselines."""
    monkeypatch.setenv("RASTER_RETENTION_DAYS", "30")
    storage_root = tmp_path / "retention_storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "retention_verify.db")
    now = datetime(2026, 11, 15, 12, 0, 0, tzinfo=timezone.utc)

    # 1. Protected static JRC mask (365 days old)
    jrc_mask = _touch_with_age(storage_root / "angat_jrc_max_extent.tif", now=now, age_days=365)

    # 2. Within-retention unreferenced raw .tif (10 days old < 30) -> kept
    recent_unreferenced = _touch_with_age(
        storage_root / "angat_sentinel-2_2026-11-01_2026-11-10.tif",
        now=now,
        age_days=10,
    )
    recent_unreferenced_ndvi = _touch_with_age(
        Path(f"{recent_unreferenced}.ndvi.tif"),
        now=now,
        age_days=10,
    )

    # 3. Expired unreferenced raw .tif + all 5 orphaned sidecars (60 days old > 30) -> deleted
    expired_unreferenced = _touch_with_age(
        storage_root / "angat_sentinel-2_2026-08-01_2026-08-20.tif",
        now=now,
        age_days=60,
    )
    expired_sidecars = [
        _touch_with_age(Path(f"{expired_unreferenced}{suffix}"), now=now, age_days=5)
        for suffix in raster_storage.SCENE_SIDECAR_SUFFIXES
    ]

    # 4. Persisted NdviScene rasters (old mtime=120d) + scene metadata baselines (keep_recent_baselines=2)
    scene_paths: list[Path] = []
    meta_baselines: list[Path] = []
    for idx in range(1, 4):
        s_tif = _touch_with_age(
            storage_root / f"angat_sentinel-2_scene_{idx}.tif",
            now=now,
            age_days=120,
        )
        _touch_with_age(Path(f"{s_tif}.ndvi.tif"), now=now, age_days=120)
        h_tif = _touch_with_age(
            storage_root / f"angat_sentinel-2_meta_baseline_{idx}.tif",
            now=now,
            age_days=120,
        )
        _touch_with_age(Path(f"{h_tif}.true-color.tif"), now=now, age_days=120)
        meta_path = Path(f"{s_tif}.metadata.json")
        meta_path.write_text(
            json.dumps({"historical_raster_path": str(h_tif)}),
            encoding="utf-8",
        )
        old_ts = (now - timedelta(days=120)).timestamp()
        os.utime(meta_path, (old_ts, old_ts))
        scene_paths.append(s_tif)
        meta_baselines.append(h_tif)

    # 5. Historical baselines referenced by COMPLETE jobs (keep newest 2, prune oldest)
    job_baselines = [
        _touch_with_age(
            storage_root / "angat_sentinel-2_2024-01-01_2024-02-01.tif",
            now=now,
            age_days=120,
        ),
        _touch_with_age(
            storage_root / "angat_sentinel-2_2024-06-01_2024-07-01.tif",
            now=now,
            age_days=120,
        ),
        _touch_with_age(
            storage_root / "angat_sentinel-2_2025-01-01_2025-02-01.tif",
            now=now,
            age_days=120,
        ),
    ]

    try:
        with SessionFactory() as db:
            geom = from_shape(box(121.0, 14.8, 121.2, 15.0), srid=4326)
            for s_tif, cap_dt in zip(
                scene_paths,
                [datetime(2026, 1, 10), datetime(2026, 5, 10), datetime(2026, 9, 10)],
            ):
                db.add(
                    NdviScene(
                        capture_date=cap_dt,
                        source="sentinel-2",
                        cloud_cover_pct=3.0,
                        geometry=geom,
                        raster_ref=str(s_tif),
                        processing_status=ProcessingStatus.COMPLETE,
                    )
                )

            for idx, (h_start, h_end, upd_dt) in enumerate(
                [
                    ("2024-01-01", "2024-02-01", datetime(2026, 1, 11)),
                    ("2024-06-01", "2024-07-01", datetime(2026, 5, 11)),
                    ("2025-01-01", "2025-02-01", datetime(2026, 9, 11)),
                ],
                start=1,
            ):
                db.add(
                    ProcessingJob(
                        id=f"complete-job-{idx}",
                        idempotency_key=f"complete-key-{idx}",
                        status=ProcessingStatus.COMPLETE,
                        date_start="2026-09-01",
                        date_end="2026-09-10",
                        historical_date_start=h_start,
                        historical_date_end=h_end,
                        cloud_pct=20.0,
                        min_pixel_area=20,
                        created_at=upd_dt,
                        updated_at=upd_dt,
                    )
                )
            db.commit()

            summary = raster_storage.cleanup_old_rasters(
                db,
                storage_root=storage_root,
                keep_recent_baselines=2,
                now=now,
            )
            assert summary["retention_days"] == 30
            assert summary["deleted"] == len(summary["deleted_paths"])

            # Pruned: expired unreferenced raw + its sidecars, plus oldest baseline beyond keep_recent_baselines=2
            assert not expired_unreferenced.exists()
            for sc in expired_sidecars:
                assert not sc.exists()
            assert not meta_baselines[0].exists()
            assert not Path(f"{meta_baselines[0]}.true-color.tif").exists()
            assert not job_baselines[0].exists()

            # Kept: JRC mask, within-retention files, all NdviScene rasters + sidecars, newest 2 baselines
            assert jrc_mask.exists()
            assert recent_unreferenced.exists()
            assert recent_unreferenced_ndvi.exists()
            for s_tif in scene_paths:
                assert s_tif.exists()
                assert Path(f"{s_tif}.ndvi.tif").exists()
                assert Path(f"{s_tif}.metadata.json").exists()
            assert meta_baselines[1].exists()
            assert meta_baselines[2].exists()
            assert job_baselines[1].exists()
            assert job_baselines[2].exists()
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 3. Rolling YoY Window, Cold-Start Backfill, Router Enqueue & Worker Cycle
# ---------------------------------------------------------------------------


def test_stage2_yoy_window_cold_start_backfill_and_scheduled_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify rolling YoY window math, cold-start backfill guardrails, and SCAN_INTERVAL_DAYS cadence."""
    ref_day = date(2026, 11, 15)
    assert scene_jobs.compute_yoy_window(today=ref_day) == (
        "2026-10-26",
        "2026-11-15",
        "2025-10-16",
        "2025-12-15",
    )

    monkeypatch.setenv("SCAN_INTERVAL_DAYS", "4")
    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "yoy_sched.db")
    try:
        with SessionFactory() as db:
            # 1. Empty ndvi_scenes -> enqueues initial PENDING cold_start_backfill
            backfill = scene_jobs.ensure_cold_start_backfill(db, today=ref_day)
            assert backfill is not None
            assert backfill.status == ProcessingStatus.PENDING
            assert backfill.trigger_source == "cold_start_backfill"
            assert db.query(ProcessingJob).count() == 1

            # 2. Must not double-enqueue while PENDING
            assert scene_jobs.ensure_cold_start_backfill(db, today=ref_day) is None
            assert scene_jobs.enqueue_scheduled_yoy_scan(db, today=ref_day) is None
            assert db.query(ProcessingJob).count() == 1

            # Simulate backfill completion and scene creation
            backfill.status = ProcessingStatus.COMPLETE
            db.add(
                NdviScene(
                    capture_date=datetime(2026, 11, 15, 8, 0, 0),
                    source="sentinel-2",
                    cloud_cover_pct=3.5,
                    geometry=from_shape(box(121.0, 14.8, 121.2, 15.0), srid=4326),
                    raster_ref="/var/lib/tanaw/rasters/angat_sentinel-2_2026-10-26_2026-11-15.tif",
                    processing_status=ProcessingStatus.COMPLETE,
                )
            )
            db.commit()

            # 3. Once ndvi_scenes is populated -> cold-start backfill is a no-op
            assert scene_jobs.ensure_cold_start_backfill(db, today=ref_day + timedelta(days=10)) is None

            # 4. Scheduled YoY scan skips when < SCAN_INTERVAL_DAYS (3 days < 4)
            assert (
                scene_jobs.enqueue_scheduled_yoy_scan(db, today=ref_day + timedelta(days=3))
                is None
            )

            # 5. Enqueues when >= SCAN_INTERVAL_DAYS (4 days >= 4)
            scan_day = ref_day + timedelta(days=4)
            sched = scene_jobs.enqueue_scheduled_yoy_scan(db, today=scan_day)
            assert sched is not None
            assert sched.status == ProcessingStatus.PENDING
            assert sched.trigger_source == "scheduled_yoy"
            assert (
                sched.date_start,
                sched.date_end,
                sched.historical_date_start,
                sched.historical_date_end,
            ) == scene_jobs.compute_yoy_window(today=scan_day)

            # Does not double-enqueue while PENDING
            assert scene_jobs.enqueue_scheduled_yoy_scan(db, today=scan_day) is None
    finally:
        engine.dispose()


def test_stage2_real_process_queue_vs_inline_and_worker_cycle_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify POST /scenes/real-process queueing, run_inline=true, and run_worker_cycle end-to-end."""
    # Confirm BackgroundTasks is removed from the router endpoint signature
    endpoint_params = inspect.signature(scenes_router.process_real_scene).parameters
    assert "background_tasks" not in endpoint_params

    storage_root = tmp_path / "e2e_rasters"
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(storage_root))
    call_log: list[str] = []
    _patch_mock_ingestion_and_persistence(monkeypatch, call_log=call_log)

    client = TestClient(main_module.app)
    login = client.post(
        "/auth/login",
        json={"email": "denr@tanaw.gov.ph", "password": "Tanaw@2026!"},
    )
    assert login.status_code == 200
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    created_job_ids: list[str] = []
    created_scene_ids: list[int] = []
    try:
        # 1. Default POST /scenes/real-process returns 202 PENDING without executing inline
        resp_queued = client.post(
            "/scenes/real-process",
            params={"date_start": "2026-07-01", "date_end": "2026-07-20"},
            headers=headers,
        )
        assert resp_queued.status_code == 202
        queued_body = resp_queued.json()
        queued_job_id = queued_body["job_id"]
        created_job_ids.append(queued_job_id)
        assert queued_body["status"] == "pending"
        assert queued_body["scene_id"] is None
        assert call_log == []

        # 2. run_worker_cycle claims and processes the queued PENDING job end-to-end
        cycle_summary = worker_module.run_worker_cycle(today=date(2026, 7, 20))
        assert cycle_summary["claimed_job_id"] == queued_job_id
        assert cycle_summary["executed_job_status"] == "complete"
        assert any(entry.startswith("query:2026-07-01:2026-07-20") for entry in call_log)
        assert any(entry.startswith("persist:") for entry in call_log)
        assert list(storage_root.glob("*.part")) == []

        resp_polled = client.get(f"/scenes/processing-jobs/{queued_job_id}", headers=headers)
        assert resp_polled.status_code == 200
        polled_body = resp_polled.json()
        assert polled_body["status"] == "complete"
        assert polled_body["scene_id"] is not None
        created_scene_ids.append(int(polled_body["scene_id"]))

        # 3. POST /scenes/real-process?run_inline=true executes synchronously in-request
        call_log.clear()
        resp_inline = client.post(
            "/scenes/real-process",
            params={
                "date_start": "2026-08-01",
                "date_end": "2026-08-20",
                "run_inline": True,
            },
            headers=headers,
        )
        assert resp_inline.status_code == 202
        inline_body = resp_inline.json()
        created_job_ids.append(inline_body["job_id"])
        assert inline_body["status"] == "complete"
        assert inline_body["scene_id"] is not None
        created_scene_ids.append(int(inline_body["scene_id"]))
        assert any(entry.startswith("query:2026-08-01:2026-08-20") for entry in call_log)
        assert any(entry.startswith("persist:") for entry in call_log)
    finally:
        with SessionLocal() as db:
            if created_job_ids:
                db.query(ProcessingJob).filter(ProcessingJob.id.in_(created_job_ids)).delete(
                    synchronize_session=False
                )
            if created_scene_ids:
                db.query(NdviScene).filter(NdviScene.id.in_(created_scene_ids)).delete(
                    synchronize_session=False
                )
            db.commit()


def test_stage2_run_worker_cycle_isolated_db_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_worker_cycle claims a manually queued PENDING job on an isolated DB and persists NdviScene."""
    storage_root = tmp_path / "isolated_worker_rasters"
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(storage_root))
    _patch_mock_ingestion_and_persistence(monkeypatch)

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "isolated_worker.db")
    monkeypatch.setattr(worker_module, "SessionLocal", SessionFactory)
    monkeypatch.setattr(scene_jobs, "SessionLocal", SessionFactory)

    try:
        with SessionFactory() as db:
            job, created = scene_jobs.enqueue_processing_job(
                db,
                date_start="2026-09-01",
                date_end="2026-09-20",
                historical_date_start="2025-08-22",
                historical_date_end="2025-10-21",
                trigger_source="manual",
            )
            assert created is True
            job_id = job.id

        summary = worker_module.run_worker_cycle(today=date(2026, 9, 20))
        assert summary["backfill_job_id"] is None
        assert summary["scheduled_job_id"] is None
        assert summary["claimed_job_id"] == job_id
        assert summary["executed_job_status"] == "complete"

        with SessionFactory() as db:
            completed_job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).one()
            assert completed_job.status == ProcessingStatus.COMPLETE
            assert completed_job.started_at is not None
            assert completed_job.scene_id is not None

            scene = db.query(NdviScene).filter(NdviScene.id == completed_job.scene_id).one()
            assert Path(scene.raster_ref).parent == storage_root
            assert Path(scene.raster_ref).is_file()
            assert list(storage_root.glob("*.part")) == []
            assert list(storage_root.glob("*.tmp")) == []
    finally:
        engine.dispose()
