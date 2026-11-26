"""Stage 2 Step 1 tests: production bootstrap, lifespan, and persistent raster storage."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import Affine
from shapely.geometry import box
from geoalchemy2.shape import from_shape
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app import bootstrap as bootstrap_module
from app import main as main_module
from app.core.enums import Municipality, Office, ProcessingStatus
from app.core.security import hash_password, verify_password
from app.db.base import Base
from app.db.session import setup_sqlite_spatial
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
from app.services import ml_persistence, raster_storage


def _create_isolated_session_factory(
    db_path: Path,
    *,
    create_tables: bool = True,
) -> tuple[object, sessionmaker]:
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"test-raster-data")
    ts = (now - timedelta(days=age_days)).timestamp()
    os.utime(path, (ts, ts))
    return path


def _write_7band_geotiff(path: Path) -> None:
    height, width = 20, 20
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


# ---------------------------------------------------------------------------
# 1. Production Bootstrap Tests
# ---------------------------------------------------------------------------


def test_bootstrap_production_db_seeds_only_reference_boundaries_idempotently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BOOTSTRAP_ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_NAME", raising=False)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_OFFICE", raising=False)

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "fresh_refs.db")
    try:
        with SessionFactory() as db:
            first = bootstrap_module.bootstrap_production_db(db)
            second = bootstrap_module.bootstrap_production_db(db)

            assert first["watershed_boundary_id"] == second["watershed_boundary_id"]
            assert first["municipality_boundaries_count"] == 3
            assert first["admin_action"] == "skipped_missing_credentials"
            assert first["admin_created"] is False

            assert db.query(WatershedBoundary).count() == 1
            muns = {m.municipality for m in db.query(MunicipalityBoundary).all()}
            assert muns == {
                Municipality.NORZAGARAY,
                Municipality.DRT,
                Municipality.SAN_JOSE_DEL_MONTE,
            }
            assert db.query(User).count() == 0
            assert db.query(NdviScene).count() == 0
            assert db.query(DegradationEvent).count() == 0
            assert db.query(Alert).count() == 0
            assert db.query(DamLevel).count() == 0
            assert db.query(FloodReport).count() == 0
    finally:
        engine.dispose()


def test_bootstrap_production_db_admin_creation_skip_and_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "fresh_admin.db")
    try:
        # Missing/empty password leaves users untouched
        monkeypatch.setenv("BOOTSTRAP_ADMIN_EMAIL", "admin@tanaw.gov.ph")
        monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", "   ")
        with SessionFactory() as db:
            res_empty = bootstrap_module.bootstrap_production_db(db)
            assert res_empty["admin_action"] == "skipped_missing_credentials"
            assert db.query(User).count() == 0

        # Non-empty email + password creates ONE admin from env vars
        monkeypatch.setenv("BOOTSTRAP_ADMIN_EMAIL", "lead.admin@tanaw.gov.ph")
        monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", "StrongBootstrapPass!2026")
        monkeypatch.setenv("BOOTSTRAP_ADMIN_NAME", "Lead Watershed Admin")
        monkeypatch.setenv("BOOTSTRAP_ADMIN_OFFICE", "denr")
        with SessionFactory() as db:
            res_created = bootstrap_module.bootstrap_production_db(db)
            assert res_created["admin_action"] == "created"
            assert res_created["admin_created"] is True
            assert res_created["admin_promoted"] is False

            admins = db.query(User).all()
            assert len(admins) == 1
            admin = admins[0]
            assert admin.email == "lead.admin@tanaw.gov.ph"
            assert admin.name == "Lead Watershed Admin"
            assert admin.office == Office.DENR
            assert admin.municipality is None
            assert admin.role == "admin"
            assert verify_password("StrongBootstrapPass!2026", admin.hashed_password)

            # Re-running with different credentials does NOT overwrite or add another admin
            res_skip = bootstrap_module.bootstrap_production_db(
                db,
                admin_email="second.admin@tanaw.gov.ph",
                admin_password="DifferentPassword!99",
            )
            assert res_skip["admin_action"] == "skipped_existing_admin"
            assert db.query(User).count() == 1
            assert verify_password("StrongBootstrapPass!2026", admin.hashed_password)

        # Promote existing non-admin user sharing BOOTSTRAP_ADMIN_EMAIL when no admin exists
        monkeypatch.delenv("BOOTSTRAP_ADMIN_NAME", raising=False)
        monkeypatch.delenv("BOOTSTRAP_ADMIN_OFFICE", raising=False)
        engine2, SessionFactory2 = _create_isolated_session_factory(tmp_path / "promote.db")
        try:
            with SessionFactory2() as db2:
                viewer = User(
                    name="Viewer User",
                    office=Office.DRRMO,
                    municipality=Municipality.NORZAGARAY,
                    email="promote@tanaw.gov.ph",
                    role="viewer",
                    hashed_password=hash_password("OldViewerPass!"),
                )
                db2.add(viewer)
                db2.commit()

                res_promo = bootstrap_module.bootstrap_production_db(
                    db2,
                    admin_email="promote@tanaw.gov.ph",
                    admin_password="NewPromotedAdminPass!2026",
                )
                assert res_promo["admin_action"] == "promoted"
                assert res_promo["admin_promoted"] is True
                assert db2.query(User).count() == 1
                db2.refresh(viewer)
                assert viewer.role == "admin"
                assert viewer.office == Office.PDRRMO
                assert viewer.municipality is None
                assert viewer.name == "TANAW Administrator"
                assert verify_password("NewPromotedAdminPass!2026", viewer.hashed_password)
        finally:
            engine2.dispose()
    finally:
        engine.dispose()


def test_bootstrap_cli_entrypoint_hides_credentials(tmp_path: Path) -> None:
    db_path = tmp_path / "cli_bootstrap.db"
    engine, _ = _create_isolated_session_factory(db_path)
    engine.dispose()

    backend_dir = Path(__file__).resolve().parents[1]
    secret_email = "cli.secret.admin@tanaw.gov.ph"
    secret_password = "SuperSecretBootstrapPassword#991"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
    env["BOOTSTRAP_ADMIN_EMAIL"] = secret_email
    env["BOOTSTRAP_ADMIN_PASSWORD"] = secret_password

    proc = subprocess.run(
        [sys.executable, "-m", "app.bootstrap"],
        cwd=str(backend_dir),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    combined_output = f"{proc.stdout}\n{proc.stderr}"
    assert secret_password not in combined_output
    assert secret_email not in combined_output
    assert "admin_action=created" in combined_output

    verify_engine, VerifySession = _create_isolated_session_factory(
        db_path, create_tables=False
    )
    try:
        with VerifySession() as db:
            assert db.query(WatershedBoundary).count() == 1
            assert db.query(MunicipalityBoundary).count() == 3
            admin = db.query(User).filter(User.email == secret_email).first()
            assert admin is not None and admin.role == "admin"
            assert verify_password(secret_password, admin.hashed_password)
    finally:
        verify_engine.dispose()


def test_bootstrap_production_db_opens_and_closes_own_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "own_session.db")
    monkeypatch.setattr(bootstrap_module, "SessionLocal", SessionFactory)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_PASSWORD", raising=False)
    try:
        res = bootstrap_module.bootstrap_production_db()
        assert res["municipality_boundaries_count"] == 3
        with SessionFactory() as db:
            assert db.query(WatershedBoundary).count() == 1
            assert db.query(NdviScene).count() == 0
    finally:
        engine.dispose()


def test_fastapi_lifespan_skips_unmigrated_and_bootstraps_migrated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Unmigrated DB: has_table("watershed_boundary") is False -> skips without error
    unmigrated_engine, UnmigratedSession = _create_isolated_session_factory(
        tmp_path / "unmigrated.db",
        create_tables=False,
    )
    called: list[bool] = []
    monkeypatch.setattr(main_module, "SessionLocal", UnmigratedSession)
    monkeypatch.setattr(
        main_module,
        "bootstrap_production_db",
        lambda db: called.append(True),
    )
    try:
        with TestClient(main_module.app) as test_client:
            resp = test_client.get("/health")
            assert resp.status_code == 200
            assert called == []
    finally:
        unmigrated_engine.dispose()

    # 2. Migrated DB: lifespan runs real bootstrap_production_db idempotently
    migrated_engine, MigratedSession = _create_isolated_session_factory(
        tmp_path / "migrated.db",
        create_tables=True,
    )
    monkeypatch.setattr(main_module, "SessionLocal", MigratedSession)
    monkeypatch.setattr(
        main_module,
        "bootstrap_production_db",
        bootstrap_module.bootstrap_production_db,
    )
    monkeypatch.setenv("BOOTSTRAP_ADMIN_EMAIL", "lifespan.admin@tanaw.gov.ph")
    monkeypatch.setenv("BOOTSTRAP_ADMIN_PASSWORD", "LifespanPass!2026")
    try:
        with TestClient(main_module.app) as test_client:
            assert test_client.get("/health").status_code == 200
        with MigratedSession() as db:
            assert db.query(WatershedBoundary).count() == 1
            assert db.query(MunicipalityBoundary).count() == 3
            assert db.query(User).filter(User.email == "lifespan.admin@tanaw.gov.ph").count() == 1
            assert db.query(NdviScene).count() == 0
    finally:
        migrated_engine.dispose()


# ---------------------------------------------------------------------------
# 2. Persistent Raster Storage & Retention Cleanup Tests
# ---------------------------------------------------------------------------


def test_raster_storage_config_resolution_and_retention_days(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_root = tmp_path / "persisted_rasters"
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(custom_root))
    resolved = raster_storage.get_raster_storage_root()
    assert resolved == custom_root
    assert resolved.is_dir()

    monkeypatch.delenv("RASTER_STORAGE_ROOT", raising=False)
    real_is_dir = Path.is_dir

    def fake_is_dir(self: Path) -> bool:
        if self == Path("/ml"):
            return False
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", fake_is_dir)
    repo_fallback = raster_storage.get_raster_storage_root()
    expected_repo_raw = Path(__file__).resolve().parents[2] / "ml" / "data" / "raw"
    assert repo_fallback == expected_repo_raw

    # Retention days parsing and >= 0 clamping
    monkeypatch.delenv("RASTER_RETENTION_DAYS", raising=False)
    assert raster_storage.get_raster_retention_days() == 90
    monkeypatch.setenv("RASTER_RETENTION_DAYS", "45")
    assert raster_storage.get_raster_retention_days() == 45
    monkeypatch.setenv("RASTER_RETENTION_DAYS", "-10")
    assert raster_storage.get_raster_retention_days() == 0
    monkeypatch.setenv("RASTER_RETENTION_DAYS", "not_a_number")
    assert raster_storage.get_raster_retention_days() == 90


def test_cleanup_old_rasters_protects_referenced_baselines_jrc_and_prunes_stale(
    tmp_path: Path,
) -> None:
    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "cleanup.db")
    storage_root = tmp_path / "rasters"
    storage_root.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 11, 15, 12, 0, 0, tzinfo=timezone.utc)

    # 1. Static JRC mask (never deleted even when 365 days old)
    jrc_file = _touch_with_age(
        storage_root / "angat_jrc_max_extent.tif", now=now, age_days=365
    )

    # 2. Three persisted NdviScenes (newest 2 protect metadata historical_raster_path)
    scene_paths: list[Path] = []
    hist_paths: list[Path] = []
    for idx, capture_dt in enumerate(
        [
            datetime(2025, 1, 15),
            datetime(2025, 6, 15),
            datetime(2026, 1, 15),
        ],
        start=1,
    ):
        s_path = _touch_with_age(
            storage_root / f"angat_sentinel-2_scene{idx}.tif", now=now, age_days=200
        )
        for suffix in (
            ".ndvi.tif",
            ".true-color.tif",
            ".change-map.tif",
            ".jrc-water.tif",
        ):
            _touch_with_age(Path(f"{s_path}{suffix}"), now=now, age_days=200)
        h_path = _touch_with_age(
            storage_root / f"angat_sentinel-2_meta_hist{idx}.tif", now=now, age_days=200
        )
        _touch_with_age(Path(f"{h_path}.ndvi.tif"), now=now, age_days=200)
        meta_file = Path(f"{s_path}.metadata.json")
        meta_file.write_text(
            json.dumps({"historical_raster_path": str(h_path)}),
            encoding="utf-8",
        )
        old_ts = (now - timedelta(days=200)).timestamp()
        os.utime(meta_file, (old_ts, old_ts))
        scene_paths.append(s_path)
        hist_paths.append(h_path)

    # 3. ProcessingJobs: 1 PROCESSING, 3 COMPLETE (only newest 2 baselines protected)
    proc_curr = _touch_with_age(
        storage_root / "angat_landsat_2026-10-01_2026-10-31.tif", now=now, age_days=150
    )
    proc_hist = _touch_with_age(
        storage_root / "angat_sentinel-2_2025-10-01_2025-10-31.tif", now=now, age_days=150
    )
    complete_hist_paths = [
        _touch_with_age(
            storage_root / "angat_sentinel-2_2024-01-01_2024-01-31.tif",
            now=now,
            age_days=150,
        ),
        _touch_with_age(
            storage_root / "angat_sentinel-2_2024-06-01_2024-06-30.tif",
            now=now,
            age_days=150,
        ),
        _touch_with_age(
            storage_root / "angat_sentinel-2_2024-09-01_2024-09-30.tif",
            now=now,
            age_days=150,
        ),
    ]

    # 4. Unreferenced expired raw .tif + all 5 derived sidecars -> MUST BE DELETED
    expired_raw = _touch_with_age(
        storage_root / "angat_sentinel-2_unreferenced_old.tif", now=now, age_days=120
    )
    expired_sidecars = [
        _touch_with_age(Path(f"{expired_raw}{suffix}"), now=now, age_days=10)
        for suffix in (
            ".ndvi.tif",
            ".true-color.tif",
            ".change-map.tif",
            ".metadata.json",
            ".jrc-water.tif",
        )
    ]

    # 5. Unreferenced recent raw .tif (< retention) -> MUST BE KEPT
    recent_raw = _touch_with_age(
        storage_root / "angat_sentinel-2_unreferenced_recent.tif", now=now, age_days=15
    )

    # Standalone derived sidecar without raw .tif must NOT be treated as raw .tif
    standalone_ndvi = _touch_with_age(
        storage_root / "standalone_only.tif.ndvi.tif", now=now, age_days=200
    )

    # 6. Temp files: stale .tmp / .part deleted, recent .tmp kept
    stale_tmp = _touch_with_age(storage_root / "aborted.tif.tmp", now=now, age_days=95)
    stale_part = _touch_with_age(storage_root / "aborted.tif.part", now=now, age_days=95)
    recent_tmp = _touch_with_age(storage_root / "active.tif.tmp", now=now, age_days=5)

    try:
        with SessionFactory() as db:
            geom = from_shape(box(121.0, 14.8, 121.2, 15.0), srid=4326)
            for idx, (s_path, capture_dt) in enumerate(
                zip(
                    scene_paths,
                    [
                        datetime(2025, 1, 15),
                        datetime(2025, 6, 15),
                        datetime(2026, 1, 15),
                    ],
                ),
                start=1,
            ):
                db.add(
                    NdviScene(
                        capture_date=capture_dt,
                        source="sentinel-2",
                        cloud_cover_pct=2.0,
                        geometry=geom,
                        raster_ref=str(s_path),
                        processing_status=ProcessingStatus.COMPLETE,
                    )
                )

            db.add(
                ProcessingJob(
                    id="job-processing",
                    idempotency_key="k-proc",
                    status=ProcessingStatus.PROCESSING,
                    date_start="2026-10-01",
                    date_end="2026-10-31",
                    historical_date_start="2025-10-01",
                    historical_date_end="2025-10-31",
                    cloud_pct=20.0,
                    min_pixel_area=20,
                    created_at=datetime(2026, 10, 1),
                    updated_at=datetime(2026, 10, 1),
                )
            )
            for idx, (h_start, h_end, upd_dt) in enumerate(
                [
                    ("2024-01-01", "2024-01-31", datetime(2025, 2, 1)),
                    ("2024-06-01", "2024-06-30", datetime(2025, 7, 1)),
                    ("2024-09-01", "2024-09-30", datetime(2026, 2, 1)),
                ],
                start=1,
            ):
                db.add(
                    ProcessingJob(
                        id=f"job-complete-{idx}",
                        idempotency_key=f"k-comp-{idx}",
                        status=ProcessingStatus.COMPLETE,
                        date_start="2026-01-01",
                        date_end="2026-01-31",
                        historical_date_start=h_start,
                        historical_date_end=h_end,
                        cloud_pct=20.0,
                        min_pixel_area=20,
                        created_at=upd_dt,
                        updated_at=upd_dt,
                    )
                )
            db.commit()

            # retention_days <= 0 deletes nothing
            noop = raster_storage.cleanup_old_rasters(
                db,
                storage_root=storage_root,
                retention_days=0,
                now=now,
            )
            assert noop["deleted"] == 0
            assert expired_raw.exists()

            # Real cleanup with retention_days=90, keep_recent_baselines=2
            result = raster_storage.cleanup_old_rasters(
                db,
                storage_root=storage_root,
                retention_days=90,
                keep_recent_baselines=2,
                now=now,
            )

            assert result["retention_days"] == 90
            assert result["deleted"] == len(result["deleted_paths"])
            assert result["scanned"] == result["deleted"] + result["kept"]

            # Protected files remain intact
            assert jrc_file.exists()
            for s_path in scene_paths:
                assert s_path.exists()
                assert Path(f"{s_path}.ndvi.tif").exists()
                assert Path(f"{s_path}.metadata.json").exists()
            assert proc_curr.exists()
            assert proc_hist.exists()
            # Newest 2 scene metadata baselines kept; oldest (idx 0) pruned
            assert not hist_paths[0].exists()
            assert not Path(f"{hist_paths[0]}.ndvi.tif").exists()
            assert hist_paths[1].exists()
            assert hist_paths[2].exists()
            # Newest 2 COMPLETE job baselines kept; oldest (idx 0) pruned
            assert not complete_hist_paths[0].exists()
            assert complete_hist_paths[1].exists()
            assert complete_hist_paths[2].exists()
            # Unreferenced recent & recent tmp kept & standalone derived sidecar untouched
            assert recent_raw.exists()
            assert recent_tmp.exists()
            assert standalone_ndvi.exists()

            # Expired unreferenced raw .tif, its 5 sidecars, and stale tmp/part deleted
            assert not expired_raw.exists()
            for sc in expired_sidecars:
                assert not sc.exists()
                assert str(sc) in result["deleted_paths"]
            assert not stale_tmp.exists()
            assert not stale_part.exists()
            assert str(expired_raw) in result["deleted_paths"]
            assert str(stale_tmp) in result["deleted_paths"]
            assert str(stale_part) in result["deleted_paths"]
    finally:
        engine.dispose()


def test_ml_persistence_jrc_cache_and_historical_path_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(storage_root))

    jrc_cache = storage_root / "angat_jrc_max_extent.tif"
    jrc_cache.write_bytes(b"jrc-cache")
    resolved = ml_persistence._resolve_water_mask_path()
    assert resolved == jrc_cache

    curr_path = tmp_path / "curr.tif"
    hist_path = tmp_path / "hist.tif"
    _write_7band_geotiff(curr_path)
    _write_7band_geotiff(hist_path)

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "meta.db")
    try:
        with SessionFactory() as db:
            monkeypatch.setattr(
                ml_persistence,
                "_resolve_water_mask_path",
                lambda *, raster=None, water_mask_path=None: None,
            )
            ml_persistence.persist_downloaded_scene(
                db,
                raster_path=str(curr_path),
                capture_date=datetime(2026, 3, 1),
                source="sentinel-2",
                cloud_cover_pct=1.0,
                historical_raster_path=str(hist_path),
                correlate_alerts=False,
            )
            meta = ml_persistence.read_scene_metadata(str(curr_path), "sentinel-2")
            assert meta["processing_metadata"]["historical_raster_path"] == str(hist_path)
    finally:
        engine.dispose()


def test_real_scene_job_uses_configured_raster_storage_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api.routers.scenes import _run_real_scene_job

    custom_root = tmp_path / "docker_raster_vol"
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(custom_root))
    ml_persistence._ensure_ml_importable()
    from ingestion import fetch_scenes

    captured: dict[str, object] = {}
    job_id = str(uuid4())

    def fake_query_scenes(query):
        return {"source": "sentinel-2", "count": 2}

    def fake_download(query, path, **kwargs):
        dest = Path(path)
        _write_7band_geotiff(dest)
        return dest, {"selected_source": "sentinel-2", "scene_count": 2, "composite_used": True}

    def fake_persist(db, **kwargs):
        captured["persist_kwargs"] = kwargs
        return type("FakeScene", (), {"id": 123})()

    monkeypatch.setattr(fetch_scenes, "query_scenes", fake_query_scenes)
    monkeypatch.setattr(fetch_scenes, "download_composite_scene_with_metadata", fake_download)
    monkeypatch.setattr(
        fetch_scenes,
        "fetch_jrc_max_extent_mask",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(ml_persistence, "persist_downloaded_scene", fake_persist)

    from app.db.session import SessionLocal

    with SessionLocal() as db:
        db.add(
            ProcessingJob(
                id=job_id,
                idempotency_key=f"step1-{job_id}",
                status=ProcessingStatus.PENDING,
                date_start="2026-01-01",
                date_end="2026-01-31",
                cloud_pct=20.0,
                min_pixel_area=20,
            )
        )
        db.commit()

    try:
        _run_real_scene_job(job_id)
        raster_arg = Path(str(captured["persist_kwargs"]["raster_path"]))
        assert raster_arg.parent == custom_root
        assert raster_arg.is_file()
    finally:
        with SessionLocal() as db:
            db.query(ProcessingJob).filter(ProcessingJob.id == job_id).delete(
                synchronize_session=False
            )
            db.commit()
