"""Stage 2 Step 2 tests: worker job lifecycle, watchdog, YoY scheduler, cold-start backfill."""
from __future__ import annotations

import importlib.util
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import rasterio
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from alembic.config import Config
from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
from rasterio.transform import Affine
from shapely.geometry import box
from sqlalchemy import create_engine, event, inspect as sa_inspect, text
from sqlalchemy.orm import sessionmaker

from app import main as main_module
from app import worker as worker_module
from app.api.routers import scenes as scenes_router
from app.core.enums import Municipality, Office, ProcessingStatus
from app.core.security import hash_password
from app.db.base import Base
from app.db.session import SessionLocal, setup_sqlite_spatial
from app.models.models import MunicipalityBoundary, NdviScene, ProcessingJob, User, WatershedBoundary
from app.services import ml_persistence, scene_jobs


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
# 1. Alembic Migration & ProcessingJob Schema
# ---------------------------------------------------------------------------


def test_alembic_migration_chain_and_upgrade_downgrade(tmp_path: Path) -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    cfg = Config(str(backend_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    script = ScriptDirectory.from_config(cfg)

    heads = script.get_heads()
    assert heads == ["a7b3c9d1e5f2"]
    revs = [rev.revision for rev in script.walk_revisions()]
    assert revs == [
        "a7b3c9d1e5f2",
        "f1a4b9c8d2e7",
        "e5f9c2d4a8b1",
        "d4e2b8f1a9c3",
        "c9e3a1d7f4b2",
        "b7c1f4a8e2d9",
        "a4f91c7e3d2b",
        "dc86dd150cfb",
    ]

    migration_path = (
        backend_dir
        / "alembic"
        / "versions"
        / "d4e2b8f1a9c3_add_worker_retry_fields_to_processing_jobs.py"
    )
    spec = importlib.util.spec_from_file_location("mig_d4e2b8f1a9c3", migration_path)
    assert spec is not None and spec.loader is not None
    mig_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig_mod)
    assert mig_mod.down_revision == "c9e3a1d7f4b2"

    db_path = tmp_path / "alembic_step2.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    CREATE TABLE processing_jobs (
                        id VARCHAR NOT NULL PRIMARY KEY,
                        idempotency_key VARCHAR NOT NULL UNIQUE,
                        status VARCHAR NOT NULL,
                        date_start VARCHAR NOT NULL,
                        date_end VARCHAR NOT NULL,
                        historical_date_start VARCHAR,
                        historical_date_end VARCHAR,
                        cloud_pct FLOAT NOT NULL,
                        min_pixel_area INTEGER NOT NULL,
                        scene_id INTEGER,
                        error_message TEXT,
                        created_at DATETIME NOT NULL,
                        updated_at DATETIME NOT NULL
                    )
                    """
                )
            )
            conn.execute(
                text(
                    """
                    INSERT INTO processing_jobs (
                        id, idempotency_key, status, date_start, date_end,
                        cloud_pct, min_pixel_area, created_at, updated_at
                    ) VALUES (
                        'legacy-1', 'k-legacy', 'PENDING', '2026-01-01', '2026-01-20',
                        20.0, 20, '2026-01-20 00:00:00', '2026-01-20 00:00:00'
                    )
                    """
                )
            )
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                mig_mod.upgrade()

            cols = {c["name"] for c in sa_inspect(conn).get_columns("processing_jobs")}
            assert {"retry_count", "max_retries", "started_at", "trigger_source"}.issubset(cols)
            row = conn.execute(
                text(
                    "SELECT retry_count, max_retries, started_at, trigger_source "
                    "FROM processing_jobs WHERE id = 'legacy-1'"
                )
            ).one()
            assert row == (0, 3, None, "manual")

            with Operations.context(ctx):
                mig_mod.downgrade()
            cols_after = {c["name"] for c in sa_inspect(conn).get_columns("processing_jobs")}
            assert {"retry_count", "max_retries", "started_at", "trigger_source"}.isdisjoint(
                cols_after
            )
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 2. Router POST /scenes/real-process & run_inline
# ---------------------------------------------------------------------------


def test_real_process_enqueues_pending_by_default_and_supports_run_inline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage_root = tmp_path / "router_rasters"
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(storage_root))
    ml_persistence._ensure_ml_importable()
    from ingestion import fetch_scenes

    ran_inline_calls: list[str] = []

    def fake_query_scenes(query):
        return {"source": "sentinel-2", "count": 2}

    def fake_download(query, path, **kwargs):
        dest = Path(path)
        _write_7band_geotiff(dest)
        return dest, {"selected_source": "sentinel-2", "scene_count": 2, "composite_used": True}

    def fake_persist(db, **kwargs):
        geom = from_shape(box(121.1, 14.9, 121.2, 15.0), srid=4326)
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
    monkeypatch.setattr(
        fetch_scenes,
        "fetch_jrc_max_extent_mask",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(ml_persistence, "persist_downloaded_scene", fake_persist)

    real_runner = scenes_router._run_real_scene_job

    def spy_runner(job_id: str, **kwargs) -> None:
        ran_inline_calls.append(job_id)
        real_runner(job_id, **kwargs)

    monkeypatch.setattr(scenes_router, "_run_real_scene_job", spy_runner)

    client = TestClient(main_module.app)
    # Auth & RBAC guard checks
    assert (
        client.post(
            "/scenes/real-process",
            params={"date_start": "2026-03-01", "date_end": "2026-03-20"},
        ).status_code
        == 401
    )
    db = SessionLocal()
    try:
        viewer_user = User(
            email="viewer.test@tanaw.gov.ph",
            name="Viewer Test User",
            office=Office.DRRMO,
            municipality=Municipality.NORZAGARAY,
            role="viewer",
            phone="+63-918-000-0001",
            hashed_password=hash_password("Tanaw@2026!"),
        )
        db.add(viewer_user)
        db.commit()
    finally:
        db.close()

    viewer_login = client.post(
        "/auth/login",
        json={"email": "viewer.test@tanaw.gov.ph", "password": "Tanaw@2026!"},
    )
    assert viewer_login.status_code == 200
    assert (
        client.post(
            "/scenes/real-process",
            params={"date_start": "2026-03-01", "date_end": "2026-03-20"},
            headers={"Authorization": f"Bearer {viewer_login.json()['access_token']}"},
        ).status_code
        == 403
    )

    login = client.post(
        "/auth/login",
        json={"email": "denr@tanaw.gov.ph", "password": "Tanaw@2026!"},
    )
    assert login.status_code == 200
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    created_job_ids: list[str] = []
    created_scene_ids: list[int] = []
    try:
        # Default (run_inline=False): returns 202 PENDING and does not execute in BackgroundTasks
        resp_default = client.post(
            "/scenes/real-process",
            params={"date_start": "2026-03-01", "date_end": "2026-03-20"},
            headers=headers,
        )
        assert resp_default.status_code == 202
        body_default = resp_default.json()
        created_job_ids.append(body_default["job_id"])
        assert body_default["status"] == "pending"
        assert body_default["retry_count"] == 0
        assert body_default["max_retries"] == 3
        assert body_default["trigger_source"] == "manual"
        assert ran_inline_calls == []

        # Repeat request returns the same idempotent job
        resp_dup = client.post(
            "/scenes/real-process",
            params={"date_start": "2026-03-01", "date_end": "2026-03-20"},
            headers=headers,
        )
        assert resp_dup.status_code == 202
        assert resp_dup.json()["job_id"] == body_default["job_id"]
        assert ran_inline_calls == []

        # run_inline=True executes synchronously for tests
        resp_inline = client.post(
            "/scenes/real-process",
            params={
                "date_start": "2026-04-01",
                "date_end": "2026-04-20",
                "run_inline": True,
            },
            headers=headers,
        )
        assert resp_inline.status_code == 202
        body_inline = resp_inline.json()
        created_job_ids.append(body_inline["job_id"])
        assert ran_inline_calls == [body_inline["job_id"]]
        assert body_inline["status"] == "complete"
        assert body_inline["scene_id"] is not None
        assert body_inline["retry_count"] == 0
        assert body_inline["max_retries"] == 3
        assert body_inline["trigger_source"] == "manual"
        created_scene_ids.append(int(body_inline["scene_id"]))

        # GET /processing-jobs/{id} exposes the retry/trigger fields too
        resp_get = client.get(
            f"/scenes/processing-jobs/{body_inline['job_id']}",
            headers=headers,
        )
        assert resp_get.status_code == 200
        assert resp_get.json()["trigger_source"] == "manual"
        assert resp_get.json()["max_retries"] == 3
    finally:
        with SessionLocal() as db:
            db.query(ProcessingJob).filter(
                ProcessingJob.id.in_(created_job_ids)
            ).delete(synchronize_session=False)
            if created_scene_ids:
                db.query(NdviScene).filter(
                    NdviScene.id.in_(created_scene_ids)
                ).delete(synchronize_session=False)
            db.commit()


# ---------------------------------------------------------------------------
# 3. Atomic Temp Download, Partial Cleanup, and Job Claiming
# ---------------------------------------------------------------------------


def test_run_real_scene_job_atomic_download_and_cleans_partial_temp_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage_root = tmp_path / "atomic_rasters"
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(storage_root))
    ml_persistence._ensure_ml_importable()
    from ingestion import fetch_scenes

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "atomic.db")
    monkeypatch.setattr(scene_jobs, "SessionLocal", SessionFactory)

    try:
        with SessionFactory() as db:
            job_ok, created_ok = scene_jobs.enqueue_processing_job(
                db,
                date_start="2026-05-01",
                date_end="2026-05-20",
                trigger_source="manual",
            )
            job_fail, created_fail = scene_jobs.enqueue_processing_job(
                db,
                date_start="2026-06-01",
                date_end="2026-06-20",
                trigger_source="manual",
            )
            assert created_ok is True
            assert created_fail is True
            ok_id = job_ok.id
            fail_id = job_fail.id

        # 1. Success path writes via temp .part and atomically promotes to final .tif
        seen_download_paths: list[Path] = []

        def fake_query(query):
            return {"source": "sentinel-2", "count": 2}

        def fake_download_ok(query, path, **kwargs):
            p = Path(path)
            seen_download_paths.append(p)
            _write_7band_geotiff(p)
            return p, {"selected_source": "sentinel-2", "scene_count": 2, "composite_used": True}

        def fake_persist_ok(db, **kwargs):
            geom = from_shape(box(121.1, 14.9, 121.2, 15.0), srid=4326)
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

        monkeypatch.setattr(fetch_scenes, "query_scenes", fake_query)
        monkeypatch.setattr(fetch_scenes, "download_composite_scene_with_metadata", fake_download_ok)
        monkeypatch.setattr(
            fetch_scenes,
            "fetch_jrc_max_extent_mask",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
        )
        monkeypatch.setattr(ml_persistence, "persist_downloaded_scene", fake_persist_ok)

        scene_jobs.run_real_scene_job(ok_id)

        final_ok_path = storage_root / "angat_sentinel-2_2026-05-01_2026-05-20.tif"
        assert final_ok_path.is_file()
        assert len(seen_download_paths) == 1
        assert seen_download_paths[0].suffix == ".part"
        assert not seen_download_paths[0].exists()
        assert list(storage_root.glob("*.part")) == []

        with SessionFactory() as db:
            ok_row = db.query(ProcessingJob).filter(ProcessingJob.id == ok_id).one()
            assert ok_row.status == ProcessingStatus.COMPLETE
            assert ok_row.updated_at.tzinfo is None

        # 2. Failure mid-download removes partial .part artifact and sets FAILED
        def fake_download_crash(query, path, **kwargs):
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"corrupted-partial-bytes")
            raise RuntimeError("GEE socket reset mid-stream")

        monkeypatch.setattr(fetch_scenes, "download_composite_scene_with_metadata", fake_download_crash)
        scene_jobs.run_real_scene_job(fail_id)

        final_fail_path = storage_root / "angat_sentinel-2_2026-06-01_2026-06-20.tif"
        assert not final_fail_path.exists()
        assert list(storage_root.glob("*.part")) == []
        assert list(storage_root.glob("*.tmp")) == []

        with SessionFactory() as db:
            fail_row = db.query(ProcessingJob).filter(ProcessingJob.id == fail_id).one()
            assert fail_row.status == ProcessingStatus.FAILED
            assert "socket reset" in (fail_row.error_message or "").lower()
            assert fail_row.updated_at.tzinfo is None
    finally:
        engine.dispose()


def test_claim_next_pending_job_orders_oldest_first_and_prevents_sqlite_double_claim(
    tmp_path: Path,
) -> None:
    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "claim.db")
    try:
        base_dt = datetime(2026, 11, 1, 10, 0, 0)
        with SessionFactory() as db:
            for idx in range(3):
                db.add(
                    ProcessingJob(
                        id=f"job-{idx}",
                        idempotency_key=f"claim-key-{idx}",
                        status=ProcessingStatus.PENDING,
                        date_start="2026-10-01",
                        date_end=f"2026-10-0{idx + 1}",
                        cloud_pct=20.0,
                        min_pixel_area=20,
                        created_at=base_dt + timedelta(minutes=idx),
                        updated_at=base_dt + timedelta(minutes=idx),
                    )
                )
            db.commit()

        # Concurrent SQLite workers competing for 3 jobs across 8 threads
        barrier = threading.Barrier(8)

        def worker_claim(_: int) -> str | None:
            barrier.wait()
            with SessionFactory() as thread_db:
                claimed = scene_jobs.claim_next_pending_job(thread_db)
                return claimed.id if claimed is not None else None

        with ThreadPoolExecutor(max_workers=8) as pool:
            claimed_ids = [cid for cid in pool.map(worker_claim, range(8)) if cid is not None]

        assert len(claimed_ids) == 3
        assert set(claimed_ids) == {"job-0", "job-1", "job-2"}

        with SessionFactory() as db:
            for jid in ("job-0", "job-1", "job-2"):
                row = db.query(ProcessingJob).filter(ProcessingJob.id == jid).one()
                assert row.status == ProcessingStatus.PROCESSING
                assert row.started_at is not None
                assert row.updated_at is not None
            assert scene_jobs.claim_next_pending_job(db) is None

            # Sequential oldest-first check
            db.add_all(
                [
                    ProcessingJob(
                        id="seq-newer",
                        idempotency_key="seq-newer-k",
                        status=ProcessingStatus.PENDING,
                        date_start="2026-10-10",
                        date_end="2026-10-20",
                        cloud_pct=20.0,
                        min_pixel_area=20,
                        created_at=base_dt + timedelta(hours=2),
                        updated_at=base_dt + timedelta(hours=2),
                    ),
                    ProcessingJob(
                        id="seq-older",
                        idempotency_key="seq-older-k",
                        status=ProcessingStatus.PENDING,
                        date_start="2026-10-05",
                        date_end="2026-10-15",
                        cloud_pct=20.0,
                        min_pixel_area=20,
                        created_at=base_dt + timedelta(hours=1),
                        updated_at=base_dt + timedelta(hours=1),
                    ),
                ]
            )
            db.commit()
            first = scene_jobs.claim_next_pending_job(db)
            second = scene_jobs.claim_next_pending_job(db)
            assert first is not None and first.id == "seq-older"
            assert second is not None and second.id == "seq-newer"
    finally:
        engine.dispose()


def test_claim_next_pending_job_uses_skip_locked_on_postgresql() -> None:
    class _FakeBind:
        dialect = type("Dialect", (), {"name": "postgresql"})()

    class _FakeQuery:
        def __init__(self, job):
            self.job = job
            self.skip_locked_called = False

        def filter(self, *args, **kwargs):
            return self

        def order_by(self, *args, **kwargs):
            return self

        def with_for_update(self, *, skip_locked: bool = False):
            self.skip_locked_called = skip_locked
            return self

        def first(self):
            return self.job

    fake_job = ProcessingJob(
        id="pg-job-1",
        idempotency_key="pg-key-1",
        status=ProcessingStatus.PENDING,
        date_start="2026-10-01",
        date_end="2026-10-20",
        cloud_pct=20.0,
        min_pixel_area=20,
    )
    fake_query = _FakeQuery(fake_job)

    class _FakeSession:
        def get_bind(self):
            return _FakeBind()

        def query(self, model):
            return fake_query

        def commit(self):
            self.committed = True

        def refresh(self, obj):
            self.refreshed = obj

    fake_db = _FakeSession()
    claimed = scene_jobs.claim_next_pending_job(fake_db)  # type: ignore[arg-type]
    assert claimed is fake_job
    assert fake_query.skip_locked_called is True
    assert fake_job.status == ProcessingStatus.PROCESSING
    assert fake_job.started_at is not None


# ---------------------------------------------------------------------------
# 4. Stale-Job Watchdog
# ---------------------------------------------------------------------------


def test_recover_stale_jobs_retries_exhausts_max_retries_and_cleans_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage_root = tmp_path / "watchdog_rasters"
    storage_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("JOB_STALE_TIMEOUT_MINUTES", "30")

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "watchdog.db")
    now = datetime(2026, 11, 15, 12, 0, 0, tzinfo=timezone.utc)
    now_naive = now.replace(tzinfo=None)

    try:
        # Protected files: existing scene + JRC mask + active fresh job temp
        persisted_scene_path = storage_root / "angat_sentinel-2_2026-08-01_2026-08-20.tif"
        persisted_scene_path.write_bytes(b"persisted-scene")
        jrc_path = storage_root / "angat_jrc_max_extent.tif"
        jrc_path.write_bytes(b"jrc-cache")
        fresh_temp = storage_root / "angat_sentinel-2_2026-11-01_2026-11-15.tif.part"
        fresh_temp.write_bytes(b"active-in-progress")

        # Stale artifacts that MUST be cleaned
        stale_unreferenced_tif = storage_root / "angat_sentinel-2_2026-09-01_2026-09-20.tif"
        stale_unreferenced_tif.write_bytes(b"partial-stale-tif")
        stale_unreferenced_ndvi = (
            storage_root / "angat_sentinel-2_2026-09-01_2026-09-20.tif.ndvi.tif"
        )
        stale_unreferenced_ndvi.write_bytes(b"partial-stale-ndvi")
        orphan_tmp = storage_root / "aborted.tif.tmp"
        orphan_tmp.write_bytes(b"orphan-tmp")
        orphan_part = storage_root / "aborted.tif.part"
        orphan_part.write_bytes(b"orphan-part")

        with SessionFactory() as db:
            db.add(
                NdviScene(
                    capture_date=datetime(2026, 8, 20),
                    source="sentinel-2",
                    cloud_cover_pct=5.0,
                    geometry=from_shape(box(121.0, 14.8, 121.2, 15.0), srid=4326),
                    raster_ref=str(persisted_scene_path),
                    processing_status=ProcessingStatus.COMPLETE,
                )
            )
            # 1. Stale job within max_retries (retry_count=1 -> 2 <= 3) using started_at (tz-aware)
            db.add(
                ProcessingJob(
                    id="stale-retry",
                    idempotency_key="k-stale-retry",
                    status=ProcessingStatus.PROCESSING,
                    date_start="2026-09-01",
                    date_end="2026-09-20",
                    cloud_pct=20.0,
                    min_pixel_area=20,
                    retry_count=1,
                    max_retries=3,
                    started_at=now - timedelta(minutes=45),
                    updated_at=now_naive - timedelta(minutes=45),
                )
            )
            # 2. Stale job with started_at=None (falls back to updated_at) exceeding max_retries
            db.add(
                ProcessingJob(
                    id="stale-exhausted",
                    idempotency_key="k-stale-exhausted",
                    status=ProcessingStatus.PROCESSING,
                    date_start="2026-08-01",
                    date_end="2026-08-20",
                    cloud_pct=20.0,
                    min_pixel_area=20,
                    retry_count=3,
                    max_retries=3,
                    started_at=None,
                    updated_at=now_naive - timedelta(minutes=35),
                )
            )
            # 3. Fresh active job (started 5 min ago) -> MUST NOT be recovered
            db.add(
                ProcessingJob(
                    id="fresh-active",
                    idempotency_key="k-fresh-active",
                    status=ProcessingStatus.PROCESSING,
                    date_start="2026-11-01",
                    date_end="2026-11-15",
                    cloud_pct=20.0,
                    min_pixel_area=20,
                    retry_count=0,
                    max_retries=3,
                    started_at=now_naive - timedelta(minutes=5),
                    updated_at=now_naive - timedelta(minutes=5),
                )
            )
            # 4. Zero-retry stale job fails immediately on first timeout (next_retry=1 > 0)
            db.add(
                ProcessingJob(
                    id="stale-zero-retries",
                    idempotency_key="k-stale-zero",
                    status=ProcessingStatus.PROCESSING,
                    date_start="2026-09-21",
                    date_end="2026-09-30",
                    cloud_pct=20.0,
                    min_pixel_area=20,
                    retry_count=0,
                    max_retries=0,
                    started_at=now_naive - timedelta(minutes=31),
                    updated_at=now_naive - timedelta(minutes=31),
                )
            )
            db.commit()

            summary = scene_jobs.recover_stale_jobs(
                db,
                storage_root=storage_root,
                now=now,
            )

            assert summary["checked"] == 4
            assert summary["stale_found"] == 3
            assert summary["retried"] == 1
            assert summary["failed"] == 2
            assert summary["retried_job_ids"] == ["stale-retry"]
            assert set(summary["failed_job_ids"]) == {
                "stale-exhausted",
                "stale-zero-retries",
            }

            retry_row = db.query(ProcessingJob).filter(ProcessingJob.id == "stale-retry").one()
            assert retry_row.status == ProcessingStatus.PENDING
            assert retry_row.retry_count == 2
            assert retry_row.started_at is None

            exhausted_row = (
                db.query(ProcessingJob).filter(ProcessingJob.id == "stale-exhausted").one()
            )
            assert exhausted_row.status == ProcessingStatus.FAILED
            assert exhausted_row.retry_count == 4
            assert "max retries" in (exhausted_row.error_message or "").lower()

            fresh_row = db.query(ProcessingJob).filter(ProcessingJob.id == "fresh-active").one()
            assert fresh_row.status == ProcessingStatus.PROCESSING

            # Files check: stale unreferenced + orphan temps deleted, persisted/JRC/fresh kept
            assert not stale_unreferenced_tif.exists()
            assert not stale_unreferenced_ndvi.exists()
            assert not orphan_tmp.exists()
            assert not orphan_part.exists()
            assert persisted_scene_path.exists()
            assert jrc_path.exists()
            assert fresh_temp.exists()
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 5. Rolling YoY Window, Cold-Start Backfill, and Scheduled YoY Scan
# ---------------------------------------------------------------------------


def test_yoy_window_cold_start_backfill_and_scheduled_yoy_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    today = date(2026, 11, 15)
    assert scene_jobs.compute_yoy_window(today) == (
        "2026-10-26",
        "2026-11-15",
        "2025-10-16",
        "2025-12-15",
    )

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "scheduler.db")
    monkeypatch.setenv("SCAN_INTERVAL_DAYS", "4")
    try:
        with SessionFactory() as db:
            # 1. Empty DB -> cold-start backfill enqueues one PENDING job
            backfill = scene_jobs.ensure_cold_start_backfill(db, today=today)
            assert backfill is not None
            assert backfill.status == ProcessingStatus.PENDING
            assert backfill.trigger_source == "cold_start_backfill"
            assert (
                backfill.date_start,
                backfill.date_end,
                backfill.historical_date_start,
                backfill.historical_date_end,
            ) == scene_jobs.compute_yoy_window(today)

            # Calling again while PENDING returns None
            assert scene_jobs.ensure_cold_start_backfill(db, today=today) is None
            # Scheduled scan returns None while PENDING job exists
            assert scene_jobs.enqueue_scheduled_yoy_scan(db, today=today) is None

            # Even if cold-start FAILED on same day, same idempotency key prevents loop
            backfill.status = ProcessingStatus.FAILED
            backfill.error_message = "GEE outage"
            db.commit()
            assert scene_jobs.ensure_cold_start_backfill(db, today=today) is None

            # 2 days later (< SCAN_INTERVAL_DAYS=4), scheduled YoY stays idle
            assert (
                scene_jobs.enqueue_scheduled_yoy_scan(db, today=today + timedelta(days=2))
                is None
            )

            # 4 days later (>= SCAN_INTERVAL_DAYS=4), scheduled YoY enqueues next scan
            later = today + timedelta(days=4)
            sched = scene_jobs.enqueue_scheduled_yoy_scan(db, today=later)
            assert sched is not None
            assert sched.status == ProcessingStatus.PENDING
            assert sched.trigger_source == "scheduled_yoy"
            assert (
                sched.date_start,
                sched.date_end,
                sched.historical_date_start,
                sched.historical_date_end,
            ) == scene_jobs.compute_yoy_window(later)

            # Complete scheduled job and add an NdviScene captured on `later`
            sched.status = ProcessingStatus.COMPLETE
            db.add(
                NdviScene(
                    capture_date=datetime(2026, 11, 19, 10, 0, 0),
                    source="sentinel-2",
                    cloud_cover_pct=4.0,
                    geometry=from_shape(box(121.0, 14.8, 121.2, 15.0), srid=4326),
                    raster_ref="/tmp/latest.tif",
                    processing_status=ProcessingStatus.COMPLETE,
                )
            )
            db.commit()

            # Cold-start backfill never fires when NdviScene is non-empty
            assert scene_jobs.ensure_cold_start_backfill(db, today=later) is None
            # Respects NdviScene.capture_date for interval check
            assert (
                scene_jobs.enqueue_scheduled_yoy_scan(db, today=later + timedelta(days=3))
                is None
            )
            next_sched = scene_jobs.enqueue_scheduled_yoy_scan(
                db, today=later + timedelta(days=4)
            )
            assert next_sched is not None
            assert next_sched.trigger_source == "scheduled_yoy"
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 6. Worker Cycle, Startup Schema Wait, Bootstrap, Signals & Compose Config
# ---------------------------------------------------------------------------


def test_worker_cycle_runs_cold_start_backfill_then_skips_until_interval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage_root = tmp_path / "worker_rasters"
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(storage_root))
    monkeypatch.setenv("SCAN_INTERVAL_DAYS", "4")
    ml_persistence._ensure_ml_importable()
    from ingestion import fetch_scenes

    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "worker_cycle.db")
    monkeypatch.setattr(worker_module, "SessionLocal", SessionFactory)
    monkeypatch.setattr(scene_jobs, "SessionLocal", SessionFactory)

    def fake_query(query):
        return {"source": "sentinel-2", "count": 2}

    def fake_download(query, path, **kwargs):
        dest = Path(path)
        _write_7band_geotiff(dest)
        return dest, {"selected_source": "sentinel-2", "scene_count": 2, "composite_used": True}

    def fake_persist(db, **kwargs):
        geom = from_shape(box(121.1, 14.9, 121.2, 15.0), srid=4326)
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

    monkeypatch.setattr(fetch_scenes, "query_scenes", fake_query)
    monkeypatch.setattr(fetch_scenes, "download_composite_scene_with_metadata", fake_download)
    monkeypatch.setattr(
        fetch_scenes,
        "fetch_jrc_max_extent_mask",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(ml_persistence, "persist_downloaded_scene", fake_persist)

    day0 = date(2026, 11, 15)
    try:
        # Cycle 1 on empty DB -> enqueues cold_start_backfill -> claims -> executes -> COMPLETE
        res1 = worker_module.run_worker_cycle(today=day0)
        assert res1["backfill_job_id"] is not None
        assert res1["claimed_job_id"] == res1["backfill_job_id"]
        assert res1["executed_job_status"] == "complete"

        with SessionFactory() as db:
            assert db.query(NdviScene).count() == 1
            assert db.query(ProcessingJob).count() == 1

        # Cycle 2 on day0 + 2 -> no backfill, no YoY scan, no pending job
        res2 = worker_module.run_worker_cycle(today=day0 + timedelta(days=2))
        assert res2["backfill_job_id"] is None
        assert res2["scheduled_job_id"] is None
        assert res2["claimed_job_id"] is None

        # Cycle 3 on day0 + 4 -> enqueues scheduled_yoy -> claims -> executes -> COMPLETE
        res3 = worker_module.run_worker_cycle(today=day0 + timedelta(days=4))
        assert res3["scheduled_job_id"] is not None
        assert res3["claimed_job_id"] == res3["scheduled_job_id"]
        assert res3["executed_job_status"] == "complete"

        with SessionFactory() as db:
            assert db.query(NdviScene).count() == 2
            jobs = db.query(ProcessingJob).order_by(ProcessingJob.created_at.asc()).all()
            assert [j.trigger_source for j in jobs] == ["cold_start_backfill", "scheduled_yoy"]
    finally:
        engine.dispose()


def test_worker_main_waits_for_schema_bootstraps_and_stops_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "worker_startup.db"
    engine, SessionFactory = _create_isolated_session_factory(db_path, create_tables=False)
    monkeypatch.setattr(worker_module, "SessionLocal", SessionFactory)
    monkeypatch.setattr(scene_jobs, "SessionLocal", SessionFactory)
    monkeypatch.setenv("WORKER_POLL_SECONDS", "1")
    monkeypatch.delenv("BOOTSTRAP_ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_PASSWORD", raising=False)

    cycles: list[int] = []
    monkeypatch.setattr(
        worker_module,
        "run_worker_cycle",
        lambda **kwargs: cycles.append(1)
        or {
            "watchdog": {"stale_found": 0},
            "backfill_job_id": None,
            "scheduled_job_id": None,
            "claimed_job_id": None,
            "executed_job_status": None,
            "cleanup": {"deleted": 0},
        },
    )

    def delayed_migrate() -> None:
        time.sleep(0.15)
        Base.metadata.create_all(bind=engine)

    migrator = threading.Thread(target=delayed_migrate, daemon=True)
    migrator.start()
    try:
        exit_code = worker_module.main(
            max_cycles=1,
            schema_timeout_seconds=5.0,
            schema_poll_interval=0.05,
        )
        assert exit_code == 0
        assert cycles == [1]
        with SessionFactory() as db:
            assert db.query(WatershedBoundary).count() == 1
            assert db.query(MunicipalityBoundary).count() == 3
    finally:
        migrator.join(timeout=2.0)
        engine.dispose()


def test_worker_main_handles_sigint_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, SessionFactory = _create_isolated_session_factory(tmp_path / "worker_sigint.db")
    monkeypatch.setattr(worker_module, "SessionLocal", SessionFactory)
    monkeypatch.setattr(scene_jobs, "SessionLocal", SessionFactory)
    monkeypatch.setenv("WORKER_POLL_SECONDS", "60")
    monkeypatch.delenv("BOOTSTRAP_ADMIN_EMAIL", raising=False)
    monkeypatch.delenv("BOOTSTRAP_ADMIN_PASSWORD", raising=False)

    with SessionFactory() as db:
        db.add(
            ProcessingJob(
                id="startup-stale-1",
                idempotency_key="k-startup-stale",
                status=ProcessingStatus.PROCESSING,
                date_start="2026-10-01",
                date_end="2026-10-20",
                cloud_pct=20.0,
                min_pixel_area=20,
                retry_count=0,
                max_retries=3,
                started_at=datetime.now(timezone.utc).replace(tzinfo=None)
                - timedelta(minutes=60),
                updated_at=datetime.now(timezone.utc).replace(tzinfo=None)
                - timedelta(minutes=60),
            )
        )
        db.commit()

    def trigger_sigint_on_cycle(**kwargs):
        signal.raise_signal(signal.SIGINT)
        return {
            "watchdog": {"stale_found": 0},
            "backfill_job_id": None,
            "scheduled_job_id": None,
            "claimed_job_id": None,
            "executed_job_status": None,
            "cleanup": {"deleted": 0},
        }

    monkeypatch.setattr(worker_module, "run_worker_cycle", trigger_sigint_on_cycle)
    try:
        started = time.monotonic()
        exit_code = worker_module.main(schema_timeout_seconds=2.0, schema_poll_interval=0.05)
        elapsed = time.monotonic() - started
        assert exit_code == 0
        assert elapsed < 2.0
        with SessionFactory() as db:
            recovered = (
                db.query(ProcessingJob)
                .filter(ProcessingJob.id == "startup-stale-1")
                .one()
            )
            assert recovered.status == ProcessingStatus.PENDING
            assert recovered.retry_count == 1
            assert recovered.started_at is None
    finally:
        engine.dispose()


def test_docker_compose_defines_worker_and_backend_cold_start_command() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    compose_text = (repo_root / "docker-compose.yml").read_text(encoding="utf-8")

    assert "worker:" in compose_text
    assert "python -m app.worker" in compose_text
    assert "tanaw-raster-data:/var/lib/tanaw/rasters" in compose_text
    assert "./backend/app:/app/app" in compose_text
    assert "SCAN_INTERVAL_DAYS" in compose_text
    assert "JOB_STALE_TIMEOUT_MINUTES" in compose_text
    assert "RASTER_RETENTION_DAYS" in compose_text
    assert "RASTER_STORAGE_ROOT" in compose_text
    assert "WORKER_POLL_SECONDS" in compose_text
    assert "condition: service_healthy" in compose_text
    assert "condition: service_started" in compose_text
    assert (
        'alembic upgrade head && python -m app.bootstrap && uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload'
        in compose_text
    )
