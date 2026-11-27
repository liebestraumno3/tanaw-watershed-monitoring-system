"""Durable processing job lifecycle, watchdog recovery, and YoY scheduling helpers."""
from __future__ import annotations

import hashlib
import logging
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.core.config import parse_int_env
from app.core.enums import ProcessingStatus
from app.db.session import SessionLocal
from app.models.models import NdviScene, ProcessingJob
from app.services import raster_storage

logger = logging.getLogger(__name__)

DEFAULT_SCAN_INTERVAL_DAYS = 4
DEFAULT_JOB_STALE_TIMEOUT_MINUTES = 30
DEFAULT_MAX_RETRIES = 3
VALID_TRIGGER_SOURCES = frozenset({"manual", "scheduled_yoy", "cold_start_backfill"})


def _utcnow_naive(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc).replace(tzinfo=None)
    if now.tzinfo is not None:
        return now.astimezone(timezone.utc).replace(tzinfo=None)
    return now


def _to_utc_naive(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _coerce_date(value: date | datetime | None) -> date:
    if value is None:
        return datetime.now(timezone.utc).date()
    if isinstance(value, datetime):
        return value.date()
    return value


def compute_idempotency_key(
    *,
    date_start: str,
    date_end: str,
    historical_date_start: str | None = None,
    historical_date_end: str | None = None,
    cloud_pct: float = 20.0,
    min_pixel_area: int = 20,
) -> str:
    """Compute the deterministic SHA-256 idempotency key for a scene processing request."""
    key_value = "|".join(
        [
            date_start,
            date_end,
            historical_date_start or "",
            historical_date_end or "",
            str(float(cloud_pct)),
            str(int(min_pixel_area)),
        ]
    )
    return hashlib.sha256(key_value.encode("utf-8")).hexdigest()


def enqueue_processing_job(
    db: Session,
    *,
    date_start: str,
    date_end: str,
    historical_date_start: str | None = None,
    historical_date_end: str | None = None,
    cloud_pct: float = 20.0,
    min_pixel_area: int = 20,
    max_retries: int = DEFAULT_MAX_RETRIES,
    trigger_source: str = "manual",
) -> tuple[ProcessingJob, bool]:
    """Idempotently enqueue a durable PENDING ProcessingJob.

    Returns ``(job, created)`` where ``created`` is ``False`` when a job with the
    same deterministic ``idempotency_key`` already exists.
    """
    normalized_source = (trigger_source or "manual").strip().lower()
    if normalized_source not in VALID_TRIGGER_SOURCES:
        raise ValueError(f"Unsupported trigger_source: {trigger_source!r}")

    idempotency_key = compute_idempotency_key(
        date_start=date_start,
        date_end=date_end,
        historical_date_start=historical_date_start,
        historical_date_end=historical_date_end,
        cloud_pct=cloud_pct,
        min_pixel_area=min_pixel_area,
    )
    existing = (
        db.query(ProcessingJob)
        .filter(ProcessingJob.idempotency_key == idempotency_key)
        .first()
    )
    if existing is not None:
        return existing, False

    now = _utcnow_naive()
    job = ProcessingJob(
        id=str(uuid4()),
        idempotency_key=idempotency_key,
        status=ProcessingStatus.PENDING,
        date_start=date_start,
        date_end=date_end,
        historical_date_start=historical_date_start,
        historical_date_end=historical_date_end,
        cloud_pct=float(cloud_pct),
        min_pixel_area=int(min_pixel_area),
        retry_count=0,
        max_retries=max(0, int(max_retries)),
        started_at=None,
        trigger_source=normalized_source,
        created_at=now,
        updated_at=now,
    )
    db.add(job)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing_after_race = (
            db.query(ProcessingJob)
            .filter(ProcessingJob.idempotency_key == idempotency_key)
            .first()
        )
        if existing_after_race is not None:
            return existing_after_race, False
        raise
    db.refresh(job)
    return job, True


def _remove_temp_file(path: Path) -> None:
    try:
        if path.is_file():
            path.unlink()
    except OSError as exc:
        logger.warning("Failed to remove temporary artifact %s: %s", path, exc)


def _atomic_download_scene(
    fetch_scenes_mod: Any,
    query: Any,
    final_path: Path,
    *,
    job_id: str,
    created_temp_paths: list[Path],
) -> tuple[Path, dict[str, Any]]:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = Path(f"{final_path}.{job_id[:8]}.part")
    created_temp_paths.append(temp_path)
    scale_m = getattr(fetch_scenes_mod, "recommended_scale_m", lambda _s: 10)(query.source)
    _, download_meta = fetch_scenes_mod.download_composite_scene_with_metadata(
        query,
        temp_path,
        scale_m=scale_m,
        tile_count=4,
        ee_module=None,
    )
    if temp_path.is_file():
        os.replace(temp_path, final_path)
    return final_path, download_meta


def run_real_scene_job(job_id: str, *, db: Session | None = None) -> None:
    """Execute satellite scene ingestion, ML inference, and persistence for a job."""
    owns_session = db is None
    session = db if db is not None else SessionLocal()
    created_temp_paths: list[Path] = []
    try:
        job = session.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
        if job is None:
            return
        now = _utcnow_naive()
        job.status = ProcessingStatus.PROCESSING
        if job.started_at is None:
            job.started_at = now
        job.updated_at = now
        session.commit()

        from app.services import ml_persistence

        ml_persistence._ensure_ml_importable()
        from ingestion import fetch_scenes

        query = fetch_scenes.SceneQuery(job.date_start, job.date_end, job.cloud_pct)
        metadata = fetch_scenes.query_scenes(query)
        if metadata["count"] == 0:
            raise RuntimeError("No matching Sentinel-2 or Landsat scenes")

        effective_cloud_pct = float(metadata.get("effective_cloud_pct", job.cloud_pct))
        data_root = raster_storage.get_raster_storage_root()
        raster_path = data_root / f"angat_{metadata['source']}_{job.date_start}_{job.date_end}.tif"
        selected_query = fetch_scenes.SceneQuery(
            job.date_start,
            job.date_end,
            effective_cloud_pct,
            metadata["source"],
        )
        _, download_meta = _atomic_download_scene(
            fetch_scenes,
            selected_query,
            raster_path,
            job_id=job_id,
            created_temp_paths=created_temp_paths,
        )
        dl_effective_cloud = download_meta.get("effective_cloud_pct", effective_cloud_pct)
        current_meta = fetch_scenes.build_acquisition_metadata(
            query.source,
            download_meta["selected_source"],
            download_meta["scene_count"],
            composite_used=download_meta["composite_used"],
            effective_cloud_pct=dl_effective_cloud,
            requested_cloud_pct=query.cloud_pct,
        )

        historical_path: Path | None = None
        historical_meta: dict[str, Any] | None = None
        historical_source: str | None = None
        if job.historical_date_start and job.historical_date_end:
            historical_query = fetch_scenes.SceneQuery(
                job.historical_date_start,
                job.historical_date_end,
                job.cloud_pct,
            )
            historical_metadata = fetch_scenes.query_scenes(historical_query)
            if historical_metadata["count"] == 0:
                raise RuntimeError(
                    "No historical Sentinel-2 or Landsat scene matched the requested range"
                )
            hist_effective_cloud_pct = float(
                historical_metadata.get("effective_cloud_pct", job.cloud_pct)
            )
            historical_source = historical_metadata["source"]
            historical_path = data_root / (
                f"angat_{historical_source}_{job.historical_date_start}_{job.historical_date_end}.tif"
            )
            selected_historical_query = fetch_scenes.SceneQuery(
                job.historical_date_start,
                job.historical_date_end,
                hist_effective_cloud_pct,
                historical_source,
            )
            _, hist_download_meta = _atomic_download_scene(
                fetch_scenes,
                selected_historical_query,
                historical_path,
                job_id=job_id,
                created_temp_paths=created_temp_paths,
            )
            hist_dl_effective_cloud = hist_download_meta.get(
                "effective_cloud_pct", hist_effective_cloud_pct
            )
            historical_meta = fetch_scenes.build_acquisition_metadata(
                historical_query.source,
                hist_download_meta["selected_source"],
                hist_download_meta["scene_count"],
                composite_used=hist_download_meta["composite_used"],
                effective_cloud_pct=hist_dl_effective_cloud,
                requested_cloud_pct=historical_query.cloud_pct,
            )

        jrc_water_mask_path = None
        if hasattr(fetch_scenes, "fetch_jrc_max_extent_mask"):
            try:
                jrc_water_mask_path = fetch_scenes.fetch_jrc_max_extent_mask(
                    data_root / "angat_jrc_max_extent.tif"
                )
            except Exception as exc:
                logger.warning(
                    "JRC max_extent water mask fetch unavailable; using spectral shoreline guard: %s",
                    exc,
                )

        persist_kwargs: dict[str, Any] = {
            "raster_path": str(raster_path),
            "capture_date": datetime.fromisoformat(job.date_end),
            "source": metadata["source"],
            "cloud_cover_pct": job.cloud_pct,
            "historical_raster_path": str(historical_path) if historical_path else None,
            "historical_source": historical_source,
            "min_pixel_area": job.min_pixel_area,
            "scene_metadata": current_meta,
            "historical_metadata": historical_meta,
            "date_start": job.date_start,
            "date_end": job.date_end,
            "historical_date_start": job.historical_date_start,
            "historical_date_end": job.historical_date_end,
            "enrich_compound_signals": True,
        }
        if jrc_water_mask_path is not None:
            persist_kwargs["water_mask_path"] = str(jrc_water_mask_path)

        scene = ml_persistence.persist_downloaded_scene(session, **persist_kwargs)
        job.scene_id = scene.id
        job.status = ProcessingStatus.COMPLETE
        job.error_message = None
        job.updated_at = _utcnow_naive()
        session.commit()
        try:
            from app.services import notification_dispatcher

            notification_dispatcher.dispatch_scheduled_degradation_alerts(
                session,
                scene=scene,
                trigger_source=job.trigger_source or "manual",
            )
        except Exception as exc:
            logger.warning(
                "Outbound alert dispatch failed unexpectedly for job %s (scene %s): %s",
                job_id,
                getattr(scene, "id", None),
                exc,
            )
    except Exception as exc:
        logger.exception("Processing job %s failed: %s", job_id, exc)
        session.rollback()
        failed_job = session.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
        if failed_job is not None:
            failed_job.status = ProcessingStatus.FAILED
            failed_job.error_message = str(exc)[:500]
            failed_job.updated_at = _utcnow_naive()
            session.commit()
    finally:
        for temp_path in created_temp_paths:
            _remove_temp_file(temp_path)
        if owns_session:
            session.close()


def claim_next_pending_job(db: Session) -> ProcessingJob | None:
    """Safely claim the oldest PENDING job and transition it to PROCESSING."""
    bind = db.get_bind()
    dialect_name = bind.dialect.name if bind is not None else ""
    if dialect_name == "postgresql":
        job = (
            db.query(ProcessingJob)
            .filter(ProcessingJob.status == ProcessingStatus.PENDING)
            .order_by(ProcessingJob.created_at.asc(), ProcessingJob.id.asc())
            .with_for_update(skip_locked=True)
            .first()
        )
        if job is None:
            return None
        now = _utcnow_naive()
        job.status = ProcessingStatus.PROCESSING
        job.started_at = now
        job.updated_at = now
        db.commit()
        db.refresh(job)
        return job

    for attempt in range(10):
        try:
            candidate_row = (
                db.query(ProcessingJob.id)
                .filter(ProcessingJob.status == ProcessingStatus.PENDING)
                .order_by(ProcessingJob.created_at.asc(), ProcessingJob.id.asc())
                .first()
            )
            if candidate_row is None:
                return None
            candidate_id = candidate_row[0]
            # Release clean read lock before conditional UPDATE so concurrent SQLite
            # connections wait cleanly instead of deadlocking on lock promotion.
            if db.in_transaction() and not db.new and not db.dirty and not db.deleted:
                db.rollback()
            now = _utcnow_naive()
            updated = (
                db.query(ProcessingJob)
                .filter(
                    ProcessingJob.id == candidate_id,
                    ProcessingJob.status == ProcessingStatus.PENDING,
                )
                .update(
                    {
                        ProcessingJob.status: ProcessingStatus.PROCESSING,
                        ProcessingJob.started_at: now,
                        ProcessingJob.updated_at: now,
                    },
                    synchronize_session=False,
                )
            )
            db.commit()
            if updated == 1:
                db.expire_all()
                return (
                    db.query(ProcessingJob)
                    .filter(ProcessingJob.id == candidate_id)
                    .first()
                )
            db.expire_all()
        except OperationalError as exc:
            db.rollback()
            if "locked" not in str(exc).lower() or attempt >= 9:
                raise
            time.sleep(0.02 * (attempt + 1))
    return None


def recover_stale_jobs(
    db: Session,
    *,
    stale_timeout_minutes: int | None = None,
    storage_root: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Recover hung PROCESSING jobs beyond timeout and clean partial temp artifacts."""
    eff_timeout = (
        parse_int_env(
            "JOB_STALE_TIMEOUT_MINUTES",
            DEFAULT_JOB_STALE_TIMEOUT_MINUTES,
            minimum=1,
        )
        if stale_timeout_minutes is None
        else max(0, int(stale_timeout_minutes))
    )
    eff_now = _utcnow_naive(now)
    cutoff = eff_now - timedelta(minutes=eff_timeout)

    processing_jobs = (
        db.query(ProcessingJob)
        .filter(ProcessingJob.status == ProcessingStatus.PROCESSING)
        .order_by(ProcessingJob.created_at.asc(), ProcessingJob.id.asc())
        .all()
    )

    stale_jobs: list[ProcessingJob] = []
    active_jobs: list[ProcessingJob] = []
    for job in processing_jobs:
        ref_ts = (
            _to_utc_naive(job.started_at)
            or _to_utc_naive(job.updated_at)
            or _to_utc_naive(job.created_at)
        )
        if ref_ts is not None and ref_ts < cutoff:
            stale_jobs.append(job)
        else:
            active_jobs.append(job)

    cleaned_files = raster_storage.cleanup_stale_job_artifacts(
        db,
        storage_root=storage_root,
        stale_jobs=stale_jobs,
        active_jobs=active_jobs,
    )

    retried_job_ids: list[str] = []
    failed_job_ids: list[str] = []
    for job in stale_jobs:
        next_retry = int(job.retry_count or 0) + 1
        effective_max_retries = (
            DEFAULT_MAX_RETRIES if job.max_retries is None else int(job.max_retries)
        )
        job.retry_count = next_retry
        job.updated_at = eff_now
        if next_retry <= effective_max_retries:
            job.status = ProcessingStatus.PENDING
            job.started_at = None
            retried_job_ids.append(job.id)
        else:
            job.status = ProcessingStatus.FAILED
            job.error_message = (
                f"Processing job timed out after {eff_timeout} minutes and exceeded "
                f"max retries ({effective_max_retries})"
            )
            failed_job_ids.append(job.id)

    if stale_jobs:
        db.commit()

    return {
        "checked": len(processing_jobs),
        "stale_found": len(stale_jobs),
        "retried": len(retried_job_ids),
        "failed": len(failed_job_ids),
        "retried_job_ids": retried_job_ids,
        "failed_job_ids": failed_job_ids,
        "cleaned_files": cleaned_files,
        "stale_timeout_minutes": eff_timeout,
    }


def compute_yoy_window(today: date | None = None) -> tuple[str, str, str, str]:
    """Return rolling current (20-day) and year-over-year baseline (60-day) ISO bounds."""
    eff_today = _coerce_date(today)
    return (
        (eff_today - timedelta(days=20)).isoformat(),
        eff_today.isoformat(),
        (eff_today - timedelta(days=395)).isoformat(),
        (eff_today - timedelta(days=335)).isoformat(),
    )


def _has_active_job(db: Session) -> bool:
    return (
        db.query(ProcessingJob.id)
        .filter(
            ProcessingJob.status.in_(
                [ProcessingStatus.PENDING, ProcessingStatus.PROCESSING]
            )
        )
        .first()
        is not None
    )


def ensure_cold_start_backfill(
    db: Session,
    *,
    today: date | None = None,
    cloud_pct: float = 20.0,
    min_pixel_area: int = 20,
) -> ProcessingJob | None:
    """Enqueue one cold-start YoY backfill job when no scenes or active jobs exist."""
    if db.query(NdviScene.id).first() is not None:
        return None
    if _has_active_job(db):
        return None

    date_start, date_end, hist_start, hist_end = compute_yoy_window(today)
    job, created = enqueue_processing_job(
        db,
        date_start=date_start,
        date_end=date_end,
        historical_date_start=hist_start,
        historical_date_end=hist_end,
        cloud_pct=cloud_pct,
        min_pixel_area=min_pixel_area,
        trigger_source="cold_start_backfill",
    )
    return job if created else None


def enqueue_scheduled_yoy_scan(
    db: Session,
    *,
    today: date | None = None,
    scan_interval_days: int | None = None,
    cloud_pct: float = 20.0,
    min_pixel_area: int = 20,
) -> ProcessingJob | None:
    """Enqueue a rolling YoY scan when SCAN_INTERVAL_DAYS has elapsed since the last scan."""
    if _has_active_job(db):
        return None

    eff_today = _coerce_date(today)
    eff_interval = (
        parse_int_env("SCAN_INTERVAL_DAYS", DEFAULT_SCAN_INTERVAL_DAYS, minimum=1)
        if scan_interval_days is None
        else max(1, int(scan_interval_days))
    )

    candidate_dates: list[date] = []
    latest_scene = (
        db.query(NdviScene)
        .order_by(NdviScene.capture_date.desc(), NdviScene.id.desc())
        .first()
    )
    if latest_scene is not None and latest_scene.capture_date is not None:
        candidate_dates.append(_coerce_date(latest_scene.capture_date))

    latest_auto_job = (
        db.query(ProcessingJob)
        .filter(
            ProcessingJob.status.in_([ProcessingStatus.COMPLETE, ProcessingStatus.FAILED]),
            ProcessingJob.trigger_source.in_(["scheduled_yoy", "cold_start_backfill"]),
        )
        .order_by(ProcessingJob.date_end.desc(), ProcessingJob.updated_at.desc())
        .first()
    )
    if latest_auto_job is not None and latest_auto_job.date_end:
        try:
            candidate_dates.append(date.fromisoformat(latest_auto_job.date_end))
        except ValueError as exc:
            logger.warning(
                "Ignoring invalid date_end %r on job %s: %s",
                latest_auto_job.date_end,
                latest_auto_job.id,
                exc,
            )

    if not candidate_dates:
        return None

    last_date = max(candidate_dates)
    if (eff_today - last_date).days < eff_interval:
        return None

    date_start, date_end, hist_start, hist_end = compute_yoy_window(eff_today)
    job, created = enqueue_processing_job(
        db,
        date_start=date_start,
        date_end=date_end,
        historical_date_start=hist_start,
        historical_date_end=hist_end,
        cloud_pct=cloud_pct,
        min_pixel_area=min_pixel_area,
        trigger_source="scheduled_yoy",
    )
    return job if created else None
