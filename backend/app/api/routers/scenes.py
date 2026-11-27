import inspect
import os
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.routers.auth import require_province_admin
from app.core.authorization import require_reviewer
from app.core.deps import get_current_user
from app.core.enums import ProcessingStatus
from app.db.session import SessionLocal, get_db
from app.models.models import NdviScene, ProcessingJob, User
from app.schemas.scenes import MockProcessOut, ProcessingJobOut, SceneImageOut, SceneOut
from app.services import raster_storage
from app.services.feedback_export import export_verified_feedback
from app.services.scene_jobs import enqueue_processing_job, run_real_scene_job

router = APIRouter()
_run_real_scene_job = run_real_scene_job


def _uses_custom_session_bind(db: Session) -> bool:
    default_bind = SessionLocal.kw.get("bind")
    current_bind = db.get_bind()
    return (
        current_bind is not None
        and default_bind is not None
        and current_bind is not default_bind
    )


@router.post("/mock-process", response_model=MockProcessOut)
def process_mock_scene(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Run deterministic ML data through persistence for local integration tests."""
    require_reviewer(current_user)
    if os.getenv("ENABLE_MOCK_ML", "false").lower() != "true":
        raise HTTPException(status_code=404, detail="Mock ML processing is disabled")

    from app.services.ml_persistence import persist_mock_scene_result

    scene = persist_mock_scene_result(db)
    return MockProcessOut(
        scene_id=scene.id,
        event_count=len(scene.events),
        source=scene.source,
        raster_ref=scene.raster_ref,
    )


@router.post("/real-process", response_model=ProcessingJobOut, status_code=status.HTTP_202_ACCEPTED)
def process_real_scene(
    date_start: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$"),
    date_end: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$"),
    historical_date_start: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    historical_date_end: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    cloud_pct: float = Query(20.0, ge=0.0, le=100.0),
    min_pixel_area: int = Query(20, ge=1),
    run_inline: bool = Query(False),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_reviewer(current_user)
    job, _ = enqueue_processing_job(
        db,
        date_start=date_start,
        date_end=date_end,
        historical_date_start=historical_date_start,
        historical_date_end=historical_date_end,
        cloud_pct=cloud_pct,
        min_pixel_area=min_pixel_area,
        trigger_source="manual",
    )
    if run_inline and job.status == ProcessingStatus.PENDING:
        if (
            "db" in inspect.signature(_run_real_scene_job).parameters
            and _uses_custom_session_bind(db)
        ):
            _run_real_scene_job(job.id, db=db)
        else:
            _run_real_scene_job(job.id)
        db.expire_all()
        refreshed = db.query(ProcessingJob).filter(ProcessingJob.id == job.id).first()
        if refreshed is not None:
            job = refreshed
    return _job_response(job, db)


@router.get("/processing-jobs/{job_id}", response_model=ProcessingJobOut)
def get_processing_job(
    job_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Processing job not found")
    return _job_response(job, db)


@router.post("/export-feedback")
def export_feedback_dataset(
    db: Session = Depends(get_db),
    _: User = Depends(require_province_admin),
):
    """Export reviewer-verified detections to a training CSV (province-wide admins only)."""
    output_path = raster_storage.get_raster_storage_root() / "feedback" / "verified_feedback.csv"
    return export_verified_feedback(db, output_path)


def _job_response(job: ProcessingJob, db: Session | None = None) -> ProcessingJobOut:
    status_value = job.status.value if hasattr(job.status, "value") else str(job.status)
    fallback_used = False
    quality_warnings: list[str] = []
    if job.scene_id is not None and db is not None:
        scene = db.query(NdviScene).filter(NdviScene.id == job.scene_id).first()
        if scene is not None:
            from app.services.ml_persistence import read_scene_metadata

            meta = read_scene_metadata(scene.raster_ref, scene.source)
            fallback_used = bool(meta["fallback_used"])
            quality_warnings = list(meta["quality_warnings"])
    return ProcessingJobOut(
        job_id=job.id,
        status=status_value.lower(),
        scene_id=job.scene_id,
        error_message=job.error_message,
        fallback_used=fallback_used,
        quality_warnings=quality_warnings,
        retry_count=int(job.retry_count) if job.retry_count is not None else 0,
        max_retries=int(job.max_retries) if job.max_retries is not None else 3,
        trigger_source=job.trigger_source or "manual",
    )


def _scene_response(scene: NdviScene) -> SceneOut:
    from app.services.ml_persistence import read_scene_metadata

    meta = read_scene_metadata(scene.raster_ref, scene.source)
    status_value = (
        scene.processing_status.value
        if hasattr(scene.processing_status, "value")
        else str(scene.processing_status)
    )
    return SceneOut(
        id=scene.id,
        capture_date=scene.capture_date,
        source=scene.source,
        cloud_cover_pct=scene.cloud_cover_pct,
        raster_ref=scene.raster_ref,
        processing_status=status_value.lower(),
        fallback_used=meta["fallback_used"],
        imagery_mode=meta["imagery_mode"],
        usable_coverage_pct=meta.get("usable_coverage_pct"),
        low_usable_coverage=bool(meta.get("low_usable_coverage", False)),
        quality_warnings=meta["quality_warnings"],
        processing_metadata=meta["processing_metadata"],
    )


@router.get("", response_model=list[SceneOut])
def list_scenes(
    from_: Optional[datetime] = Query(None, alias="from"),
    to: Optional[datetime] = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(NdviScene).filter(NdviScene.processing_status == ProcessingStatus.COMPLETE)

    if from_:
        query = query.filter(NdviScene.capture_date >= from_)
    if to:
        query = query.filter(NdviScene.capture_date <= to)

    scenes = query.order_by(NdviScene.capture_date.asc()).all()
    return [_scene_response(scene) for scene in scenes]


@router.get("/{scene_id}/image", response_model=SceneImageOut)
def get_scene_image(
    scene_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    scene = db.query(NdviScene).filter(NdviScene.id == scene_id).first()
    if scene is None:
        raise HTTPException(status_code=404, detail="Scene not found")

    image_url = f"/scenes/{scene.id}/true-color"

    return SceneImageOut(
        scene_id=scene.id,
        image_url=image_url,
        capture_date=scene.capture_date,
    )


def _derived_raster_response(scene: NdviScene, suffix: str) -> FileResponse:
    if urlparse(scene.raster_ref).scheme:
        raise HTTPException(status_code=404, detail="Raster is not stored locally")
    raster_path = Path(scene.raster_ref)
    derived_path = Path(f"{scene.raster_ref}.{suffix}.tif").resolve()
    source_path = raster_path.resolve()
    if source_path.parent not in derived_path.parents or not derived_path.is_file():
        raise HTTPException(status_code=404, detail="Derived raster is not available")
    return FileResponse(
        derived_path,
        media_type="image/tiff",
        filename=derived_path.name,
    )


@router.get("/{scene_id}/ndvi")
def get_scene_ndvi(
    scene_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    scene = db.query(NdviScene).filter(NdviScene.id == scene_id).first()
    if scene is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    return _derived_raster_response(scene, "ndvi")


@router.get("/{scene_id}/true-color")
def get_scene_true_color(
    scene_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    scene = db.query(NdviScene).filter(NdviScene.id == scene_id).first()
    if scene is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    return _derived_raster_response(scene, "true-color")


@router.get("/{scene_id}/change-map")
def get_scene_change_map(
    scene_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    scene = db.query(NdviScene).filter(NdviScene.id == scene_id).first()
    if scene is None:
        raise HTTPException(status_code=404, detail="Scene not found")
    return _derived_raster_response(scene, "change-map")
