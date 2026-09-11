import os
import hashlib
from uuid import uuid4
from pathlib import Path
from urllib.parse import urlparse

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from typing import Optional
from datetime import datetime

from app.db.session import get_db, SessionLocal
from app.core.deps import get_current_user
from app.core.authorization import require_reviewer
from app.models.models import NdviScene, ProcessingJob, User
from app.core.enums import ProcessingStatus
from app.schemas.scenes import SceneOut, SceneImageOut, MockProcessOut, ProcessingJobOut

router = APIRouter()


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
    background_tasks: BackgroundTasks,
    date_start: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$"),
    date_end: str = Query(..., pattern=r"^\d{4}-\d{2}-\d{2}$"),
    historical_date_start: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    historical_date_end: str | None = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    cloud_pct: float = Query(20.0, ge=0.0, le=100.0),
    min_pixel_area: int = Query(20, ge=1),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_reviewer(current_user)
    key_value = "|".join([
        date_start,
        date_end,
        historical_date_start or "",
        historical_date_end or "",
        str(cloud_pct),
        str(min_pixel_area),
    ])
    idempotency_key = hashlib.sha256(key_value.encode("utf-8")).hexdigest()
    existing = db.query(ProcessingJob).filter(
        ProcessingJob.idempotency_key == idempotency_key
    ).first()
    if existing is not None:
        return _job_response(existing)

    job = ProcessingJob(
        id=str(uuid4()),
        idempotency_key=idempotency_key,
        status=ProcessingStatus.PENDING,
        date_start=date_start,
        date_end=date_end,
        historical_date_start=historical_date_start,
        historical_date_end=historical_date_end,
        cloud_pct=cloud_pct,
        min_pixel_area=min_pixel_area,
    )
    db.add(job)
    db.commit()
    background_tasks.add_task(_run_real_scene_job, job.id)
    return _job_response(job)


@router.get("/processing-jobs/{job_id}", response_model=ProcessingJobOut)
def get_processing_job(
    job_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Processing job not found")
    return _job_response(job)


def _job_response(job: ProcessingJob) -> ProcessingJobOut:
    status_value = job.status.value if hasattr(job.status, "value") else str(job.status)
    return ProcessingJobOut(
        job_id=job.id,
        status=status_value.lower(),
        scene_id=job.scene_id,
        error_message=job.error_message,
    )


def _run_real_scene_job(job_id: str) -> None:
    from datetime import datetime, timezone

    db = SessionLocal()
    try:
        job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
        if job is None:
            return
        job.status = ProcessingStatus.PROCESSING
        job.updated_at = datetime.now(timezone.utc)
        db.commit()

        from app.services.ml_persistence import _ensure_ml_importable, persist_downloaded_scene

        _ensure_ml_importable()
        from ingestion.fetch_scenes import SceneQuery, download_first_scene, query_scenes

        query = SceneQuery(job.date_start, job.date_end, job.cloud_pct)
        metadata = query_scenes(query)
        if metadata["count"] == 0:
            raise RuntimeError("No matching Sentinel-2 or Landsat scenes")
        data_root = Path("/ml/data/raw") if Path("/ml").is_dir() else Path(__file__).resolve().parents[3] / "ml" / "data" / "raw"
        data_root.mkdir(parents=True, exist_ok=True)
        raster_path = data_root / f"angat_{metadata['source']}_{job.date_start}_{job.date_end}.tif"
        selected_query = SceneQuery(job.date_start, job.date_end, job.cloud_pct, metadata["source"])
        download_first_scene(selected_query, raster_path, scale_m=10, tile_count=4, ee_module=None)
        historical_path = None
        if job.historical_date_start and job.historical_date_end:
            historical_query = SceneQuery(
                job.historical_date_start,
                job.historical_date_end,
                job.cloud_pct,
                metadata["source"],
            )
            historical_metadata = query_scenes(historical_query)
            if historical_metadata["source"] != metadata["source"] or historical_metadata["count"] == 0:
                raise RuntimeError("No same-source historical scene matched the requested range")
            historical_path = data_root / (
                f"angat_{metadata['source']}_{job.historical_date_start}_{job.historical_date_end}.tif"
            )
            download_first_scene(historical_query, historical_path, scale_m=10, tile_count=4, ee_module=None)
        scene = persist_downloaded_scene(
            db,
            raster_path=str(raster_path),
            capture_date=datetime.fromisoformat(job.date_end),
            source=metadata["source"],
            cloud_cover_pct=job.cloud_pct,
            historical_raster_path=str(historical_path) if historical_path else None,
            min_pixel_area=job.min_pixel_area,
        )
        job.scene_id = scene.id
        job.status = ProcessingStatus.COMPLETE
        job.updated_at = datetime.now(timezone.utc)
        db.commit()
    except Exception as exc:
        db.rollback()
        job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
        if job is not None:
            job.status = ProcessingStatus.FAILED
            job.error_message = str(exc)[:500]
            job.updated_at = datetime.now(timezone.utc)
            db.commit()
    finally:
        db.close()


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

    return query.order_by(NdviScene.capture_date.asc()).all()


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
