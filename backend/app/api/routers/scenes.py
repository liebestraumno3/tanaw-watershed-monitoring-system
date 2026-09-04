from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import Optional
from datetime import datetime

from app.db.session import get_db
from app.core.deps import get_current_user
from app.models.models import NdviScene, User
from app.core.enums import ProcessingStatus
from app.schemas.scenes import SceneOut, SceneImageOut

router = APIRouter()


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

    # §2.3: return a signed URL, not raw bytes, to keep payloads small.
    # Placeholder until ml/ writes real raster_ref values pointing at
    # actual storage (S3/GCS) — Joevan's ingestion pipeline sets this.
    # TODO: replace with real signed-URL generation once raster storage is decided.
    image_url = f"/placeholder-imagery/{scene.raster_ref}"

    return SceneImageOut(
        scene_id=scene.id,
        image_url=image_url,
        capture_date=scene.capture_date,
    )
