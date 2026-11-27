from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.core.authorization import require_reviewer
from app.core.deps import get_current_user
from app.db.session import get_db
from app.models.models import DamLevel, User
from app.schemas.dam_levels import DamLevelCreate, DamLevelOut, DamSyncResultOut
from app.services.pagasa_telemetry import sync_pagasa_dam_levels

router = APIRouter()


@router.get("", response_model=list[DamLevelOut])
def list_dam_levels(
    dam: Optional[str] = Query(None),
    from_: Optional[datetime] = Query(None, alias="from"),
    to: Optional[datetime] = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(DamLevel)

    if dam:
        query = query.filter(DamLevel.dam_name == dam)
    if from_:
        query = query.filter(DamLevel.reading_date >= from_)
    if to:
        query = query.filter(DamLevel.reading_date <= to)

    return query.order_by(DamLevel.reading_date.asc()).all()


@router.post("", response_model=DamLevelOut, status_code=status.HTTP_201_CREATED)
def create_dam_level(
    payload: DamLevelCreate,
    response: Response,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_reviewer(current_user)

    existing = (
        db.query(DamLevel)
        .filter(
            DamLevel.dam_name == payload.dam_name,
            DamLevel.reading_date == payload.reading_date,
        )
        .first()
    )
    if existing is not None:
        response.status_code = status.HTTP_200_OK
        return existing

    row = DamLevel(
        dam_name=payload.dam_name,
        reading_date=payload.reading_date,
        level_m=payload.level_m,
        source_url=payload.source_url,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@router.post("/sync-pagasa", response_model=DamSyncResultOut)
def trigger_pagasa_sync(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.role != "admin" or current_user.municipality is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Province-wide admin permission is required",
        )

    result = sync_pagasa_dam_levels(db)
    return DamSyncResultOut(**result)
