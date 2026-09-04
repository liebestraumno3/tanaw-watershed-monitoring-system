from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from typing import Optional
from datetime import datetime

from app.db.session import get_db
from app.core.deps import get_current_user
from app.models.models import DamLevel, User
from app.schemas.dam_levels import DamLevelOut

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
