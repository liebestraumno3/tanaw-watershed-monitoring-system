from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from typing import Optional
from datetime import datetime

from app.db.session import get_db
from app.core.deps import get_current_user
from app.models.models import FloodReport, User
from app.schemas.flood_reports import FloodReportOut

router = APIRouter()


@router.get("", response_model=list[FloodReportOut])
def list_flood_reports(
    municipality: Optional[str] = Query(None),
    from_: Optional[datetime] = Query(None, alias="from"),
    to: Optional[datetime] = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(FloodReport)

    # scope to user's own municipality unless province-wide
    if current_user.municipality is not None:
        query = query.filter(FloodReport.municipality == current_user.municipality)
    elif municipality:
        query = query.filter(FloodReport.municipality == municipality)

    if from_:
        query = query.filter(FloodReport.report_date >= from_)
    if to:
        query = query.filter(FloodReport.report_date <= to)

    return query.order_by(FloodReport.report_date.asc()).all()
