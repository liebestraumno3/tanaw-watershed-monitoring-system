from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.authorization import require_reviewer
from app.core.deps import get_current_user
from app.db.session import get_db
from app.models.models import FloodReport, User
from app.schemas.flood_reports import FloodReportCreate, FloodReportOut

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


@router.post("", response_model=FloodReportOut, status_code=status.HTTP_201_CREATED)
def create_flood_report(
    payload: FloodReportCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_reviewer(current_user)

    if current_user.municipality is not None:
        user_mun = (
            current_user.municipality.value
            if hasattr(current_user.municipality, "value")
            else str(current_user.municipality)
        )
        if payload.municipality.value != user_mun:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cannot submit flood report for another municipality",
            )

    row = FloodReport(
        barangay=payload.barangay,
        municipality=payload.municipality,
        report_date=payload.report_date,
        flood_depth_ft=payload.flood_depth_ft,
        source_url=payload.source_url,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row
