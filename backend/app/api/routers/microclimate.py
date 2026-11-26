"""FastAPI router for Automated Micro-Climate & Erosion/Landslide Risk Alerts."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload

from app.core.authorization import require_event_access, require_reviewer
from app.core.deps import get_current_user
from app.core.enums import AlertSeverity, AlertStatus, EnvironmentalAlertType
from app.db.session import get_db
from app.models.models import (
    Alert,
    DegradationEvent,
    EnvironmentalRiskAlert,
    MicroclimateReport,
    User,
)
from app.schemas.microclimate import (
    EnvironmentalAlertsSummaryOut,
    ErosionAlertFeatureCollection,
    ErosionAlertItemOut,
    ErosionAlertStatusUpdate,
    ErosionEvaluationOut,
    MicroclimateAnalyzeRequest,
    MicroclimateReportFeatureCollection,
)
from app.services.microclimate import (
    ENVIRONMENTAL_MODEL_NOTE,
    analyze_microclimate_degradation,
    build_environmental_alerts_summary,
    build_erosion_feature_collection,
    build_microclimate_feature_collection,
    erosion_alert_to_item,
    evaluate_erosion_landslide_risk,
    microclimate_report_to_feature,
    resolve_event_municipality_for_microclimate,
)
from app.services.spatial_utils import resolve_municipality_scope

router = APIRouter()

_VALID_RISK_LEVELS = {"watch", "high", "critical"}
_VALID_DEGRADATION_TIERS = {"mild", "moderate", "severe"}


def _parse_enum_filter(raw: str | None, enum_cls, label: str):
    if raw is None or not str(raw).strip():
        return None
    try:
        return enum_cls(str(raw).strip().lower())
    except ValueError as exc:
        valid = ", ".join(item.value for item in enum_cls)
        raise HTTPException(
            status_code=422,
            detail=f"Invalid {label} '{raw}'. Valid options: {valid}",
        ) from exc


@router.get("/erosion", response_model=ErosionAlertFeatureCollection)
def list_erosion_alerts(
    municipality: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    risk_level: Optional[str] = Query(None),
    min_slope_deg: Optional[float] = Query(None, ge=0.0, le=90.0),
    limit: int = Query(200, ge=1, le=1000),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    mun_scope = resolve_municipality_scope(current_user, municipality)
    sev_filter = _parse_enum_filter(severity, AlertSeverity, "severity")
    status_filter = _parse_enum_filter(status, AlertStatus, "status")

    risk_filter: str | None = None
    if risk_level is not None and risk_level.strip():
        cleaned_risk = risk_level.strip().lower()
        if cleaned_risk not in _VALID_RISK_LEVELS:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid risk_level '{risk_level}'. Valid options: watch, high, critical",
            )
        risk_filter = cleaned_risk

    query = db.query(EnvironmentalRiskAlert).filter(
        EnvironmentalRiskAlert.alert_type == EnvironmentalAlertType.EROSION_LANDSLIDE
    )
    if mun_scope is not None:
        query = query.filter(EnvironmentalRiskAlert.municipality == mun_scope)
    if sev_filter is not None:
        query = query.filter(EnvironmentalRiskAlert.severity == sev_filter)
    if status_filter is not None:
        query = query.filter(EnvironmentalRiskAlert.status == status_filter)
    if risk_filter is not None:
        query = query.filter(EnvironmentalRiskAlert.risk_level == risk_filter)
    if min_slope_deg is not None:
        query = query.filter(EnvironmentalRiskAlert.slope_deg >= float(min_slope_deg))

    total_count = query.count()
    rows = (
        query.order_by(
            EnvironmentalRiskAlert.landslide_susceptibility_index.desc(),
            EnvironmentalRiskAlert.generated_at.desc(),
        )
        .limit(limit)
        .all()
    )
    return build_erosion_feature_collection(
        rows,
        total_count=total_count,
        municipality_scope=mun_scope,
    )


@router.patch("/erosion/{alert_id}", response_model=ErosionAlertItemOut)
def update_erosion_alert_status(
    alert_id: int,
    payload: ErosionAlertStatusUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_reviewer(current_user)
    row = (
        db.query(EnvironmentalRiskAlert)
        .filter(
            EnvironmentalRiskAlert.id == alert_id,
            EnvironmentalRiskAlert.alert_type == EnvironmentalAlertType.EROSION_LANDSLIDE,
        )
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Erosion alert not found")

    mun_scope = resolve_municipality_scope(current_user, None)
    if mun_scope is not None and row.municipality != mun_scope:
        raise HTTPException(status_code=404, detail="Erosion alert not found")

    row.status = payload.status
    if payload.status == AlertStatus.ACKNOWLEDGED:
        if row.acknowledged_at is None:
            row.acknowledged_at = datetime.now(timezone.utc).replace(tzinfo=None)
    else:
        row.acknowledged_at = None

    db.commit()
    db.refresh(row)
    return erosion_alert_to_item(row)


@router.get("/microclimate-reports", response_model=MicroclimateReportFeatureCollection)
def list_microclimate_reports(
    municipality: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    degradation_tier: Optional[str] = Query(None),
    min_lst_increase_c: Optional[float] = Query(None, ge=0.0, le=30.0),
    limit: int = Query(200, ge=1, le=1000),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    mun_scope = resolve_municipality_scope(current_user, municipality)
    sev_filter = _parse_enum_filter(severity, AlertSeverity, "severity")

    tier_filter: str | None = None
    if degradation_tier is not None and degradation_tier.strip():
        cleaned_tier = degradation_tier.strip().lower()
        if cleaned_tier not in _VALID_DEGRADATION_TIERS:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Invalid degradation_tier '{degradation_tier}'. "
                    "Valid options: mild, moderate, severe"
                ),
            )
        tier_filter = cleaned_tier

    query = db.query(MicroclimateReport)
    if mun_scope is not None:
        query = query.filter(MicroclimateReport.municipality == mun_scope)
    if sev_filter is not None:
        query = query.filter(MicroclimateReport.severity == sev_filter)
    if tier_filter is not None:
        query = query.filter(MicroclimateReport.degradation_tier == tier_filter)
    if min_lst_increase_c is not None:
        query = query.filter(MicroclimateReport.lst_increase_c >= float(min_lst_increase_c))

    total_count = query.count()
    rows = (
        query.order_by(
            MicroclimateReport.lst_increase_c.desc(),
            MicroclimateReport.generated_at.desc(),
        )
        .limit(limit)
        .all()
    )
    features = [microclimate_report_to_feature(row) for row in rows]
    return build_microclimate_feature_collection(
        features,
        total_count=total_count,
        municipality_scope=mun_scope,
        persisted=True,
    )


@router.post(
    "/microclimate-reports/analyze",
    response_model=MicroclimateReportFeatureCollection,
)
def analyze_microclimate_reports(
    payload: MicroclimateAnalyzeRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if payload.persist:
        require_reviewer(current_user)
    mun_scope = resolve_municipality_scope(current_user, payload.municipality)

    features = analyze_microclimate_degradation(
        db,
        municipality=mun_scope,
        min_patch_hectares=payload.min_patch_hectares,
        min_persistence_days=payload.min_persistence_days,
        cluster_eps_m=payload.cluster_eps_m,
        landsat_st_b10_dn=payload.landsat_st_b10_dn,
        reference_st_b10_dn=payload.reference_st_b10_dn,
        landsat_b10_dn=payload.landsat_b10_dn,
        reference_b10_dn=payload.reference_b10_dn,
        sensor=payload.sensor,
        persist=payload.persist,
    )
    return build_microclimate_feature_collection(
        features,
        total_count=len(features),
        municipality_scope=mun_scope,
        persisted=payload.persist,
    )


@router.post("/evaluate-event/{event_id}", response_model=ErosionEvaluationOut)
def evaluate_event_erosion(
    event_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_reviewer(current_user)
    event = (
        db.query(DegradationEvent)
        .options(joinedload(DegradationEvent.alerts))
        .filter(DegradationEvent.id == event_id)
        .first()
    )
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    require_event_access(current_user, event)

    primary_alert = (
        db.query(Alert).filter(Alert.event_id == event.id).order_by(Alert.id.asc()).first()
    )
    resolved_mun = resolve_event_municipality_for_microclimate(
        db, event, primary_alert=primary_alert
    )

    risk_alert = evaluate_erosion_landslide_risk(
        db,
        event,
        resolved_mun,
        primary_alert=primary_alert,
        commit=True,
    )
    if primary_alert is not None:
        db.refresh(primary_alert)

    if risk_alert is None:
        reason = (
            "Event does not meet steep-slope erosion trigger (requires slope_deg > 30.0 "
            "and ndvi_delta < 0.0)."
        )
        return ErosionEvaluationOut(
            event_id=event.id,
            triggered=False,
            reason=reason,
            alert=None,
            primary_alert_id=primary_alert.id if primary_alert is not None else None,
            primary_alert_severity=(
                primary_alert.severity.value if primary_alert is not None else None
            ),
            model_note=ENVIRONMENTAL_MODEL_NOTE,
            disclaimer=ENVIRONMENTAL_MODEL_NOTE,
        )

    return ErosionEvaluationOut(
        event_id=event.id,
        triggered=True,
        reason=None,
        alert=erosion_alert_to_item(risk_alert),
        primary_alert_id=primary_alert.id if primary_alert is not None else None,
        primary_alert_severity=(
            primary_alert.severity.value if primary_alert is not None else None
        ),
        model_note=ENVIRONMENTAL_MODEL_NOTE,
        disclaimer=ENVIRONMENTAL_MODEL_NOTE,
    )


@router.get("/summary", response_model=EnvironmentalAlertsSummaryOut)
def get_environmental_alerts_summary(
    municipality: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    mun_scope = resolve_municipality_scope(current_user, municipality)
    return build_environmental_alerts_summary(db, municipality_scope=mun_scope)
