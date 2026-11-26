"""
Cross-references a DegradationEvent against dam-level drops and flood
reports, and writes the resulting Alert row.

Per Complete Documentation §2.2/§4: correlation is co-occurrence within
a time window, not a causal claim. Never label this "caused by" in any
API response or frontend copy — "correlated" / "co-occurrence" only.
"""
from datetime import datetime, timedelta, timezone
import logging
import math
from sqlalchemy.orm import Session

from app.models.models import DegradationEvent, DamLevel, FloodReport, Alert, NdviScene
from app.core.enums import AlertSeverity, AlertStatus, Municipality

logger = logging.getLogger(__name__)

CORRELATION_WINDOW_DAYS = 14
DAM_DROP_THRESHOLD_M = 0.5  # meters — calibrate against real dam data once available

HAZARD_AREA_SATURATION_HA = 25.0
HAZARD_SLOPE_SATURATION_DEG = 35.0
HAZARD_RAIN_7D_SATURATION_MM = 200.0
HAZARD_COMPONENT_WEIGHTS: dict[str, float] = {
    "area": 0.30,
    "slope": 0.35,
    "rainfall_7d": 0.35,
}
COMPOUND_HAZARD_CO_OCCURRENCE_NOTE = (
    "Compound hazard score measures spatial and temporal co-occurrence of "
    "canopy loss extent, steep terrain slope, and rolling 7-day watershed rainfall "
    "to help downstream municipalities prioritize field triage; it does not establish "
    "causal attribution."
)


def _clamp_finite_non_negative(value: float | int | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return max(0.0, parsed)


def compute_compound_hazard_score(
    *,
    hectares_lost: float,
    slope_deg: float | None = None,
    rainfall_7d_mm: float | None = None,
) -> float:
    """Compute a normalized [0.0, 1.0] co-occurrence compound hazard score.

    Combines clearing area (ha), hillslope steepness (deg), and 7-day rolling
    watershed rainfall (mm) strictly as spatial/temporal co-occurrence risk for
    downstream municipal triage (not a causal model). Missing GEE terrain or
    rainfall values contribute 0.0 so offline runs stay strictly conservative and
    monotonic when signals become available.
    """
    area_val = _clamp_finite_non_negative(hectares_lost) or 0.0
    slope_val = _clamp_finite_non_negative(slope_deg) or 0.0
    rain_val = _clamp_finite_non_negative(rainfall_7d_mm) or 0.0

    area_norm = min(1.0, area_val / HAZARD_AREA_SATURATION_HA)
    slope_norm = min(1.0, slope_val / HAZARD_SLOPE_SATURATION_DEG)
    rain_norm = min(1.0, rain_val / HAZARD_RAIN_7D_SATURATION_MM)

    raw_score = (
        HAZARD_COMPONENT_WEIGHTS["area"] * area_norm
        + HAZARD_COMPONENT_WEIGHTS["slope"] * slope_norm
        + HAZARD_COMPONENT_WEIGHTS["rainfall_7d"] * rain_norm
    )
    return round(min(1.0, max(0.0, float(raw_score))), 4)


def _coerce_municipality(municipality) -> Municipality:
    if isinstance(municipality, Municipality):
        return municipality
    return Municipality(str(municipality).strip().lower())


def correlate_event(db: Session, event: DegradationEvent, municipality) -> Alert:
    resolved_municipality = _coerce_municipality(municipality)
    scene = db.query(NdviScene).filter(NdviScene.id == event.scene_id).first()
    reference_date = (
        scene.capture_date
        if scene is not None
        else datetime.now(timezone.utc).replace(tzinfo=None)
    )

    window_start = reference_date - timedelta(days=CORRELATION_WINDOW_DAYS)
    window_end = reference_date + timedelta(days=CORRELATION_WINDOW_DAYS)

    # --- Dam correlation: readings in-window showing a drop vs. the prior reading ---
    dam_ids_in_window = (
        db.query(DamLevel)
        .filter(DamLevel.reading_date >= window_start, DamLevel.reading_date <= window_end)
        .order_by(DamLevel.dam_name, DamLevel.reading_date)
        .all()
    )

    correlated_dam_ids = []
    by_dam = {}
    for reading in dam_ids_in_window:
        by_dam.setdefault(reading.dam_name, []).append(reading)

    for dam_name, readings in by_dam.items():
        for i in range(1, len(readings)):
            drop = readings[i - 1].level_m - readings[i].level_m
            if drop >= DAM_DROP_THRESHOLD_M:
                correlated_dam_ids.append(readings[i].id)

    # --- Flood correlation: reports in the same municipality, in-window ---
    correlated_flood_ids = [
        r.id
        for r in db.query(FloodReport)
        .filter(
            FloodReport.municipality == resolved_municipality,
            FloodReport.report_date >= window_start,
            FloodReport.report_date <= window_end,
        )
        .all()
    ]

    # --- Severity: simple rule for now — refine once RF classifier confidence is calibrated ---
    if correlated_dam_ids and correlated_flood_ids:
        severity = AlertSeverity.ELEVATED
    elif correlated_dam_ids or correlated_flood_ids:
        severity = AlertSeverity.WATCH
    else:
        severity = AlertSeverity.NORMAL

    alert = Alert(
        event_id=event.id,
        municipality=resolved_municipality,
        severity=severity,
        generated_at=reference_date,
        correlated_dam_ids=correlated_dam_ids,
        correlated_flood_ids=correlated_flood_ids,
        status=AlertStatus.PENDING,
    )
    db.add(alert)
    db.commit()
    db.refresh(alert)

    if event.slope_deg is not None and float(event.slope_deg) > 30.0:
        try:
            from app.services.microclimate import evaluate_erosion_landslide_risk

            with db.begin_nested():
                evaluate_erosion_landslide_risk(
                    db,
                    event,
                    resolved_municipality,
                    primary_alert=alert,
                    commit=False,
                )
            db.commit()
            db.refresh(alert)
        except (ImportError, Exception) as exc:
            logger.warning(
                "Erosion/landslide risk evaluation failed for event %s: %s",
                event.id,
                exc,
            )

    return alert
