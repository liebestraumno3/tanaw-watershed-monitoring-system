"""
Cross-references a DegradationEvent against dam-level drops and flood
reports, and writes the resulting Alert row.

Per Complete Documentation §2.2/§4: correlation is co-occurrence within
a time window, not a causal claim. Never label this "caused by" in any
API response or frontend copy — "correlated" / "co-occurrence" only.
"""
from datetime import timedelta
from sqlalchemy.orm import Session

from app.models.models import DegradationEvent, DamLevel, FloodReport, Alert, NdviScene
from app.core.enums import AlertSeverity, AlertStatus

CORRELATION_WINDOW_DAYS = 14
DAM_DROP_THRESHOLD_M = 0.5  # meters — calibrate against real dam data once available


def correlate_event(db: Session, event: DegradationEvent, municipality) -> Alert:
    scene = db.query(NdviScene).filter(NdviScene.id == event.scene_id).first()
    reference_date = scene.capture_date if scene else event.id  # fallback shouldn't happen in practice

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
            FloodReport.municipality == municipality,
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
        municipality=municipality,
        severity=severity,
        generated_at=reference_date,
        correlated_dam_ids=correlated_dam_ids,
        correlated_flood_ids=correlated_flood_ids,
        status=AlertStatus.PENDING,
    )
    db.add(alert)
    db.commit()
    db.refresh(alert)
    return alert
