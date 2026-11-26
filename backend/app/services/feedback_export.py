"""Active-learning feedback dataset export for reviewer-verified detections."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.core.enums import EventStatus
from app.models.models import DegradationEvent, NdviScene
from app.services.ml_persistence import _ensure_ml_importable, read_scene_metadata


def _coerce_event_status(raw_status: Any) -> EventStatus | None:
    if isinstance(raw_status, EventStatus):
        return raw_status
    if raw_status is None:
        return None
    try:
        return EventStatus(str(raw_status).strip().lower())
    except ValueError:
        return None


def _extract_finite_features(
    snapshot: dict[str, Any] | None,
    feature_columns: list[str],
) -> dict[str, float] | None:
    if not isinstance(snapshot, dict):
        return None
    extracted: dict[str, float] = {}
    for col in feature_columns:
        if col not in snapshot:
            return None
        raw = snapshot[col]
        if raw is None or isinstance(raw, bool):
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val):
            return None
        extracted[col] = val
    return extracted


def _parse_optional_probability(raw_prob: Any) -> float | None:
    if raw_prob is None or isinstance(raw_prob, bool):
        return None
    try:
        val = float(raw_prob)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def export_verified_feedback(db: Session, output_path: str | Path) -> dict[str, Any]:
    """Export reviewer-verified CONFIRMED and FALSE_POSITIVE events to a training CSV.

    Only events with ``reviewed is True`` and status in ``(CONFIRMED, FALSE_POSITIVE)``
    from non-fallback scenes containing finite values for all 19
    ``TEMPORAL_V2_FEATURE_COLUMNS`` are exported.
    """
    _ensure_ml_importable()
    from feature_contract import TEMPORAL_V2_FEATURE_COLUMNS, validate_temporal_v2_features

    export_columns = [
        *TEMPORAL_V2_FEATURE_COLUMNS,
        "label",
        "event_id",
        "scene_id",
        "clearing_id",
        "dataset",
        "capture_date",
        "imagery_mode",
        "rf_probability",
    ]

    rows = (
        db.query(DegradationEvent, NdviScene)
        .join(NdviScene, DegradationEvent.scene_id == NdviScene.id)
        .order_by(DegradationEvent.id.asc())
        .all()
    )

    scene_meta_cache: dict[int, dict[str, Any]] = {}
    exported_records: list[dict[str, Any]] = []
    confirmed_rows = 0
    false_positive_rows = 0
    skipped_unreviewed = 0
    skipped_fallback = 0
    skipped_missing_features = 0

    for event, scene in rows:
        status = _coerce_event_status(event.status)
        if not bool(event.reviewed) or status not in (
            EventStatus.CONFIRMED,
            EventStatus.FALSE_POSITIVE,
        ):
            skipped_unreviewed += 1
            continue

        if scene.id not in scene_meta_cache:
            scene_meta_cache[scene.id] = read_scene_metadata(scene.raster_ref, scene.source)
        scene_meta = scene_meta_cache[scene.id]

        snapshot = event.feature_snapshot if isinstance(event.feature_snapshot, dict) else None
        snapshot_mode = snapshot.get("imagery_mode") if snapshot is not None else None
        meta_mode = scene_meta.get("imagery_mode")
        mode_candidates = [
            str(mode).strip().lower()
            for mode in (snapshot_mode, meta_mode)
            if mode is not None and str(mode).strip()
        ]
        is_fallback = (
            bool(snapshot.get("fallback_used")) if snapshot is not None else False
        ) or bool(scene_meta.get("fallback_used")) or any(
            "fallback" in mode for mode in mode_candidates
        )
        if is_fallback:
            skipped_fallback += 1
            continue

        features = _extract_finite_features(snapshot, TEMPORAL_V2_FEATURE_COLUMNS)
        if features is None:
            skipped_missing_features += 1
            continue

        label = 1 if status == EventStatus.CONFIRMED else 0
        if label == 1:
            confirmed_rows += 1
        else:
            false_positive_rows += 1

        imagery_mode = snapshot_mode if snapshot_mode is not None else meta_mode
        capture_date_str = (
            scene.capture_date.isoformat() if scene.capture_date is not None else ""
        )
        rf_probability = _parse_optional_probability(
            snapshot.get("rf_probability") if snapshot is not None else None
        )

        exported_records.append(
            {
                **features,
                "label": label,
                "event_id": int(event.id),
                "scene_id": int(event.scene_id),
                "clearing_id": f"feedback_event_{event.id}",
                "dataset": "train",
                "capture_date": capture_date_str,
                "imagery_mode": str(imagery_mode) if imagery_mode is not None else "",
                "rf_probability": rf_probability,
            }
        )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if exported_records:
        df = pd.DataFrame(exported_records, columns=export_columns)
        validate_temporal_v2_features(df)
    else:
        df = pd.DataFrame(columns=export_columns)
    df.to_csv(destination, index=False)

    return {
        "exported_rows": len(exported_records),
        "confirmed_rows": confirmed_rows,
        "false_positive_rows": false_positive_rows,
        "skipped_unreviewed": skipped_unreviewed,
        "skipped_fallback": skipped_fallback,
        "skipped_missing_features": skipped_missing_features,
        "output_path": str(destination),
    }
