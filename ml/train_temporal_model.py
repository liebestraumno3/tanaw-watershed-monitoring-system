"""Train and evaluate TANAW's Random Forest using bi-temporal change features.

Uses the temporal change dataset sampled from Earth Engine
(ml/data/raw/training/labeled_features_temporal.csv) with the
sentinel2-change-v2 contract (19 spectral/delta/baseline-normalized features).
"""
from __future__ import annotations

import argparse
import inspect
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ML_ROOT = Path(__file__).resolve().parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from feature_contract import (  # noqa: E402
    TEMPORAL_V2_FEATURE_COLUMNS,
    TEMPORAL_V2_FEATURE_CONTRACT_VERSION,
    enrich_temporal_dataframe,
    validate_temporal_v2_features,
)

FEATURE_CONTRACT_VERSION = TEMPORAL_V2_FEATURE_CONTRACT_VERSION
DEFAULT_MODEL_PATH = ML_ROOT / "data" / "models" / "angat_rf_temporal.joblib"
DEFAULT_BACKUP_MODEL_PATH = ML_ROOT / "data" / "models" / "angat_rf_temporal_backup.joblib"
DEFAULT_REPORT_PATH = ML_ROOT / "data" / "reports" / "angat_rf_temporal_metrics.json"
DEFAULT_FEEDBACK_PATH = ML_ROOT / "data" / "raw" / "training" / "verified_angat_feedback.csv"
DEFAULT_FEEDBACK_DEDUP_RADIUS_M = 50.0
DEFAULT_CALIBRATION_METHOD = "sigmoid"
DEFAULT_PROMOTION_TARGET_RECALL = 0.90
_EARTH_RADIUS_M = 6_371_000.0
_FEATURE_DEDUP_DECIMALS = 5


def _build_temporal_estimator(random_state: int) -> RandomForestClassifier:
    """Create the base temporal Random Forest estimator."""
    return RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )


def filter_temporally_consistent_training(
    training: pd.DataFrame,
    *,
    pos_max_delta_ndvi: float = -0.05,
    neg_min_delta_ndvi: float | None = -0.15,
) -> pd.DataFrame:
    """Drop stale positive labels while retaining all negative rows (including hard negatives).

    Because ``ml/detectors/rule_based.py`` forwards candidate pixels with
    ``delta_ndvi < -0.15`` to the Random Forest classifier, all ``label == 0``
    rows (terrain shadows, dry-season grass, shoreline drawdown) are preserved
    regardless of ``delta_ndvi`` to prevent train-serve skew. ``neg_min_delta_ndvi``
    is accepted solely for backward-compatible call signatures.
    """
    _ = neg_min_delta_ndvi
    if training.empty:
        return training.copy()
    labels = training["label"].astype(int)
    deltas = training["delta_ndvi"].astype(float)
    consistent = (labels == 0) | ((labels == 1) & (deltas <= pos_max_delta_ndvi))
    return training.loc[consistent].copy()


def _haversine_distance_matrix_m(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Compute pairwise Haversine distances in meters between two coordinate arrays."""
    lat1_rad = np.radians(lat1)[:, None]
    lon1_rad = np.radians(lon1)[:, None]
    lat2_rad = np.radians(lat2)[None, :]
    lon2_rad = np.radians(lon2)[None, :]
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * _EARTH_RADIUS_M * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def _rounded_feature_tuples(frame: pd.DataFrame) -> list[tuple[float, ...]]:
    """Return rounded float32-canonical 19-feature tuples for leakage deduplication."""
    arr = np.round(
        frame[TEMPORAL_V2_FEATURE_COLUMNS].to_numpy(dtype=np.float32).astype(np.float64),
        decimals=_FEATURE_DEDUP_DECIMALS,
    )
    return [tuple(row) for row in arr]


def _normalize_feedback_frame(feedback_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize operator-verified feedback rows to the training schema."""
    if "label" not in feedback_df.columns:
        raise ValueError("feedback CSV missing required 'label' column")

    normalized = enrich_temporal_dataframe(feedback_df.copy())
    validated_features = validate_temporal_v2_features(normalized)
    for col in TEMPORAL_V2_FEATURE_COLUMNS:
        normalized[col] = validated_features[col]

    labels = pd.to_numeric(normalized["label"], errors="coerce")
    valid_labels = labels.isin([0, 1])
    if not bool(valid_labels.all()):
        raise ValueError("feedback CSV 'label' column must contain only 0 or 1")
    normalized["label"] = labels.astype(int)
    normalized["dataset"] = "train"

    if "region" in normalized.columns:
        normalized["region"] = normalized["region"].astype(object)
        blank_region = normalized["region"].isna() | (
            normalized["region"].astype(str).str.strip() == ""
        )
        normalized.loc[blank_region, "region"] = "Angat_Feedback"
        normalized["region"] = normalized["region"].astype(str).str.strip()
    else:
        normalized["region"] = "Angat_Feedback"

    if "clearing_id" not in normalized.columns:
        if "event_id" in normalized.columns:
            event_ids = pd.to_numeric(normalized["event_id"], errors="coerce")
            normalized["clearing_id"] = [
                f"feedback_event_{int(eid)}" if np.isfinite(eid) else f"feedback_row_{idx}"
                for idx, eid in enumerate(event_ids)
            ]
        else:
            normalized["clearing_id"] = [f"feedback_row_{idx}" for idx in range(len(normalized))]
    else:
        normalized["clearing_id"] = normalized["clearing_id"].astype(object)
        raw_cid = normalized["clearing_id"]
        blank_cid = raw_cid.isna() | (raw_cid.astype(str).str.strip() == "")
        if bool(blank_cid.any()):
            event_ids = (
                pd.to_numeric(normalized["event_id"], errors="coerce")
                if "event_id" in normalized.columns
                else pd.Series(np.nan, index=normalized.index)
            )
            replacements = [
                f"feedback_event_{int(eid)}" if np.isfinite(eid) else f"feedback_row_{idx}"
                for idx, eid in enumerate(event_ids)
            ]
            normalized.loc[blank_cid, "clearing_id"] = [
                replacements[pos] for pos, flag in enumerate(blank_cid.to_numpy()) if flag
            ]
        normalized["clearing_id"] = normalized["clearing_id"].astype(str).str.strip()

    return normalized


def _deduplicate_feedback_internal(feedback_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Deduplicate repeated feedback rows within the feedback CSV itself."""
    before = len(feedback_df)
    deduped = feedback_df.copy()

    if "event_id" in deduped.columns:
        event_numeric = pd.to_numeric(deduped["event_id"], errors="coerce")
        has_event_id = pd.Series(
            np.isfinite(event_numeric.to_numpy(dtype=float)),
            index=deduped.index,
        )
        if bool(has_event_id.any()):
            with_eid = deduped.loc[has_event_id].copy()
            with_eid["_dedup_event_id"] = event_numeric.loc[has_event_id].astype(int)
            with_eid = with_eid.drop_duplicates(subset=["_dedup_event_id"], keep="last").drop(
                columns=["_dedup_event_id"]
            )
            without_eid = deduped.loc[~has_event_id]
            deduped = pd.concat([with_eid, without_eid], ignore_index=True)

    if "clearing_id" in deduped.columns and not deduped.empty:
        cid_str = deduped["clearing_id"].astype(str).str.strip()
        has_cid = cid_str != ""
        if bool(has_cid.any()):
            with_cid = deduped.loc[has_cid].drop_duplicates(subset=["clearing_id"], keep="last")
            without_cid = deduped.loc[~has_cid]
            deduped = pd.concat([with_cid, without_cid], ignore_index=True)

    return deduped.reset_index(drop=True), int(before - len(deduped))


def _load_and_merge_feedback_with_stats(
    training_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feedback_path: str | Path | None = DEFAULT_FEEDBACK_PATH,
    dedup_radius_m: float = DEFAULT_FEEDBACK_DEDUP_RADIUS_M,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge verified feedback rows into training data with strict test-split deduplication."""
    if dedup_radius_m < 0:
        raise ValueError("dedup_radius_m must be non-negative")

    summary: dict[str, Any] = {
        "feedback_path": str(feedback_path) if feedback_path is not None else None,
        "dedup_radius_m": float(dedup_radius_m),
        "status": "no_feedback_file",
        "loaded_rows": 0,
        "dropped_internal_duplicates": 0,
        "dropped_test_proximity": 0,
        "dropped_test_clearing_id": 0,
        "dropped_test_feature_duplicate": 0,
        "merged_rows": 0,
    }

    if feedback_path is None:
        summary["status"] = "disabled"
        return training_df.copy(), summary

    path = Path(feedback_path)
    if not path.is_file() or path.stat().st_size == 0:
        return training_df.copy(), summary

    try:
        raw_feedback = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        summary["status"] = "empty_csv"
        return training_df.copy(), summary

    if raw_feedback.empty:
        summary["status"] = "empty_csv"
        return training_df.copy(), summary

    summary["loaded_rows"] = int(len(raw_feedback))
    feedback_df = _normalize_feedback_frame(raw_feedback)
    feedback_df, internal_dropped = _deduplicate_feedback_internal(feedback_df)
    summary["dropped_internal_duplicates"] = internal_dropped

    if not test_df.empty and not feedback_df.empty:
        # 1. Spatial proximity check when finite lat/lon exist on both feedback and test rows
        if (
            {"latitude", "longitude"}.issubset(feedback_df.columns)
            and {"latitude", "longitude"}.issubset(test_df.columns)
        ):
            fb_lat = pd.to_numeric(feedback_df["latitude"], errors="coerce").to_numpy(dtype=float)
            fb_lon = pd.to_numeric(feedback_df["longitude"], errors="coerce").to_numpy(dtype=float)
            test_lat = pd.to_numeric(test_df["latitude"], errors="coerce").to_numpy(dtype=float)
            test_lon = pd.to_numeric(test_df["longitude"], errors="coerce").to_numpy(dtype=float)

            fb_coord_valid = np.isfinite(fb_lat) & np.isfinite(fb_lon)
            test_coord_valid = np.isfinite(test_lat) & np.isfinite(test_lon)
            if bool(np.any(fb_coord_valid)) and bool(np.any(test_coord_valid)):
                dist_m = _haversine_distance_matrix_m(
                    fb_lat[fb_coord_valid],
                    fb_lon[fb_coord_valid],
                    test_lat[test_coord_valid],
                    test_lon[test_coord_valid],
                )
                too_close_valid = np.min(dist_m, axis=1) <= float(dedup_radius_m)
                drop_proximity = np.zeros(len(feedback_df), dtype=bool)
                drop_proximity[fb_coord_valid] = too_close_valid
                summary["dropped_test_proximity"] = int(np.sum(drop_proximity))
                feedback_df = feedback_df.loc[~drop_proximity].reset_index(drop=True)

        # 2. clearing_id deduplication against frozen test split
        if not feedback_df.empty and "clearing_id" in test_df.columns:
            test_cids = {
                str(cid).strip()
                for cid in test_df["clearing_id"].dropna().tolist()
                if str(cid).strip()
            }
            if test_cids:
                fb_cids = feedback_df["clearing_id"].astype(str).str.strip()
                drop_cid = fb_cids.isin(test_cids).to_numpy()
                summary["dropped_test_clearing_id"] = int(np.sum(drop_cid))
                feedback_df = feedback_df.loc[~drop_cid].reset_index(drop=True)

        # 3. Exact/near-identical 19-feature vector deduplication against frozen test split
        if not feedback_df.empty and all(col in test_df.columns for col in TEMPORAL_V2_FEATURE_COLUMNS):
            test_tuples = set(_rounded_feature_tuples(test_df))
            fb_tuples = _rounded_feature_tuples(feedback_df)
            drop_feat = np.array([tup in test_tuples for tup in fb_tuples], dtype=bool)
            summary["dropped_test_feature_duplicate"] = int(np.sum(drop_feat))
            feedback_df = feedback_df.loc[~drop_feat].reset_index(drop=True)

    summary["merged_rows"] = int(len(feedback_df))
    summary["status"] = "merged" if not feedback_df.empty else "all_filtered_as_duplicates"

    if feedback_df.empty:
        return training_df.copy(), summary

    merged = pd.concat([training_df, feedback_df], ignore_index=True)
    merged["label"] = merged["label"].astype(int)
    merged["dataset"] = "train"
    if "clearing_id" in merged.columns:
        merged["clearing_id"] = merged["clearing_id"].astype(str)
    if "region" in merged.columns:
        merged["region"] = merged["region"].fillna("Angat_Feedback").astype(str)
    return merged, summary


def load_and_merge_feedback(
    training_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feedback_path: str | Path | None = DEFAULT_FEEDBACK_PATH,
    dedup_radius_m: float = DEFAULT_FEEDBACK_DEDUP_RADIUS_M,
) -> pd.DataFrame:
    """Load verified feedback CSV and merge non-overlapping rows into training_df."""
    merged, _ = _load_and_merge_feedback_with_stats(
        training_df,
        test_df,
        feedback_path=feedback_path,
        dedup_radius_m=dedup_radius_m,
    )
    return merged


def ensure_model_backup(
    model_path: str | Path,
    backup_path: str | Path | None = None,
) -> Path | None:
    """Create a one-time backup of an incumbent model before overwriting it."""
    model_file = Path(model_path)
    if not model_file.is_file():
        return None
    if backup_path is not None:
        destination = Path(backup_path)
    elif model_file.resolve() == DEFAULT_MODEL_PATH.resolve():
        destination = DEFAULT_BACKUP_MODEL_PATH
    else:
        return None
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_file, destination)
    return destination


def _select_cv_splits(
    features: pd.DataFrame,
    labels: pd.Series,
    groups: pd.Series | None,
    *,
    n_splits: int,
    random_state: int,
    require_val_both_classes: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Select valid StratifiedGroupKFold splits, falling back to StratifiedKFold on tiny fixtures."""
    y_series = labels.astype(int).reset_index(drop=True)
    n_samples = len(y_series)
    class_counts = y_series.value_counts()
    if n_samples < 2 or len(class_counts) < 2:
        return [], "insufficient_classes"

    if groups is not None:
        group_series = groups.astype(str).reset_index(drop=True)
        max_group_splits = min(int(n_splits), int(group_series.nunique()), n_samples)
        for k in range(max_group_splits, 1, -1):
            splitter = StratifiedGroupKFold(
                n_splits=k,
                shuffle=True,
                random_state=random_state,
            )
            candidate_splits = list(splitter.split(features, y_series, group_series))
            valid = True
            for tr_idx, va_idx in candidate_splits:
                if len(tr_idx) == 0 or len(va_idx) == 0:
                    valid = False
                    break
                if y_series.iloc[tr_idx].nunique() < 2:
                    valid = False
                    break
                if require_val_both_classes and y_series.iloc[va_idx].nunique() < 2:
                    valid = False
                    break
            if valid:
                return candidate_splits, "StratifiedGroupKFold"

    min_class = int(class_counts.min())
    max_strat_splits = min(int(n_splits), min_class)
    for k in range(max_strat_splits, 1, -1):
        splitter = StratifiedKFold(
            n_splits=k,
            shuffle=True,
            random_state=random_state,
        )
        candidate_splits = list(splitter.split(features, y_series))
        if all(
            y_series.iloc[tr_idx].nunique() >= 2
            and (not require_val_both_classes or y_series.iloc[va_idx].nunique() >= 2)
            for tr_idx, va_idx in candidate_splits
        ):
            return candidate_splits, "StratifiedKFold"

    return [], "uncalibrated_fallback"


def build_calibrated_temporal_model(
    features: pd.DataFrame,
    labels: pd.Series,
    groups: pd.Series | None = None,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    method: str = DEFAULT_CALIBRATION_METHOD,
) -> tuple[Any, dict[str, Any]]:
    """Fit a Random Forest wrapped in CalibratedClassifierCV with contract metadata."""
    base_estimator = _build_temporal_estimator(random_state)
    y_series = labels.astype(int).reset_index(drop=True)
    splits, cv_strategy = _select_cv_splits(
        features,
        y_series,
        groups,
        n_splits=n_splits,
        random_state=random_state,
        require_val_both_classes=True,
    )

    if len(splits) >= 2:
        cal_params = inspect.signature(CalibratedClassifierCV.__init__).parameters
        estimator_kwarg = "estimator" if "estimator" in cal_params else "base_estimator"
        model = CalibratedClassifierCV(
            **{estimator_kwarg: base_estimator},
            method=method,
            cv=splits,
        )
        model.fit(features, y_series)
        calibration_meta = {
            "calibrated": True,
            "method": method,
            "cv_strategy": cv_strategy,
            "cv_splits": int(len(splits)),
        }
    else:
        model = base_estimator
        model.fit(features, y_series)
        calibration_meta = {
            "calibrated": False,
            "method": None,
            "cv_strategy": cv_strategy,
            "cv_splits": 0,
        }

    model.feature_contract_version = FEATURE_CONTRACT_VERSION
    return model, calibration_meta


def _threshold_metrics(labels: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            labels, predictions, output_dict=True, zero_division=0,
        ),
        "predicted_positive_rate": float(predictions.mean()),
    }


def _select_validation_threshold(
    labels: pd.Series, probabilities: np.ndarray,
) -> tuple[float, dict]:
    candidates = np.unique(np.r_[probabilities, 0.5])
    scores = [f1_score(labels, probabilities >= value, zero_division=0) for value in candidates]
    best_index = max(
        range(len(candidates)),
        key=lambda index: (scores[index], candidates[index]),
    )
    threshold = float(candidates[best_index])
    return threshold, _threshold_metrics(labels, probabilities, threshold)


def _region_held_out_evaluation(training: pd.DataFrame, random_state: int) -> dict:
    if "region" not in training.columns:
        return {"regions": [], "skipped": [], "aggregate": {"rows": 0, "classification_report": {}}}
    regions = sorted(training["region"].dropna().unique())
    results = []
    skipped = []
    aggregate_labels = []
    aggregate_predictions = []
    for region in regions:
        validation = training[training["region"] == region]
        fit = training[training["region"] != region]
        if fit["label"].nunique() < 2 or validation.empty:
            skipped.append({
                "region": region,
                "reason": "remaining training rows contain fewer than two labels",
            })
            continue
        estimator = _build_temporal_estimator(random_state)
        estimator.fit(fit[TEMPORAL_V2_FEATURE_COLUMNS], fit["label"])
        predictions = estimator.predict(validation[TEMPORAL_V2_FEATURE_COLUMNS])
        aggregate_labels.extend(validation["label"].tolist())
        aggregate_predictions.extend(predictions.tolist())
        results.append({
            "region": region,
            "rows": int(len(validation)),
            "groups": int(validation["clearing_id"].nunique()),
            "positive_rows": int(validation["label"].sum()),
            "classification_report": classification_report(
                validation["label"], predictions, output_dict=True, zero_division=0,
            ),
        })
    aggregate_report = (
        classification_report(
            aggregate_labels, aggregate_predictions,
            output_dict=True, zero_division=0,
        )
        if aggregate_labels
        else {}
    )
    return {
        "regions": results,
        "skipped": skipped,
        "aggregate": {
            "rows": len(aggregate_labels),
            "classification_report": aggregate_report,
        },
    }


def compute_precision_at_recall(
    labels: pd.Series | np.ndarray | Sequence[int],
    probabilities: np.ndarray | Sequence[float],
    target_recall: float = DEFAULT_PROMOTION_TARGET_RECALL,
) -> float:
    """Return the maximum precision achieved at or above ``target_recall``."""
    if not 0.0 <= target_recall <= 1.0:
        raise ValueError("target_recall must be between 0 and 1")
    y_true = np.asarray(labels, dtype=int)
    y_prob = np.asarray(probabilities, dtype=float)
    if y_true.shape[0] != y_prob.shape[0]:
        raise ValueError("labels and probabilities must have the same length")
    if y_true.size == 0 or int(np.sum(y_true == 1)) == 0:
        return 0.0
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    qualifying = precision[recall >= target_recall]
    return float(np.max(qualifying)) if qualifying.size > 0 else 0.0


def _coerce_finite_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def extract_holdout_gate_metrics(
    report: dict,
    *,
    target_recall: float = DEFAULT_PROMOTION_TARGET_RECALL,
) -> dict[str, float | None]:
    """Extract Angat holdout PR-AUC and precision@recall gate metrics from a report."""
    if not isinstance(report, dict):
        raise TypeError("report must be a dictionary")

    pr_auc = _coerce_finite_float(report.get("angat_pr_auc"))
    precision_at_recall = _coerce_finite_float(report.get("angat_precision_at_recall"))

    if precision_at_recall is None:
        effective_target = (
            _coerce_finite_float(report.get("angat_precision_at_recall_target"))
            or target_recall
        )
        thresholds = report.get("angat_thresholds")
        if isinstance(thresholds, dict):
            qualifying: list[float] = []
            for entry in thresholds.values():
                if not isinstance(entry, dict):
                    continue
                cls_report = entry.get("classification_report")
                if not isinstance(cls_report, dict):
                    continue
                pos_stats = cls_report.get("1")
                if pos_stats is None:
                    pos_stats = cls_report.get(1)
                if not isinstance(pos_stats, dict):
                    continue
                rec = _coerce_finite_float(pos_stats.get("recall"))
                prec = _coerce_finite_float(pos_stats.get("precision"))
                if rec is not None and prec is not None and rec >= effective_target:
                    qualifying.append(prec)
            if qualifying:
                precision_at_recall = max(qualifying)

    return {
        "angat_pr_auc": pr_auc,
        "angat_precision_at_recall": precision_at_recall,
    }


def should_promote_model(
    candidate_metrics: dict,
    incumbent_metrics: dict | None,
    *,
    tolerance: float = 1e-6,
) -> tuple[bool, str]:
    """Gate model promotion so Angat PR-AUC and precision@recall do not regress."""
    if incumbent_metrics is None:
        return True, "No incumbent baseline report; promoting candidate model."

    inc_pr = _coerce_finite_float(incumbent_metrics.get("angat_pr_auc"))
    inc_par = _coerce_finite_float(incumbent_metrics.get("angat_precision_at_recall"))
    if inc_pr is None and inc_par is None:
        return True, "Incumbent baseline has no comparable holdout metrics; promoting candidate model."

    cand_pr = _coerce_finite_float(candidate_metrics.get("angat_pr_auc"))
    cand_par = _coerce_finite_float(candidate_metrics.get("angat_precision_at_recall"))

    failures: list[str] = []
    comparisons: list[str] = []
    for metric_name, cand_val, inc_val in (
        ("angat_pr_auc", cand_pr, inc_pr),
        ("angat_precision_at_recall", cand_par, inc_par),
    ):
        if inc_val is None:
            continue
        if cand_val is None:
            failures.append(f"{metric_name} missing on candidate")
        elif cand_val < inc_val - tolerance:
            failures.append(
                f"{metric_name} regressed ({cand_val:.6f} < {inc_val:.6f} - {tolerance:.1e})"
            )
        else:
            comparisons.append(f"{metric_name}={cand_val:.6f} >= {inc_val:.6f}")

    if failures:
        return False, "Promotion blocked: " + "; ".join(failures)
    return True, "Promotion approved: " + ", ".join(comparisons)


def _evaluate_angat_holdout(
    angat: pd.DataFrame,
    probabilities: np.ndarray,
    *,
    production_threshold: float,
    selected_threshold: float,
) -> dict:
    labels = angat["label"].astype(int)
    negatives_mask = labels == 0
    neg_count = int(negatives_mask.sum())
    pos_count = int((labels == 1).sum())

    def _neg_fpr(th: float) -> float | None:
        if neg_count == 0:
            return None
        return float((probabilities[negatives_mask] >= th).sum() / neg_count)

    payload: dict = {
        "angat_test_rows": int(len(angat)),
        "angat_negative_rows": neg_count,
        "angat_positive_rows": pos_count,
        "angat_predicted_positive": int((probabilities >= 0.5).sum()),
        "angat_false_positive_rate": _neg_fpr(0.5),
        "angat_precision_at_recall_target": DEFAULT_PROMOTION_TARGET_RECALL,
        "angat_production_threshold": {
            "threshold": float(production_threshold),
            "negative_false_positive_rate": _neg_fpr(production_threshold),
        },
        "angat_selected_threshold": {
            "threshold": float(selected_threshold),
            "predicted_positive": int((probabilities >= selected_threshold).sum()),
            "negative_false_positive_rate": _neg_fpr(selected_threshold),
        },
    }
    if labels.nunique() >= 2:
        payload["angat_roc_auc"] = float(roc_auc_score(labels, probabilities))
        payload["angat_pr_auc"] = float(average_precision_score(labels, probabilities))
        payload["angat_precision_at_recall"] = compute_precision_at_recall(
            labels,
            probabilities,
            target_recall=DEFAULT_PROMOTION_TARGET_RECALL,
        )
        payload["angat_thresholds"] = {
            "fixed_0_5": _threshold_metrics(labels, probabilities, 0.5),
            f"production_{production_threshold:.3f}": _threshold_metrics(
                labels, probabilities, production_threshold,
            ),
            "selected_on_validation": _threshold_metrics(
                labels, probabilities, selected_threshold,
            ),
        }
    return payload


def _resolve_incumbent_report_path(
    model_destination: Path,
    report_destination: Path,
    baseline_report_path: str | Path | None,
) -> Path | None:
    if baseline_report_path is not None:
        baseline = Path(baseline_report_path)
        if not baseline.is_file():
            raise FileNotFoundError(f"Baseline report does not exist: {baseline}")
        return baseline
    if not model_destination.is_file():
        return None
    if report_destination.is_file():
        return report_destination
    if (
        model_destination.resolve() == DEFAULT_MODEL_PATH.resolve()
        and DEFAULT_REPORT_PATH.is_file()
    ):
        return DEFAULT_REPORT_PATH
    return None


def _run_oof_cross_validation(
    training: pd.DataFrame,
    *,
    n_splits: int,
    random_state: int,
    calibration_method: str,
) -> dict[str, Any]:
    """Run full out-of-fold cross-validation across all StratifiedGroupKFold splits."""
    features = training[TEMPORAL_V2_FEATURE_COLUMNS]
    target = training["label"].astype(int).reset_index(drop=True)
    groups = training["clearing_id"].astype(str).reset_index(drop=True)

    splits, cv_strategy = _select_cv_splits(
        features,
        target,
        groups,
        n_splits=n_splits,
        random_state=random_state,
        require_val_both_classes=False,
    )
    if len(splits) < 2:
        raise ValueError(
            "training dataset requires at least two classes and sufficient groups for cross-validation"
        )

    oof_predictions = np.zeros(len(training), dtype=int)
    oof_probabilities = np.zeros(len(training), dtype=float)
    covered_indices: set[int] = set()
    fold_summaries: list[dict[str, Any]] = []
    max_group_overlap = 0

    for fold_idx, (train_indices, validation_indices) in enumerate(splits, start=1):
        train_frame = training.iloc[train_indices]
        validation_frame = training.iloc[validation_indices]
        train_groups = train_frame["clearing_id"].astype(str)
        val_groups = validation_frame["clearing_id"].astype(str)
        overlap = len(set(train_groups) & set(val_groups))
        max_group_overlap = max(max_group_overlap, overlap)

        eval_model, _ = build_calibrated_temporal_model(
            train_frame[TEMPORAL_V2_FEATURE_COLUMNS],
            train_frame["label"],
            train_groups,
            n_splits=min(n_splits, 3),
            random_state=random_state,
            method=calibration_method,
        )
        fold_preds = np.asarray(eval_model.predict(validation_frame[TEMPORAL_V2_FEATURE_COLUMNS]), dtype=int)
        fold_probs = np.asarray(
            eval_model.predict_proba(validation_frame[TEMPORAL_V2_FEATURE_COLUMNS]),
            dtype=float,
        )[:, 1]

        oof_predictions[validation_indices] = fold_preds
        oof_probabilities[validation_indices] = fold_probs
        covered_indices.update(int(i) for i in validation_indices)

        val_labels = validation_frame["label"].astype(int)
        fold_summaries.append({
            "fold": int(fold_idx),
            "fit_rows": int(len(train_frame)),
            "fit_groups": int(train_groups.nunique()),
            "validation_rows": int(len(validation_frame)),
            "validation_groups": int(val_groups.nunique()),
            "group_overlap": int(overlap),
            "positive_rows": int(val_labels.sum()),
            "accuracy": float((val_labels.to_numpy() == fold_preds).mean()),
            "positive_f1": float(
                f1_score(val_labels, fold_preds, pos_label=1, zero_division=0)
            ),
        })

    if len(covered_indices) != len(training):
        raise RuntimeError(
            f"OOF cross-validation covered {len(covered_indices)} of {len(training)} training rows"
        )

    return {
        "cv_strategy": cv_strategy,
        "oof_labels": target,
        "oof_groups": groups,
        "oof_predictions": oof_predictions,
        "oof_probabilities": oof_probabilities,
        "fold_summaries": fold_summaries,
        "max_group_overlap": int(max_group_overlap),
        "mean_fit_rows": int(round(np.mean([f["fit_rows"] for f in fold_summaries]))),
        "mean_fit_groups": int(round(np.mean([f["fit_groups"] for f in fold_summaries]))),
    }


def train_and_evaluate_temporal(
    input_path: str | Path,
    model_path: str | Path,
    report_path: str | Path,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    production_threshold: float = 0.840,
    gate_promotion: bool = True,
    baseline_report_path: str | Path | None = None,
    feedback_path: str | Path | None = DEFAULT_FEEDBACK_PATH,
    dedup_radius_m: float = DEFAULT_FEEDBACK_DEDUP_RADIUS_M,
    calibration_method: str = DEFAULT_CALIBRATION_METHOD,
) -> Path:
    raw_frame = pd.read_csv(input_path)
    frame = enrich_temporal_dataframe(raw_frame)
    validate_temporal_v2_features(frame)

    raw_training = frame[frame["dataset"] == "train"].copy()
    angat = frame[frame["dataset"] == "test"].copy()

    filtered_training = filter_temporally_consistent_training(raw_training)
    training, feedback_summary = _load_and_merge_feedback_with_stats(
        filtered_training,
        angat,
        feedback_path=feedback_path,
        dedup_radius_m=dedup_radius_m,
    )
    groups = training["clearing_id"].astype(str)

    oof = _run_oof_cross_validation(
        training,
        n_splits=n_splits,
        random_state=random_state,
        calibration_method=calibration_method,
    )
    oof_labels = oof["oof_labels"]
    oof_predictions = oof["oof_predictions"]
    oof_probabilities = oof["oof_probabilities"]

    validation_report = classification_report(
        oof_labels,
        oof_predictions,
        output_dict=True,
        zero_division=0,
    )
    selected_threshold, selected_threshold_metrics = _select_validation_threshold(
        oof_labels, oof_probabilities,
    )

    model, calibration_meta = build_calibrated_temporal_model(
        training[TEMPORAL_V2_FEATURE_COLUMNS],
        training["label"],
        groups,
        n_splits=n_splits,
        random_state=random_state,
        method=calibration_method,
    )

    angat_probabilities = np.asarray(
        model.predict_proba(angat[TEMPORAL_V2_FEATURE_COLUMNS]),
        dtype=float,
    )[:, 1]
    angat_report = _evaluate_angat_holdout(
        angat,
        angat_probabilities,
        production_threshold=production_threshold,
        selected_threshold=selected_threshold,
    )

    model_destination = Path(model_path)
    report_destination = Path(report_path)

    incumbent_report_file = _resolve_incumbent_report_path(
        model_destination, report_destination, baseline_report_path,
    )
    incumbent_gate_metrics: dict[str, float | None] | None = None
    if incumbent_report_file is not None:
        incumbent_payload = json.loads(incumbent_report_file.read_text(encoding="utf-8"))
        incumbent_gate_metrics = extract_holdout_gate_metrics(incumbent_payload)

    candidate_gate_metrics = extract_holdout_gate_metrics(angat_report)
    gate_passed, gate_reason = should_promote_model(
        candidate_gate_metrics, incumbent_gate_metrics,
    )
    promoted = True if not gate_promotion else gate_passed
    forced = bool(not gate_promotion and not gate_passed)

    if promoted:
        ensure_model_backup(model_destination)
        model_destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_destination)
        written_report_path = report_destination
    else:
        if (
            incumbent_report_file is not None
            and report_destination.resolve() == incumbent_report_file.resolve()
        ):
            written_report_path = report_destination.with_name(
                f"{report_destination.stem}_candidate_rejected{report_destination.suffix}"
            )
        else:
            written_report_path = report_destination

    fold_summaries = oof["fold_summaries"]
    written_report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "input": str(input_path),
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "feature_columns": TEMPORAL_V2_FEATURE_COLUMNS,
        "raw_training_rows": int(len(raw_training)),
        "filtered_training_rows": int(len(filtered_training)),
        "training_rows": int(len(training)),
        "training_groups": int(groups.nunique()),
        "fit_rows": oof["mean_fit_rows"],
        "fit_groups": oof["mean_fit_groups"],
        "validation_rows": int(len(oof_labels)),
        "validation_groups": int(oof["oof_groups"].nunique()),
        "validation_group_overlap": oof["max_group_overlap"],
        "validation_confusion_matrix": confusion_matrix(
            oof_labels, oof_predictions, labels=[0, 1],
        ).tolist(),
        "validation_classification_report": validation_report,
        "validation_thresholds": {
            "fixed_0_5": _threshold_metrics(
                oof_labels, oof_probabilities, 0.5,
            ),
            "selected_on_validation": selected_threshold_metrics,
        },
        "validation_cv": {
            "strategy": oof["cv_strategy"],
            "n_splits_requested": int(n_splits),
            "n_splits_executed": int(len(fold_summaries)),
            "oof_rows": int(len(oof_labels)),
            "oof_groups": int(oof["oof_groups"].nunique()),
            "max_fold_group_overlap": oof["max_group_overlap"],
            "oof_roc_auc": (
                float(roc_auc_score(oof_labels, oof_probabilities))
                if oof_labels.nunique() >= 2
                else None
            ),
            "oof_pr_auc": (
                float(average_precision_score(oof_labels, oof_probabilities))
                if oof_labels.nunique() >= 2
                else None
            ),
            "oof_accuracy_mean": float(np.mean([f["accuracy"] for f in fold_summaries])),
            "oof_accuracy_std": float(np.std([f["accuracy"] for f in fold_summaries])),
            "oof_f1_pos_mean": float(np.mean([f["positive_f1"] for f in fold_summaries])),
            "oof_f1_pos_std": float(np.std([f["positive_f1"] for f in fold_summaries])),
            "folds": fold_summaries,
        },
        "calibration": calibration_meta,
        "feedback": feedback_summary,
        **angat_report,
        "region_held_out": _region_held_out_evaluation(training, random_state),
        "model": str(model_destination),
        "promotion": {
            "gate_enabled": bool(gate_promotion),
            "promoted": bool(promoted),
            "forced": forced,
            "model_written": bool(promoted),
            "reason": (
                f"Force-promoted (--force-promote); {gate_reason}"
                if forced
                else gate_reason
            ),
            "baseline_report": str(incumbent_report_file) if incumbent_report_file else None,
            "candidate_metrics": candidate_gate_metrics,
            "incumbent_metrics": incumbent_gate_metrics,
        },
    }
    written_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "success" if promoted else "promotion_blocked",
        "promoted": bool(promoted),
        "forced": forced,
        "promotion_reason": report["promotion"]["reason"],
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "raw_training_rows": int(len(raw_training)),
        "filtered_training_rows": int(len(filtered_training)),
        "merged_training_rows": int(len(training)),
        "feedback_merged_rows": feedback_summary["merged_rows"],
        "calibration": calibration_meta,
        "validation_accuracy": validation_report["accuracy"],
        "validation_clearing_f1": validation_report["1"]["f1-score"],
        "validation_clearing_recall": validation_report["1"]["recall"],
        "validation_clearing_precision": validation_report["1"]["precision"],
        "angat_roc_auc": angat_report.get("angat_roc_auc"),
        "angat_pr_auc": angat_report.get("angat_pr_auc"),
        "angat_precision_at_recall": angat_report.get("angat_precision_at_recall"),
        "angat_negative_fpr_at_0_840": angat_report["angat_production_threshold"]["negative_false_positive_rate"],
        "model_destination": str(model_destination),
        "model_written": bool(promoted),
        "report_destination": str(written_report_path),
    }, indent=2))
    return written_report_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=ML_ROOT / "data" / "raw" / "training" / "labeled_features_temporal.csv",
        type=Path,
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_PATH,
        type=Path,
    )
    parser.add_argument(
        "--report",
        default=DEFAULT_REPORT_PATH,
        type=Path,
    )
    parser.add_argument(
        "--baseline-report",
        default=None,
        type=Path,
        help="Optional baseline metrics JSON report to gate model promotion against.",
    )
    parser.add_argument(
        "--feedback",
        default=DEFAULT_FEEDBACK_PATH,
        type=Path,
        help="Optional path to verified_angat_feedback.csv for active-learning retraining.",
    )
    parser.add_argument(
        "--no-feedback",
        action="store_true",
        help="Disable merging verified feedback rows even if the default CSV exists.",
    )
    parser.add_argument(
        "--dedup-radius-m",
        default=DEFAULT_FEEDBACK_DEDUP_RADIUS_M,
        type=float,
        help="Spatial deduplication radius in meters against the frozen Angat test split.",
    )
    parser.add_argument(
        "--force-promote",
        action="store_true",
        help="Overwrite the model artifact even if Angat holdout metrics regress.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    train_and_evaluate_temporal(
        args.input,
        args.model,
        args.report,
        gate_promotion=not args.force_promote,
        baseline_report_path=args.baseline_report,
        feedback_path=None if args.no_feedback else args.feedback,
        dedup_radius_m=args.dedup_radius_m,
    )


if __name__ == "__main__":
    main()
