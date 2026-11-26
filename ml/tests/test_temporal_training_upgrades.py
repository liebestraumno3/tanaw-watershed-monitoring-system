"""Regression and upgrade tests for temporal RF training (Tasks 1-3).

Covers:
1. Task 1: Hard-negative retention in ``filter_temporally_consistent_training()``
   while still filtering stale positives.
2. Task 2: Active-learning merge of ``verified_angat_feedback.csv`` with strict
   spatial (Haversine), ``clearing_id``, and 19-feature deduplication against the
   frozen Angat test holdout.
3. Task 3: Full ``n_splits``-fold ``StratifiedGroupKFold`` out-of-fold evaluation
   and ``CalibratedClassifierCV`` probability calibration with full inference
   contract compatibility (``load_rf_model``, ``score_model``, ``process_scene``).
4. Backup helper safety and CI-safe production artifact verification.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

_ML_ROOT = Path(__file__).resolve().parents[1]
if str(_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(_ML_ROOT))

from feature_contract import (  # noqa: E402
    TEMPORAL_V2_FEATURE_COLUMNS,
    TEMPORAL_V2_FEATURE_CONTRACT_VERSION,
    detect_model_contract,
)
from model_inference import load_rf_model, score_model  # noqa: E402
from pipeline import build_mock_scene, process_scene  # noqa: E402
from train_temporal_model import (  # noqa: E402
    DEFAULT_BACKUP_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_REPORT_PATH,
    _load_and_merge_feedback_with_stats,
    build_calibrated_temporal_model,
    ensure_model_backup,
    filter_temporally_consistent_training,
    load_and_merge_feedback,
    train_and_evaluate_temporal,
)


def _sha256_or_none(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _verify_production_artifacts_unmodified():
    """Ensure tests never touch or overwrite production model/backup/report artifacts."""
    model_hash_before = _sha256_or_none(DEFAULT_MODEL_PATH)
    backup_hash_before = _sha256_or_none(DEFAULT_BACKUP_MODEL_PATH)
    report_hash_before = _sha256_or_none(DEFAULT_REPORT_PATH)
    yield
    assert _sha256_or_none(DEFAULT_MODEL_PATH) == model_hash_before
    assert _sha256_or_none(DEFAULT_BACKUP_MODEL_PATH) == backup_hash_before
    assert _sha256_or_none(DEFAULT_REPORT_PATH) == report_hash_before


def _make_feature_row(
    rng: np.random.Generator,
    label: int,
    *,
    delta_ndvi_override: float | None = None,
    noise: float = 0.015,
) -> dict[str, float]:
    """Generate a single finite 19-feature sentinel2-change-v2 feature dict."""
    base_values = {
        "delta_ndvi": -0.55 if label == 1 else 0.04,
        "delta_swir1": 0.18 if label == 1 else -0.01,
        "delta_swir2": 0.12 if label == 1 else -0.01,
        "delta_red": 0.10 if label == 1 else -0.01,
        "delta_nir": -0.25 if label == 1 else 0.02,
        "delta_ndmi": -0.35 if label == 1 else 0.02,
        "ndvi": 0.15 if label == 1 else 0.72,
        "ndwi": -0.30 if label == 1 else -0.60,
        "ndmi": -0.25 if label == 1 else 0.50,
        "pre_ndvi": 0.75,
        "rel_delta_ndvi": -0.73 if label == 1 else 0.05,
        "nbr": 0.02 if label == 1 else 0.70,
        "delta_nbr": -0.65 if label == 1 else 0.02,
        "bsi": 0.30 if label == 1 else -0.40,
        "delta_bsi": 0.65 if label == 1 else -0.02,
        "B4": 0.16 if label == 1 else 0.04,
        "B8": 0.18 if label == 1 else 0.42,
        "B11": 0.28 if label == 1 else 0.14,
        "B12": 0.16 if label == 1 else 0.06,
    }
    row = {
        col: float(base_values[col] + rng.normal(0.0, noise))
        for col in TEMPORAL_V2_FEATURE_COLUMNS
    }
    if delta_ndvi_override is not None:
        row["delta_ndvi"] = float(delta_ndvi_override)
    return row


def _make_temporal_dataset(
    path: Path,
    *,
    seed: int = 42,
    groups_per_class_per_region: int = 10,
    rows_per_group: int = 2,
    include_hard_negatives: int = 0,
    include_stale_positives: int = 0,
    include_coords: bool = True,
) -> pd.DataFrame:
    """Create a realistic synthetic multi-group temporal CSV with Angat holdout."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    def _add_split(
        *,
        dataset: str,
        region: str,
        n_groups: int,
        base_lat: float,
        base_lon: float,
        hard_neg_groups: int = 0,
        stale_pos_groups: int = 0,
    ) -> None:
        for grp_idx in range(n_groups):
            for label in (0, 1):
                cid = f"{dataset}_{region}_{label}_grp{grp_idx}"
                delta_override = None
                if label == 0 and grp_idx < hard_neg_groups:
                    delta_override = -0.28 - 0.04 * grp_idx
                elif label == 1 and grp_idx < stale_pos_groups:
                    delta_override = 0.04
                for sub_idx in range(rows_per_group):
                    rec: dict = _make_feature_row(
                        rng, label, delta_ndvi_override=delta_override,
                    )
                    rec["label"] = int(label)
                    rec["dataset"] = dataset
                    rec["region"] = region
                    rec["clearing_id"] = cid
                    if include_coords:
                        rec["latitude"] = float(
                            base_lat + grp_idx * 0.01 + label * 0.002 + sub_idx * 0.0001
                        )
                        rec["longitude"] = float(
                            base_lon + grp_idx * 0.01 + label * 0.002 + sub_idx * 0.0001
                        )
                    rows.append(rec)

    _add_split(
        dataset="train",
        region="Palawan",
        n_groups=groups_per_class_per_region,
        base_lat=9.80,
        base_lon=118.70,
        hard_neg_groups=include_hard_negatives,
        stale_pos_groups=include_stale_positives,
    )
    _add_split(
        dataset="train",
        region="Quezon",
        n_groups=groups_per_class_per_region,
        base_lat=14.10,
        base_lon=121.60,
    )
    _add_split(
        dataset="test",
        region="Angat",
        n_groups=10,
        base_lat=14.90,
        base_lon=121.15,
    )

    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------------------
# Task 1: Hard-Negative Retention
# ---------------------------------------------------------------------------


def test_filter_temporally_consistent_retains_hard_negatives_and_drops_stale_positives() -> None:
    df = pd.DataFrame(
        {
            "label": [1, 1, 1, 1, 0, 0, 0, 0, 0],
            "delta_ndvi": [-0.55, -0.05, -0.049, 0.12, 0.08, -0.10, -0.15, -0.20, -0.45],
        }
    )

    filtered = filter_temporally_consistent_training(df)

    # Stale positives at indices 2 (-0.049) and 3 (0.12) must be dropped.
    # Valid positives (0, 1) and ALL negatives (4, 5, 6, 7, 8 — including <= -0.15) stay.
    assert list(filtered.index) == [0, 1, 4, 5, 6, 7, 8]
    neg_deltas = filtered.loc[filtered["label"] == 0, "delta_ndvi"].tolist()
    assert -0.15 in neg_deltas
    assert -0.20 in neg_deltas
    assert -0.45 in neg_deltas


def test_filter_temporally_consistent_signature_backcompat_and_empty_frame() -> None:
    df = pd.DataFrame(
        {
            "label": [1, 1, 0, 0],
            "delta_ndvi": [-0.20, -0.08, 0.02, -0.40],
        }
    )
    # Passing legacy neg_min_delta_ndvi must still retain hard negatives
    filtered = filter_temporally_consistent_training(
        df,
        pos_max_delta_ndvi=-0.10,
        neg_min_delta_ndvi=-0.15,
    )
    assert list(filtered.index) == [0, 2, 3]

    empty = pd.DataFrame(columns=["label", "delta_ndvi"])
    assert filter_temporally_consistent_training(empty).empty


# ---------------------------------------------------------------------------
# Task 2: Active-Learning Feedback Merge & Strict Spatial/Feature Dedup
# ---------------------------------------------------------------------------


def test_load_and_merge_feedback_handles_missing_disabled_and_empty_csvs(tmp_path: Path) -> None:
    full_df = _make_temporal_dataset(tmp_path / "base.csv", seed=101, groups_per_class_per_region=4)
    train_df = full_df[full_df["dataset"] == "train"].copy()
    test_df = full_df[full_df["dataset"] == "test"].copy()

    # 1. Missing file -> graceful no-op
    merged_missing, stats_missing = _load_and_merge_feedback_with_stats(
        train_df, test_df, feedback_path=tmp_path / "does_not_exist.csv",
    )
    assert len(merged_missing) == len(train_df)
    assert stats_missing["status"] == "no_feedback_file"
    assert stats_missing["merged_rows"] == 0

    # 2. Explicitly disabled (None) -> graceful no-op
    merged_none, stats_none = _load_and_merge_feedback_with_stats(
        train_df, test_df, feedback_path=None,
    )
    assert len(merged_none) == len(train_df)
    assert stats_none["status"] == "disabled"

    # 3. 0-byte empty file -> graceful no-op
    zero_byte = tmp_path / "zero.csv"
    zero_byte.write_text("", encoding="utf-8")
    merged_zero = load_and_merge_feedback(train_df, test_df, feedback_path=zero_byte)
    assert len(merged_zero) == len(train_df)

    # 4. Header-only CSV (matching feedback_export.py empty export) -> graceful no-op
    header_only = tmp_path / "header_only.csv"
    pd.DataFrame(
        columns=[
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
    ).to_csv(header_only, index=False)
    merged_empty, stats_empty = _load_and_merge_feedback_with_stats(
        train_df, test_df, feedback_path=header_only,
    )
    assert len(merged_empty) == len(train_df)
    assert stats_empty["status"] == "empty_csv"

    # 5. Negative radius raises ValueError
    with pytest.raises(ValueError, match="non-negative"):
        load_and_merge_feedback(train_df, test_df, feedback_path=header_only, dedup_radius_m=-5.0)


def test_load_and_merge_feedback_enforces_spatial_clearing_id_and_feature_dedup(
    tmp_path: Path,
) -> None:
    full_df = _make_temporal_dataset(tmp_path / "base.csv", seed=202, groups_per_class_per_region=4)
    train_df = full_df[full_df["dataset"] == "train"].copy()
    test_df = full_df[full_df["dataset"] == "test"].copy()
    test_snapshot = test_df.copy(deep=True)

    anchor_test = test_df.iloc[0]
    anchor_lat = float(anchor_test["latitude"])
    anchor_lon = float(anchor_test["longitude"])
    anchor_cid = str(test_df.iloc[2]["clearing_id"])
    anchor_feat_row = test_df.iloc[4]

    rng = np.random.default_rng(777)

    # Row A: valid hard-negative operator feedback far from all Angat test points (> 50 km away)
    fb_valid_hard_neg = _make_feature_row(rng, label=0, delta_ndvi_override=-0.38)
    fb_valid_hard_neg.update(
        {
            "label": 0,
            "event_id": 1001,
            "scene_id": 50,
            "clearing_id": "feedback_event_1001",
            "dataset": "train",
            "latitude": anchor_lat + 0.50,
            "longitude": anchor_lon + 0.50,
        }
    )

    # Row B: valid confirmed clearing feedback far from all Angat test points, blank clearing_id
    fb_valid_pos = _make_feature_row(rng, label=1, delta_ndvi_override=-0.62)
    fb_valid_pos.update(
        {
            "label": 1,
            "event_id": 1002,
            "scene_id": 50,
            "clearing_id": "",
            "dataset": "test",  # Must be normalized to "train"
            "latitude": anchor_lat + 0.60,
            "longitude": anchor_lon + 0.60,
        }
    )

    # Row C: internal duplicate of event_id=1001 (must be deduplicated internally)
    fb_internal_dup = dict(fb_valid_hard_neg)
    fb_internal_dup["delta_ndvi"] = -0.41

    # Row D: spatially within ~15m of anchor_test (~0.00013 deg lat ~ 14.5m < 50m) -> DROPPED
    fb_near_test = _make_feature_row(rng, label=0, delta_ndvi_override=-0.31)
    fb_near_test.update(
        {
            "label": 0,
            "event_id": 1003,
            "scene_id": 51,
            "clearing_id": "feedback_event_1003",
            "dataset": "train",
            "latitude": anchor_lat + 0.00013,
            "longitude": anchor_lon,
        }
    )

    # Row E: far coordinates, but matches an Angat test clearing_id -> DROPPED
    fb_same_cid = _make_feature_row(rng, label=1, delta_ndvi_override=-0.50)
    fb_same_cid.update(
        {
            "label": 1,
            "event_id": 1004,
            "scene_id": 51,
            "clearing_id": anchor_cid,
            "dataset": "train",
            "latitude": anchor_lat + 0.25,
            "longitude": anchor_lon + 0.25,
        }
    )

    # Row F: far coordinates & unique clearing_id, but exact 19-feature match to Angat test -> DROPPED
    fb_same_features = {col: float(anchor_feat_row[col]) for col in TEMPORAL_V2_FEATURE_COLUMNS}
    fb_same_features.update(
        {
            "label": int(anchor_feat_row["label"]),
            "event_id": 1005,
            "scene_id": 52,
            "clearing_id": "feedback_event_1005",
            "dataset": "train",
            "latitude": anchor_lat + 0.30,
            "longitude": anchor_lon + 0.30,
        }
    )

    feedback_csv = tmp_path / "verified_angat_feedback.csv"
    pd.DataFrame(
        [
            fb_valid_hard_neg,
            fb_internal_dup,
            fb_valid_pos,
            fb_near_test,
            fb_same_cid,
            fb_same_features,
        ]
    ).to_csv(feedback_csv, index=False)

    merged, stats = _load_and_merge_feedback_with_stats(
        train_df,
        test_df,
        feedback_path=feedback_csv,
        dedup_radius_m=50.0,
    )

    assert stats["status"] == "merged"
    assert stats["loaded_rows"] == 6
    assert stats["dropped_internal_duplicates"] == 1
    assert stats["dropped_test_proximity"] == 1
    assert stats["dropped_test_clearing_id"] == 1
    assert stats["dropped_test_feature_duplicate"] == 1
    assert stats["merged_rows"] == 2
    assert len(merged) == len(train_df) + 2

    # All merged rows must belong strictly to dataset == "train"
    assert set(merged["dataset"].unique()) == {"train"}

    # Kept feedback rows: 1001 (hard negative, latest dup delta_ndvi=-0.41) and 1002
    merged_fb = merged[merged["clearing_id"].isin({"feedback_event_1001", "feedback_event_1002"})]
    assert len(merged_fb) == 2
    assert set(merged_fb["region"].unique()) == {"Angat_Feedback"}
    hard_neg_row = merged_fb.loc[merged_fb["clearing_id"] == "feedback_event_1001"].iloc[0]
    assert int(hard_neg_row["label"]) == 0
    assert float(hard_neg_row["delta_ndvi"]) == pytest.approx(-0.41)

    # Excluded rows must not appear in merged training set
    assert "feedback_event_1003" not in set(merged["clearing_id"])
    assert anchor_cid not in set(merged["clearing_id"])
    assert "feedback_event_1005" not in set(merged["clearing_id"])

    # Frozen Angat test split must remain completely unmodified
    pd.testing.assert_frame_equal(test_df, test_snapshot)


def test_load_and_merge_feedback_all_nan_metadata_and_zero_feature_leakage(
    tmp_path: Path,
) -> None:
    """Regression test for float32/float64 feature dedup parity and all-NaN string columns."""
    full_df = _make_temporal_dataset(tmp_path / "base.csv", seed=250, groups_per_class_per_region=4)
    train_df = full_df[full_df["dataset"] == "train"].copy()
    test_df = full_df[full_df["dataset"] == "test"].copy()

    # Copy EVERY Angat test row's 19 float64 features with distinct clearing_ids and all-NaN region/clearing_id
    leaked_rows: list[dict] = []
    for idx, (_, row) in enumerate(test_df.iterrows()):
        rec = {col: float(row[col]) for col in TEMPORAL_V2_FEATURE_COLUMNS}
        rec["label"] = int(row["label"])
        rec["event_id"] = 9000 + idx
        rec["clearing_id"] = np.nan
        rec["region"] = np.nan
        leaked_rows.append(rec)

    feedback_csv = tmp_path / "all_leaked_feedback.csv"
    pd.DataFrame(leaked_rows).to_csv(feedback_csv, index=False)

    merged, stats = _load_and_merge_feedback_with_stats(
        train_df,
        test_df,
        feedback_path=feedback_csv,
    )
    assert stats["loaded_rows"] == len(test_df)
    assert stats["dropped_test_feature_duplicate"] == len(test_df)
    assert stats["merged_rows"] == 0
    assert stats["status"] == "all_filtered_as_duplicates"
    assert len(merged) == len(train_df)


def test_feedback_export_schema_without_coords_deduplicates_and_merges_in_training(
    tmp_path: Path,
) -> None:
    """Verify exact feedback_export.py CSV schema (no lat/lon/region) merges safely end-to-end."""
    dataset_csv = tmp_path / "temporal.csv"
    full_df = _make_temporal_dataset(
        dataset_csv,
        seed=303,
        groups_per_class_per_region=6,
        rows_per_group=2,
        include_hard_negatives=2,
        include_stale_positives=2,
    )
    test_df = full_df[full_df["dataset"] == "test"].copy()
    raw_train_df = full_df[full_df["dataset"] == "train"].copy()

    rng = np.random.default_rng(888)
    fb_rows: list[dict] = []

    # 3 valid hard-negative feedback rows (label=0, delta_ndvi < -0.15) with NO lat/lon/region
    for idx in range(3):
        rec = _make_feature_row(rng, label=0, delta_ndvi_override=-0.30 - 0.05 * idx)
        rec.update(
            {
                "label": 0,
                "event_id": 2000 + idx,
                "scene_id": 99,
                "clearing_id": f"feedback_event_{2000 + idx}",
                "dataset": "train",
                "capture_date": "2026-03-15",
                "imagery_mode": "sentinel2_real",
                "rf_probability": 0.91,
            }
        )
        fb_rows.append(rec)

    # 1 exact 19-feature duplicate of an Angat test row (still without lat/lon/region) -> DROPPED
    leak_row = {col: float(test_df.iloc[0][col]) for col in TEMPORAL_V2_FEATURE_COLUMNS}
    leak_row.update(
        {
            "label": int(test_df.iloc[0]["label"]),
            "event_id": 2999,
            "scene_id": 99,
            "clearing_id": "feedback_event_2999",
            "dataset": "train",
            "capture_date": "2026-03-15",
            "imagery_mode": "sentinel2_real",
            "rf_probability": 0.88,
        }
    )
    fb_rows.append(leak_row)

    feedback_csv = tmp_path / "verified_angat_feedback.csv"
    pd.DataFrame(fb_rows).to_csv(feedback_csv, index=False)

    model_path = tmp_path / "model.joblib"
    report_path = tmp_path / "report.json"

    train_and_evaluate_temporal(
        dataset_csv,
        model_path,
        report_path,
        n_splits=5,
        feedback_path=feedback_csv,
        gate_promotion=True,
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    # 2 stale positive groups * 2 rows = 4 rows dropped; 2 hard negative groups * 2 rows RETAINED
    expected_filtered = len(raw_train_df) - 4
    assert report["raw_training_rows"] == len(raw_train_df)
    assert report["filtered_training_rows"] == expected_filtered
    assert report["feedback"]["loaded_rows"] == 4
    assert report["feedback"]["dropped_test_feature_duplicate"] == 1
    assert report["feedback"]["merged_rows"] == 3
    assert report["training_rows"] == expected_filtered + 3

    # Frozen Angat test split row counts remain completely unchanged
    assert report["angat_test_rows"] == len(test_df)
    assert report["angat_negative_rows"] == int((test_df["label"] == 0).sum())
    assert report["angat_positive_rows"] == int((test_df["label"] == 1).sum())


# ---------------------------------------------------------------------------
# Task 3: Full 5-Fold StratifiedGroupKFold OOF CV & CalibratedClassifierCV
# ---------------------------------------------------------------------------


def test_full_5fold_oof_cv_evaluates_all_rows_with_zero_group_leakage(tmp_path: Path) -> None:
    dataset_csv = tmp_path / "oof_temporal.csv"
    _make_temporal_dataset(
        dataset_csv,
        seed=404,
        groups_per_class_per_region=10,
        rows_per_group=2,
        include_hard_negatives=2,
    )
    model_path = tmp_path / "calibrated_model.joblib"
    report_path = tmp_path / "calibrated_report.json"

    train_and_evaluate_temporal(
        dataset_csv,
        model_path,
        report_path,
        n_splits=5,
        feedback_path=None,
        gate_promotion=True,
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    training_rows = report["training_rows"]
    training_groups = report["training_groups"]

    # Full OOF evaluation must cover 100% of training rows & groups across all 5 folds
    assert report["validation_rows"] == training_rows
    assert report["validation_groups"] == training_groups
    assert report["validation_group_overlap"] == 0

    cv_section = report["validation_cv"]
    assert cv_section["strategy"] == "StratifiedGroupKFold"
    assert cv_section["n_splits_requested"] == 5
    assert cv_section["n_splits_executed"] == 5
    assert cv_section["oof_rows"] == training_rows
    assert cv_section["max_fold_group_overlap"] == 0
    assert len(cv_section["folds"]) == 5
    assert sum(f["validation_rows"] for f in cv_section["folds"]) == training_rows
    assert all(f["group_overlap"] == 0 for f in cv_section["folds"])
    assert np.isfinite(cv_section["oof_roc_auc"])
    assert np.isfinite(cv_section["oof_pr_auc"])

    # Confusion matrix must sum to ALL training rows (not 1/5 from next(splitter.split))
    cm = np.asarray(report["validation_confusion_matrix"], dtype=int)
    assert int(cm.sum()) == training_rows


def test_calibrated_model_artifact_contract_and_end_to_end_inference(tmp_path: Path) -> None:
    dataset_csv = tmp_path / "cal_temporal.csv"
    full_df = _make_temporal_dataset(
        dataset_csv,
        seed=505,
        groups_per_class_per_region=10,
        rows_per_group=2,
    )
    model_path = tmp_path / "angat_rf_calibrated.joblib"
    report_path = tmp_path / "angat_rf_calibrated_metrics.json"

    train_and_evaluate_temporal(
        dataset_csv,
        model_path,
        report_path,
        n_splits=5,
        feedback_path=None,
        gate_promotion=True,
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["calibration"]["calibrated"] is True
    assert report["calibration"]["method"] == "sigmoid"
    assert report["calibration"]["cv_strategy"] == "StratifiedGroupKFold"
    assert report["calibration"]["cv_splits"] == 5

    # Load through production inference loader
    model = load_rf_model(model_path)
    assert isinstance(model, CalibratedClassifierCV)
    assert isinstance(model.estimator, RandomForestClassifier)
    assert len(model.calibrated_classifiers_) == 5
    assert isinstance(model.calibrated_classifiers_[0].estimator, RandomForestClassifier)
    assert model.feature_contract_version == TEMPORAL_V2_FEATURE_CONTRACT_VERSION
    assert detect_model_contract(model) == TEMPORAL_V2_FEATURE_CONTRACT_VERSION
    assert list(model.classes_) == [0, 1]

    # Verify score_model() on held-out feature rows
    test_features = full_df.loc[full_df["dataset"] == "test", TEMPORAL_V2_FEATURE_COLUMNS]
    scored = score_model(model, test_features, threshold=0.840)
    assert list(scored.columns) == ["rf_probability", "rf_prediction"]
    assert len(scored) == len(test_features)
    probs = scored["rf_probability"].to_numpy(dtype=float)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert set(scored["rf_prediction"].unique()).issubset({0, 1})

    # Verify full raster inference via process_scene()
    curr, hist, qa = build_mock_scene(seed=42)
    scene_result = process_scene(
        curr,
        qa,
        historical_stack=hist,
        rf_model=model,
        rf_threshold=0.840,
    )
    rf_scores = scene_result["rf_scores"]
    assert rf_scores is not None
    assert len(rf_scores) == curr.shape[1] * curr.shape[2]
    scene_probs = rf_scores["rf_probability"].to_numpy(dtype=float)
    assert np.all(np.isfinite(scene_probs))
    assert np.all((scene_probs >= 0.0) & (scene_probs <= 1.0))


def test_build_calibrated_temporal_model_direct_and_cli_feedback_flags(tmp_path: Path) -> None:
    dataset_csv = tmp_path / "cli_temporal.csv"
    full_df = _make_temporal_dataset(
        dataset_csv,
        seed=606,
        groups_per_class_per_region=6,
        rows_per_group=2,
    )
    train_df = full_df[full_df["dataset"] == "train"]
    model, meta = build_calibrated_temporal_model(
        train_df[TEMPORAL_V2_FEATURE_COLUMNS],
        train_df["label"],
        train_df["clearing_id"],
        n_splits=3,
        random_state=42,
        method="sigmoid",
    )
    assert isinstance(model, CalibratedClassifierCV)
    assert model.feature_contract_version == TEMPORAL_V2_FEATURE_CONTRACT_VERSION
    assert meta["calibrated"] is True
    assert meta["cv_splits"] == 3

    # CLI test with --feedback and --dedup-radius-m, then --no-feedback
    rng = np.random.default_rng(909)
    fb_row = _make_feature_row(rng, label=0, delta_ndvi_override=-0.33)
    fb_row.update(
        {
            "label": 0,
            "event_id": 5001,
            "clearing_id": "feedback_event_5001",
            "dataset": "train",
        }
    )
    feedback_csv = tmp_path / "cli_feedback.csv"
    pd.DataFrame([fb_row]).to_csv(feedback_csv, index=False)

    model_path = tmp_path / "cli_model.joblib"
    report_with_fb = tmp_path / "cli_report_fb.json"
    proc_fb = subprocess.run(
        [
            sys.executable,
            str(_ML_ROOT / "train_temporal_model.py"),
            "--input",
            str(dataset_csv),
            "--model",
            str(model_path),
            "--report",
            str(report_with_fb),
            "--feedback",
            str(feedback_csv),
            "--dedup-radius-m",
            "75.0",
            "--force-promote",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_summary_fb = json.loads(proc_fb.stdout)
    assert cli_summary_fb["feedback_merged_rows"] == 1
    assert cli_summary_fb["calibration"]["calibrated"] is True

    report_no_fb = tmp_path / "cli_report_no_fb.json"
    proc_no_fb = subprocess.run(
        [
            sys.executable,
            str(_ML_ROOT / "train_temporal_model.py"),
            "--input",
            str(dataset_csv),
            "--model",
            str(model_path),
            "--report",
            str(report_no_fb),
            "--feedback",
            str(feedback_csv),
            "--no-feedback",
            "--force-promote",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_summary_no_fb = json.loads(proc_no_fb.stdout)
    assert cli_summary_no_fb["feedback_merged_rows"] == 0


# ---------------------------------------------------------------------------
# Task 4: Backup & Feature Contract Safety
# ---------------------------------------------------------------------------


def test_ensure_model_backup_creates_once_and_never_clobbers(tmp_path: Path) -> None:
    incumbent = tmp_path / "incumbent.joblib"
    backup = tmp_path / "incumbent_backup.joblib"

    # Missing source returns None cleanly
    assert ensure_model_backup(incumbent, backup) is None
    assert not backup.exists()

    # First backup copies exact bytes
    incumbent.write_bytes(b"original-incumbent-bytes")
    created = ensure_model_backup(incumbent, backup)
    assert created == backup
    assert backup.read_bytes() == b"original-incumbent-bytes"

    # Subsequent call after incumbent changes must preserve the original backup
    incumbent.write_bytes(b"new-candidate-bytes")
    preserved = ensure_model_backup(incumbent, backup)
    assert preserved == backup
    assert backup.read_bytes() == b"original-incumbent-bytes"

    # Non-default model without explicit backup_path is a no-op
    assert ensure_model_backup(incumbent) is None


def test_feature_contract_and_optional_local_backup_readiness() -> None:
    assert len(TEMPORAL_V2_FEATURE_COLUMNS) == 19
    assert TEMPORAL_V2_FEATURE_CONTRACT_VERSION == "sentinel2-change-v2"

    # CI-safe readiness verification: only validate local backup artifact when present on disk
    if DEFAULT_MODEL_PATH.is_file() and DEFAULT_BACKUP_MODEL_PATH.is_file():
        backup_model = load_rf_model(DEFAULT_BACKUP_MODEL_PATH)
        assert detect_model_contract(backup_model) == TEMPORAL_V2_FEATURE_CONTRACT_VERSION
        assert list(backup_model.classes_) == [0, 1]
