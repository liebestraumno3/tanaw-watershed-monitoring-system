"""Stage 3 Step 1 tests: precision@recall and offline model promotion gate."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ML_ROOT = Path(__file__).resolve().parents[1]
if str(_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(_ML_ROOT))

from feature_contract import TEMPORAL_V2_FEATURE_COLUMNS  # noqa: E402
from train_temporal_model import (  # noqa: E402
    _evaluate_angat_holdout,
    compute_precision_at_recall,
    extract_holdout_gate_metrics,
    should_promote_model,
    train_and_evaluate_temporal,
)


def _make_temporal_training_csv(
    path: Path,
    *,
    corrupt_holdout: bool = False,
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    def _add_rows(
        *,
        dataset: str,
        region: str,
        count_per_class: int,
        flip_test_features: bool = False,
    ) -> None:
        for idx in range(count_per_class):
            for label in (0, 1):
                effective_label = (1 - label) if flip_test_features else label
                rec: dict = {}
                for col in TEMPORAL_V2_FEATURE_COLUMNS:
                    if col == "delta_ndvi":
                        base = -0.55 if effective_label == 1 else 0.05
                    elif col == "ndvi":
                        base = 0.15 if effective_label == 1 else 0.72
                    elif col == "pre_ndvi":
                        base = 0.75
                    elif col == "delta_swir1":
                        base = 0.18 if effective_label == 1 else -0.01
                    elif col == "delta_nir":
                        base = -0.25 if effective_label == 1 else 0.02
                    elif col == "B4":
                        base = 0.16 if effective_label == 1 else 0.04
                    elif col == "B8":
                        base = 0.18 if effective_label == 1 else 0.42
                    else:
                        base = 0.25 if effective_label == 1 else 0.05
                    rec[col] = float(base + rng.normal(0.0, 0.02))
                rec["label"] = int(label)
                rec["dataset"] = dataset
                rec["region"] = region
                rec["clearing_id"] = f"{dataset}_{region}_{label}_{idx}"
                rows.append(rec)

    _add_rows(dataset="train", region="Palawan", count_per_class=12)
    _add_rows(dataset="train", region="Quezon", count_per_class=12)
    _add_rows(
        dataset="test",
        region="Angat",
        count_per_class=15,
        flip_test_features=corrupt_holdout,
    )

    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def test_compute_precision_at_recall_and_holdout_payload() -> None:
    labels = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    # Index 4 is negative with prob 0.82, sitting above positives 0.75 and 0.80.
    # Reaching recall >= 0.90 requires threshold <= 0.75, yielding 5 TP and 1 FP (5/6).
    probs = np.array([0.05, 0.15, 0.75, 0.90, 0.82, 0.85, 0.20, 0.80, 0.95, 0.10])
    par = compute_precision_at_recall(labels, probs, target_recall=0.90)
    assert par == pytest.approx(5.0 / 6.0)

    # Edge cases
    assert compute_precision_at_recall([], [], target_recall=0.90) == 0.0
    assert compute_precision_at_recall([0, 0], [0.1, 0.8], target_recall=0.90) == 0.0
    with pytest.raises(ValueError, match="between 0 and 1"):
        compute_precision_at_recall(labels, probs, target_recall=1.2)
    with pytest.raises(ValueError, match="same length"):
        compute_precision_at_recall([0, 1], [0.5], target_recall=0.90)

    holdout_df = pd.DataFrame({"label": labels})
    payload = _evaluate_angat_holdout(
        holdout_df,
        probs,
        production_threshold=0.840,
        selected_threshold=0.75,
    )
    assert payload["angat_precision_at_recall_target"] == pytest.approx(0.90)
    assert payload["angat_precision_at_recall"] == pytest.approx(5.0 / 6.0)


def test_extract_holdout_gate_metrics_supports_legacy_production_report() -> None:
    report_path = _ML_ROOT / "data" / "reports" / "angat_rf_temporal_metrics.json"
    legacy_report = json.loads(report_path.read_text(encoding="utf-8"))
    extracted = extract_holdout_gate_metrics(legacy_report)
    assert extracted["angat_pr_auc"] == pytest.approx(0.9936510748824346)
    # In existing report, production_0.840 has recall=0.92 >= 0.90 and precision=0.9857142857142858
    assert extracted["angat_precision_at_recall"] == pytest.approx(0.9857142857142858)


def test_should_promote_model_enforces_both_pr_auc_and_precision_at_recall() -> None:
    incumbent = {"angat_pr_auc": 0.990, "angat_precision_at_recall": 0.950}

    ok_none, _ = should_promote_model({"angat_pr_auc": 0.8, "angat_precision_at_recall": 0.7}, None)
    assert ok_none is True

    ok_steady, _ = should_promote_model(
        {"angat_pr_auc": 0.990 - 5e-7, "angat_precision_at_recall": 0.950},
        incumbent,
        tolerance=1e-6,
    )
    assert ok_steady is True

    block_pr, reason_pr = should_promote_model(
        {"angat_pr_auc": 0.985, "angat_precision_at_recall": 0.990},
        incumbent,
    )
    assert block_pr is False
    assert "angat_pr_auc" in reason_pr

    block_par, reason_par = should_promote_model(
        {"angat_pr_auc": 0.995, "angat_precision_at_recall": 0.910},
        incumbent,
    )
    assert block_par is False
    assert "angat_precision_at_recall" in reason_par

    block_missing, reason_missing = should_promote_model(
        {"angat_pr_auc": 0.995, "angat_precision_at_recall": None},
        incumbent,
    )
    assert block_missing is False
    assert "missing" in reason_missing


def test_train_and_evaluate_temporal_promotion_gate_blocks_regression_unless_forced(
    tmp_path: Path,
) -> None:
    good_csv = _make_temporal_training_csv(tmp_path / "good.csv", corrupt_holdout=False, seed=42)
    bad_csv = _make_temporal_training_csv(tmp_path / "bad.csv", corrupt_holdout=True, seed=99)

    model_path = tmp_path / "model.joblib"
    report_path = tmp_path / "report.json"

    # 1. Initial training writes model and baseline report cleanly
    first_report_path = train_and_evaluate_temporal(
        good_csv,
        model_path,
        report_path,
        n_splits=3,
    )
    assert first_report_path == report_path
    assert model_path.is_file()
    incumbent_model_bytes = model_path.read_bytes()
    incumbent_report_text = report_path.read_text(encoding="utf-8")
    incumbent_report = json.loads(incumbent_report_text)
    assert incumbent_report["promotion"]["promoted"] is True
    assert incumbent_report["angat_pr_auc"] > 0.95
    assert incumbent_report["angat_precision_at_recall"] > 0.90

    # 2. Regressed candidate MUST NOT overwrite existing model or incumbent report
    rejected_report_path = train_and_evaluate_temporal(
        bad_csv,
        model_path,
        report_path,
        n_splits=3,
    )
    assert model_path.read_bytes() == incumbent_model_bytes
    assert report_path.read_text(encoding="utf-8") == incumbent_report_text
    assert rejected_report_path != report_path
    rejected_report = json.loads(rejected_report_path.read_text(encoding="utf-8"))
    assert rejected_report["promotion"]["promoted"] is False
    assert rejected_report["promotion"]["model_written"] is False

    # 3. Explicit baseline_report_path to separate report path also blocks model overwrite
    separate_report_path = tmp_path / "candidate_separate.json"
    returned_sep = train_and_evaluate_temporal(
        bad_csv,
        model_path,
        separate_report_path,
        n_splits=3,
        baseline_report_path=report_path,
    )
    assert returned_sep == separate_report_path
    assert model_path.read_bytes() == incumbent_model_bytes
    sep_report = json.loads(separate_report_path.read_text(encoding="utf-8"))
    assert sep_report["promotion"]["promoted"] is False
    assert sep_report["promotion"]["model_written"] is False

    # 4. CLI --force-promote escape hatch overwrites model despite regression
    proc = subprocess.run(
        [
            sys.executable,
            str(_ML_ROOT / "train_temporal_model.py"),
            "--input",
            str(bad_csv),
            "--model",
            str(model_path),
            "--report",
            str(report_path),
            "--force-promote",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stdout_payload = json.loads(proc.stdout)
    assert stdout_payload["promoted"] is True
    assert stdout_payload["forced"] is True
    assert stdout_payload["model_written"] is True
    assert model_path.read_bytes() != incumbent_model_bytes
    forced_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert forced_report["promotion"]["promoted"] is True
    assert forced_report["promotion"]["forced"] is True
