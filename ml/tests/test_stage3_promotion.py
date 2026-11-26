"""Stage 3 verification tests: precision@recall and model promotion gate."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

_ML_ROOT = Path(__file__).resolve().parents[1]
if str(_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(_ML_ROOT))

from feature_contract import TEMPORAL_V2_FEATURE_COLUMNS  # noqa: E402
from train_temporal_model import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    DEFAULT_REPORT_PATH,
    _evaluate_angat_holdout,
    _resolve_incumbent_report_path,
    compute_precision_at_recall,
    extract_holdout_gate_metrics,
    should_promote_model,
    train_and_evaluate_temporal,
)


def _sha256_or_none(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _verify_production_artifacts_unmodified():
    """Ensure promotion tests never touch or overwrite production model/report artifacts."""
    model_hash_before = _sha256_or_none(DEFAULT_MODEL_PATH)
    report_hash_before = _sha256_or_none(DEFAULT_REPORT_PATH)
    yield
    assert _sha256_or_none(DEFAULT_MODEL_PATH) == model_hash_before
    assert _sha256_or_none(DEFAULT_REPORT_PATH) == report_hash_before


def _make_temporal_csv(
    path: Path,
    *,
    seed: int = 42,
    angat_noisy_negatives: int = 0,
    corrupt_holdout: bool = False,
) -> Path:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    def _add_rows(
        *,
        dataset: str,
        region: str,
        count_per_class: int,
        noisy_negatives: int = 0,
        flip_all: bool = False,
    ) -> None:
        for idx in range(count_per_class):
            for label in (0, 1):
                is_corrupted = flip_all or (label == 0 and idx < noisy_negatives)
                feature_label = (1 - label) if is_corrupted else label
                rec: dict = {}
                for col in TEMPORAL_V2_FEATURE_COLUMNS:
                    if col == "delta_ndvi":
                        base = -0.55 if feature_label == 1 else 0.05
                    elif col == "ndvi":
                        base = 0.15 if feature_label == 1 else 0.72
                    elif col == "pre_ndvi":
                        base = 0.75
                    elif col == "rel_delta_ndvi":
                        base = -0.73 if feature_label == 1 else 0.07
                    elif col == "delta_swir1":
                        base = 0.18 if feature_label == 1 else -0.01
                    elif col == "delta_swir2":
                        base = 0.12 if feature_label == 1 else -0.01
                    elif col == "delta_red":
                        base = 0.10 if feature_label == 1 else -0.01
                    elif col == "delta_nir":
                        base = -0.25 if feature_label == 1 else 0.02
                    elif col == "delta_ndmi":
                        base = -0.35 if feature_label == 1 else 0.02
                    elif col == "ndwi":
                        base = -0.30 if feature_label == 1 else -0.60
                    elif col == "ndmi":
                        base = -0.25 if feature_label == 1 else 0.50
                    elif col == "nbr":
                        base = 0.02 if feature_label == 1 else 0.70
                    elif col == "delta_nbr":
                        base = -0.65 if feature_label == 1 else 0.02
                    elif col == "bsi":
                        base = 0.30 if feature_label == 1 else -0.40
                    elif col == "delta_bsi":
                        base = 0.65 if feature_label == 1 else -0.02
                    elif col == "B4":
                        base = 0.16 if feature_label == 1 else 0.04
                    elif col == "B8":
                        base = 0.18 if feature_label == 1 else 0.42
                    elif col == "B11":
                        base = 0.28 if feature_label == 1 else 0.14
                    else:
                        base = 0.16 if feature_label == 1 else 0.06
                    rec[col] = float(base + rng.normal(0.0, 0.015))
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
        count_per_class=20,
        noisy_negatives=angat_noisy_negatives,
        flip_all=corrupt_holdout,
    )

    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def test_precision_at_recall_and_holdout_metric_extraction() -> None:
    labels = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    probs = np.array([0.05, 0.15, 0.75, 0.90, 0.82, 0.85, 0.20, 0.80, 0.95, 0.10])
    assert compute_precision_at_recall(labels, probs, target_recall=0.90) == pytest.approx(5.0 / 6.0)

    # Boundary and invalid-argument handling
    assert compute_precision_at_recall([], [], target_recall=0.90) == 0.0
    assert compute_precision_at_recall([0, 0], [0.2, 0.8], target_recall=0.90) == 0.0
    with pytest.raises(ValueError, match="between 0 and 1"):
        compute_precision_at_recall(labels, probs, target_recall=-0.1)
    with pytest.raises(ValueError, match="same length"):
        compute_precision_at_recall([0, 1], [0.5], target_recall=0.90)

    holdout_df = pd.DataFrame({"label": labels})
    payload = _evaluate_angat_holdout(
        holdout_df,
        probs,
        production_threshold=0.840,
        selected_threshold=0.75,
    )
    extracted = extract_holdout_gate_metrics(payload)
    assert extracted["angat_pr_auc"] == pytest.approx(payload["angat_pr_auc"])
    assert extracted["angat_precision_at_recall"] == pytest.approx(5.0 / 6.0)

    # Fallback extraction from threshold reports when angat_precision_at_recall key is absent
    legacy_style = {
        "angat_pr_auc": 0.96,
        "angat_precision_at_recall_target": 0.90,
        "angat_thresholds": {
            "th_1": {"classification_report": {"1": {"recall": 0.95, "precision": 0.88}}},
            "th_2": {"classification_report": {"1": {"recall": 0.90, "precision": 0.93}}},
            "th_3": {"classification_report": {"1": {"recall": 0.75, "precision": 0.99}}},
        },
    }
    assert extract_holdout_gate_metrics(legacy_style) == {
        "angat_pr_auc": 0.96,
        "angat_precision_at_recall": 0.93,
    }
    with pytest.raises(TypeError, match="dictionary"):
        extract_holdout_gate_metrics("invalid")  # type: ignore[arg-type]


def test_should_promote_model_matrix() -> None:
    incumbent = {"angat_pr_auc": 0.960, "angat_precision_at_recall": 0.920}

    # No incumbent or empty incumbent promotes cleanly
    assert should_promote_model({"angat_pr_auc": 0.5, "angat_precision_at_recall": 0.5}, None)[0] is True
    assert should_promote_model({"angat_pr_auc": 0.5, "angat_precision_at_recall": 0.5}, {})[0] is True

    # Strictly improved metrics promote
    ok_improved, msg_improved = should_promote_model(
        {"angat_pr_auc": 0.985, "angat_precision_at_recall": 0.950},
        incumbent,
    )
    assert ok_improved is True
    assert "approved" in msg_improved.lower()

    # Exact hold-steady and tolerance-boundary hold-steady promote
    assert should_promote_model(dict(incumbent), incumbent)[0] is True
    assert should_promote_model(
        {"angat_pr_auc": 0.960 - 5e-7, "angat_precision_at_recall": 0.920 - 5e-7},
        incumbent,
        tolerance=1e-6,
    )[0] is True

    # Regressing PR-AUC alone blocks promotion even if precision@recall improves
    ok_pr_reg, reason_pr_reg = should_promote_model(
        {"angat_pr_auc": 0.959, "angat_precision_at_recall": 0.990},
        incumbent,
    )
    assert ok_pr_reg is False
    assert "angat_pr_auc" in reason_pr_reg
    assert "angat_precision_at_recall" not in reason_pr_reg

    # Regressing precision@recall alone blocks promotion even if PR-AUC improves
    ok_par_reg, reason_par_reg = should_promote_model(
        {"angat_pr_auc": 0.995, "angat_precision_at_recall": 0.919},
        incumbent,
    )
    assert ok_par_reg is False
    assert "angat_precision_at_recall" in reason_par_reg
    assert "angat_pr_auc" not in reason_par_reg

    # Regressing both blocks and mentions both
    ok_both_reg, reason_both_reg = should_promote_model(
        {"angat_pr_auc": 0.900, "angat_precision_at_recall": 0.850},
        incumbent,
    )
    assert ok_both_reg is False
    assert "angat_pr_auc" in reason_both_reg
    assert "angat_precision_at_recall" in reason_both_reg

    # Missing candidate metric blocks promotion
    ok_missing, reason_missing = should_promote_model(
        {"angat_pr_auc": 0.990, "angat_precision_at_recall": float("nan")},
        incumbent,
    )
    assert ok_missing is False
    assert "missing" in reason_missing


def test_train_and_evaluate_temporal_promotes_steady_and_improved_candidates(
    tmp_path: Path,
) -> None:
    baseline_csv = _make_temporal_csv(tmp_path / "baseline.csv", seed=11, angat_noisy_negatives=2)
    improved_csv = _make_temporal_csv(tmp_path / "improved.csv", seed=22, angat_noisy_negatives=0)

    model_path = tmp_path / "angat_rf_temporal.joblib"
    report_path = tmp_path / "angat_rf_temporal_metrics.json"

    # 1. Initial training writes model + report
    written_1 = train_and_evaluate_temporal(
        baseline_csv,
        model_path,
        report_path,
        n_splits=3,
        gate_promotion=True,
    )
    assert written_1 == report_path
    assert model_path.is_file()
    report_1 = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_1["promotion"]["promoted"] is True
    assert report_1["promotion"]["model_written"] is True
    assert report_1["promotion"]["forced"] is False
    baseline_pr = report_1["angat_pr_auc"]
    baseline_par = report_1["angat_precision_at_recall"]
    assert 0.5 < baseline_pr < 1.0
    assert 0.5 < baseline_par < 1.0

    # 2. Hold-steady candidate promotes cleanly
    written_2 = train_and_evaluate_temporal(
        baseline_csv,
        model_path,
        report_path,
        n_splits=3,
        gate_promotion=True,
    )
    assert written_2 == report_path
    report_2 = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_2["promotion"]["promoted"] is True
    assert report_2["promotion"]["model_written"] is True
    assert report_2["angat_pr_auc"] == pytest.approx(baseline_pr)
    assert report_2["angat_precision_at_recall"] == pytest.approx(baseline_par)

    # 3. Improved candidate promotes and replaces incumbent artifact
    written_3 = train_and_evaluate_temporal(
        improved_csv,
        model_path,
        report_path,
        n_splits=3,
        gate_promotion=True,
    )
    assert written_3 == report_path
    report_3 = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_3["promotion"]["promoted"] is True
    assert report_3["promotion"]["model_written"] is True
    assert report_3["angat_pr_auc"] > baseline_pr
    assert report_3["angat_precision_at_recall"] > baseline_par
    loaded_model = joblib.load(model_path)
    assert loaded_model.feature_contract_version == "sentinel2-change-v2"


def test_train_and_evaluate_temporal_blocks_single_or_joint_regressions_unless_forced(
    tmp_path: Path,
) -> None:
    good_csv = _make_temporal_csv(tmp_path / "good.csv", seed=42, angat_noisy_negatives=2)
    regressed_csv = _make_temporal_csv(tmp_path / "regressed.csv", seed=99, corrupt_holdout=True)

    model_path = tmp_path / "angat_rf_temporal.joblib"
    report_path = tmp_path / "angat_rf_temporal_metrics.json"

    train_and_evaluate_temporal(
        good_csv,
        model_path,
        report_path,
        n_splits=3,
        gate_promotion=True,
    )
    incumbent_bytes = model_path.read_bytes()
    incumbent_report_text = report_path.read_text(encoding="utf-8")
    incumbent_report = json.loads(incumbent_report_text)
    cand_pr = incumbent_report["angat_pr_auc"]
    cand_par = incumbent_report["angat_precision_at_recall"]

    # 1. PR-AUC-only regression (precision@recall lower on baseline, PR-AUC higher) refuses overwrite
    pr_higher_baseline = tmp_path / "baseline_pr_higher.json"
    pr_higher_baseline.write_text(
        json.dumps(
            {
                "angat_pr_auc": min(1.0, cand_pr + 0.05) if cand_pr < 0.99 else 1.0,
                "angat_precision_at_recall": max(0.0, cand_par - 0.15),
            }
        ),
        encoding="utf-8",
    )
    if cand_pr >= 0.999999:
        # Ensure candidate PR-AUC is strictly below baseline in case of deterministic 1.0
        pr_higher_baseline.write_text(
            json.dumps({"angat_pr_auc": cand_pr + 0.02, "angat_precision_at_recall": 0.50}),
            encoding="utf-8",
        )
    pr_rejected_report = tmp_path / "rejected_pr_only.json"
    train_and_evaluate_temporal(
        good_csv,
        model_path,
        pr_rejected_report,
        n_splits=3,
        gate_promotion=True,
        baseline_report_path=pr_higher_baseline,
    )
    assert model_path.read_bytes() == incumbent_bytes
    pr_payload = json.loads(pr_rejected_report.read_text(encoding="utf-8"))
    assert pr_payload["promotion"]["promoted"] is False
    assert pr_payload["promotion"]["model_written"] is False
    assert "angat_pr_auc" in pr_payload["promotion"]["reason"]

    # 2. precision@recall-only regression refuses overwrite
    par_higher_baseline = tmp_path / "baseline_par_higher.json"
    par_higher_baseline.write_text(
        json.dumps(
            {
                "angat_pr_auc": 0.50,
                "angat_precision_at_recall": cand_par + 0.05,
            }
        ),
        encoding="utf-8",
    )
    par_rejected_report = tmp_path / "rejected_par_only.json"
    train_and_evaluate_temporal(
        good_csv,
        model_path,
        par_rejected_report,
        n_splits=3,
        gate_promotion=True,
        baseline_report_path=par_higher_baseline,
    )
    assert model_path.read_bytes() == incumbent_bytes
    par_payload = json.loads(par_rejected_report.read_text(encoding="utf-8"))
    assert par_payload["promotion"]["promoted"] is False
    assert par_payload["promotion"]["model_written"] is False
    assert "angat_precision_at_recall" in par_payload["promotion"]["reason"]

    # 3. Natural corrupted-holdout regression against same report_path preserves incumbent artifacts
    rejected_path = train_and_evaluate_temporal(
        regressed_csv,
        model_path,
        report_path,
        n_splits=3,
        gate_promotion=True,
    )
    assert rejected_path.name.endswith("_candidate_rejected.json")
    assert model_path.read_bytes() == incumbent_bytes
    assert report_path.read_text(encoding="utf-8") == incumbent_report_text
    rejected_payload = json.loads(rejected_path.read_text(encoding="utf-8"))
    assert rejected_payload["promotion"]["promoted"] is False
    assert rejected_payload["promotion"]["model_written"] is False

    # 4. Missing baseline_report_path fails explicitly rather than silently bypassing gate
    with pytest.raises(FileNotFoundError, match="Baseline report"):
        _resolve_incumbent_report_path(
            model_path,
            report_path,
            tmp_path / "does_not_exist.json",
        )

    # 5. Programmatic force override (gate_promotion=False) overwrites model & report
    forced_report_path = train_and_evaluate_temporal(
        regressed_csv,
        model_path,
        report_path,
        n_splits=3,
        gate_promotion=False,
    )
    assert forced_report_path == report_path
    assert model_path.read_bytes() != incumbent_bytes
    forced_payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert forced_payload["promotion"]["gate_enabled"] is False
    assert forced_payload["promotion"]["promoted"] is True
    assert forced_payload["promotion"]["forced"] is True
    assert forced_payload["promotion"]["model_written"] is True

    # 6. Restore good baseline, then test CLI --force-promote against tmp_path artifacts
    train_and_evaluate_temporal(
        good_csv,
        model_path,
        report_path,
        n_splits=3,
        gate_promotion=False,
    )
    restored_bytes = model_path.read_bytes()

    proc = subprocess.run(
        [
            sys.executable,
            str(_ML_ROOT / "train_temporal_model.py"),
            "--input",
            str(regressed_csv),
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
    cli_summary = json.loads(proc.stdout)
    assert cli_summary["status"] == "success"
    assert cli_summary["promoted"] is True
    assert cli_summary["forced"] is True
    assert cli_summary["model_written"] is True
    assert model_path.read_bytes() != restored_bytes
