"""Train and evaluate TANAW's Random Forest from sampled manual labels."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from detectors.random_forest.train import train_random_forest
from feature_contract import (
    FEATURE_CONTRACT_VERSION,
    MODEL_FEATURE_COLUMNS,
    validate_model_features,
)


FEATURE_COLUMNS = MODEL_FEATURE_COLUMNS


def _threshold_metrics(labels: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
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


def _region_held_out_evaluation(frame: pd.DataFrame, random_state: int) -> dict:
    training = frame[frame["dataset"] == "train"].copy()
    regions = sorted(training["region"].dropna().unique())
    results = []
    skipped = []
    aggregate_labels = []
    aggregate_predictions = []
    for region in regions:
        validation = training[training["region"] == region]
        fit = training[training["region"] != region]
        if fit["label"].nunique() < 2:
            skipped.append({
                "region": region,
                "reason": "remaining training rows contain fewer than two labels",
            })
            continue
        model = train_random_forest(
            fit[FEATURE_COLUMNS], fit["label"], random_state=random_state,
        )
        predictions = model.predict(validation[FEATURE_COLUMNS])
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
    return {
        "regions": results,
        "skipped": skipped,
        "aggregate": {
            "rows": len(aggregate_labels),
            "classification_report": classification_report(
                aggregate_labels, aggregate_predictions,
                output_dict=True, zero_division=0,
            ),
        },
    }


def train_and_evaluate(
    input_path: str | Path,
    model_path: str | Path,
    report_path: str | Path,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> Path:
    frame = pd.read_csv(input_path)
    required = set(FEATURE_COLUMNS) | {"label", "dataset", "clearing_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"sampled features missing columns: {sorted(missing)}")
    validate_model_features(frame)

    training = frame[frame["dataset"] == "train"].copy()
    target = training["label"].astype(int)
    groups = training["clearing_id"].astype(str)
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    train_indices, validation_indices = next(
        splitter.split(training[FEATURE_COLUMNS], target, groups)
    )
    train_frame = training.iloc[train_indices]
    validation_frame = training.iloc[validation_indices]

    model = train_random_forest(
        train_frame[FEATURE_COLUMNS],
        train_frame["label"],
        random_state=random_state,
    )
    validation_predictions = model.predict(validation_frame[FEATURE_COLUMNS])
    validation_probabilities = model.predict_proba(validation_frame[FEATURE_COLUMNS])[:, 1]
    validation_report = classification_report(
        validation_frame["label"],
        validation_predictions,
        output_dict=True,
        zero_division=0,
    )
    selected_threshold, selected_threshold_metrics = _select_validation_threshold(
        validation_frame["label"], validation_probabilities,
    )

    angat = frame[frame["dataset"] == "test"].copy()
    angat_probabilities = model.predict_proba(angat[FEATURE_COLUMNS])[:, 1]
    angat_predictions = model.predict(angat[FEATURE_COLUMNS])
    angat_positive_count = int((angat_predictions == 1).sum())
    angat_false_positive_rate = (
        float(angat_positive_count / len(angat)) if len(angat) else None
    )
    angat_selected_predictions = (angat_probabilities >= selected_threshold).astype(int)

    model_destination = Path(model_path)
    model_destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_destination)
    report_destination = Path(report_path)
    report_destination.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "input": str(input_path),
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "training_rows": int(len(training)),
        "training_groups": int(groups.nunique()),
        "fit_rows": int(len(train_frame)),
        "fit_groups": int(train_frame["clearing_id"].nunique()),
        "validation_rows": int(len(validation_frame)),
        "validation_groups": int(validation_frame["clearing_id"].nunique()),
        "validation_group_overlap": int(
            len(
                set(train_frame["clearing_id"])
                & set(validation_frame["clearing_id"])
            )
        ),
        "validation_confusion_matrix": confusion_matrix(
            validation_frame["label"], validation_predictions
        ).tolist(),
        "validation_classification_report": validation_report,
        "validation_thresholds": {
            "fixed_0_5": _threshold_metrics(
                validation_frame["label"], validation_probabilities, 0.5,
            ),
            "selected_on_validation": selected_threshold_metrics,
        },
        "angat_test_rows": int(len(angat)),
        "angat_predicted_positive": angat_positive_count,
        "angat_false_positive_rate": angat_false_positive_rate,
        "angat_selected_threshold": {
            "threshold": selected_threshold,
            "predicted_positive": int(angat_selected_predictions.sum()),
            "false_positive_rate": (
                float(angat_selected_predictions.mean()) if len(angat) else None
            ),
        },
        "region_held_out": _region_held_out_evaluation(frame, random_state),
        "model": str(model_destination),
    }
    report_destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report_destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    train_and_evaluate(args.input, args.model, args.report)


if __name__ == "__main__":
    main()