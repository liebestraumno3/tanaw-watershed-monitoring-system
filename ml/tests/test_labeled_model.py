"""Focused tests for grouped manual-label model evaluation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ML_ROOT = Path(__file__).resolve().parents[1]
if str(_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(_ML_ROOT))

from train_labeled_model import (
    FEATURE_COLUMNS,
    _region_held_out_evaluation,
    _select_validation_threshold,
)


def _evaluation_frame() -> pd.DataFrame:
    rows = []
    for region_index, region in enumerate(("north", "south", "single_class")):
        labels = (0, 1, 0, 1) if region != "single_class" else (0, 0, 0, 0)
        for point_index, label in enumerate(labels):
            values = np.full(len(FEATURE_COLUMNS), 0.1 + label * 0.7)
            values[0] += region_index * 0.01 + point_index * 0.001
            rows.append({
                **dict(zip(FEATURE_COLUMNS, values)),
                "label": label,
                "dataset": "train",
                "region": region,
                "clearing_id": f"{region}:{point_index}",
            })
    return pd.DataFrame(rows)


def test_selected_threshold_uses_validation_probabilities():
    labels = pd.Series([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.45, 0.9])

    threshold, metrics = _select_validation_threshold(labels, probabilities)

    assert threshold == 0.45
    assert metrics["threshold"] == threshold
    assert metrics["classification_report"]["1"]["f1-score"] == 1.0


def test_region_evaluation_keeps_single_class_region_visible():
    result = _region_held_out_evaluation(_evaluation_frame(), random_state=42)

    assert result["skipped"] == []
    assert {item["region"] for item in result["regions"]} == {
        "north", "south", "single_class",
    }
    single_class = next(
        item for item in result["regions"] if item["region"] == "single_class"
    )
    assert single_class["positive_rows"] == 0
    assert single_class["rows"] == 4
