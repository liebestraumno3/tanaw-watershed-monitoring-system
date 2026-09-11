"""Evaluation helpers for labeled TANAW detection data."""
from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
)


def evaluate_model(model, features: pd.DataFrame, labels: Iterable[int]) -> dict:
    """Return reproducible classification metrics for a held-out dataset."""
    target = pd.Series(labels)
    if len(target) != len(features):
        raise ValueError("labels length must match feature rows")
    predictions = model.predict(features)
    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "classification_report": classification_report(
            target, predictions, output_dict=True, zero_division=0
        ),
    }
