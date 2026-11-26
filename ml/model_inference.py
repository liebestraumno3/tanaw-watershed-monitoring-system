"""Random Forest scoring helpers for the production inference path."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    from .feature_contract import (
        TEMPORAL_FEATURE_CONTRACT_VERSION,
        TEMPORAL_V2_FEATURE_CONTRACT_VERSION,
        detect_model_contract,
        validate_model_features,
        validate_temporal_features,
        validate_temporal_v2_features,
    )
except ImportError:
    from feature_contract import (
        TEMPORAL_FEATURE_CONTRACT_VERSION,
        TEMPORAL_V2_FEATURE_CONTRACT_VERSION,
        detect_model_contract,
        validate_model_features,
        validate_temporal_features,
        validate_temporal_v2_features,
    )


def load_rf_model(path: str | Path) -> Any:
    """Load a persisted model artifact and verify it supports RF probabilities."""
    model = joblib.load(path)
    if not hasattr(model, "predict_proba") or not hasattr(model, "predict"):
        raise TypeError("model artifact must provide predict and predict_proba")
    classes = getattr(model, "classes_", None)
    if classes is not None and list(classes) != [0, 1]:
        raise TypeError("model artifact must expose binary classes [0, 1]")
    return model


def score_model(
    model: Any,
    features: pd.DataFrame,
    *,
    threshold: float = 0.840,
) -> pd.DataFrame:
    """Add RF probability and review-only prediction columns to model features."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

    contract = detect_model_contract(model, features.columns)
    if contract == TEMPORAL_V2_FEATURE_CONTRACT_VERSION:
        validated = validate_temporal_v2_features(features)
    elif contract == TEMPORAL_FEATURE_CONTRACT_VERSION:
        validated = validate_temporal_features(features)
    else:
        validated = validate_model_features(features)

    classes = getattr(model, "classes_", None)
    if classes is not None and list(classes) != [0, 1]:
        raise TypeError("model must expose binary classes [0, 1]")
    probabilities = np.asarray(model.predict_proba(validated))[:, 1]
    predictions = (probabilities >= threshold).astype(np.int8)
    return pd.DataFrame({
        "rf_probability": probabilities.astype(np.float32),
        "rf_prediction": predictions,
    }, index=features.index)
