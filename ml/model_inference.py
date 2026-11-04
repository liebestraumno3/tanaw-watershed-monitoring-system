"""Random Forest scoring helpers for the production inference path."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    from .feature_contract import (
        MODEL_FEATURE_COLUMNS,
        TEMPORAL_FEATURE_COLUMNS,
        validate_model_features,
        validate_temporal_features,
    )
except ImportError:
    from feature_contract import (
        MODEL_FEATURE_COLUMNS,
        TEMPORAL_FEATURE_COLUMNS,
        validate_model_features,
        validate_temporal_features,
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

    feature_names = getattr(model, "feature_names_in_", None)
    n_features = getattr(model, "n_features_in_", None)
    contract_ver = (
        getattr(model, "feature_contract_version", None)
        or getattr(model, "contract_version", None)
    )

    is_temporal = False
    if feature_names is not None:
        feature_set = set(feature_names)
        if "delta_ndvi" in feature_set or set(TEMPORAL_FEATURE_COLUMNS).issubset(feature_set) or len(feature_names) == 22:
            is_temporal = True
    elif contract_ver == "sentinel2-change-v1" or n_features == 22:
        is_temporal = True
    elif set(TEMPORAL_FEATURE_COLUMNS).issubset(features.columns):
        is_temporal = True

    if is_temporal:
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
