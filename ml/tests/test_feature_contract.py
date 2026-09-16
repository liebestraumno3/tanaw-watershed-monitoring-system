"""Tests for the shared training and inference feature contract."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ML_ROOT = Path(__file__).resolve().parents[1]
if str(_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(_ML_ROOT))

from detectors.random_forest.train import train_random_forest
from feature_contract import MODEL_FEATURE_COLUMNS, raster_model_features
from model_inference import score_model


def test_raster_features_match_training_contract():
    stack = np.ones((6, 3, 4), dtype=np.float32)
    stack[2] = 0.2
    stack[3] = 0.6

    frame = raster_model_features(stack)

    assert list(frame.columns) == MODEL_FEATURE_COLUMNS
    assert frame.shape == (12, len(MODEL_FEATURE_COLUMNS))
    assert frame.dtypes.eq(np.float32).all()


def test_rf_scores_use_contract_columns_and_threshold():
    rng = np.random.default_rng(42)
    features = pd.DataFrame(
        rng.uniform(0.0, 1.0, size=(20, len(MODEL_FEATURE_COLUMNS))),
        columns=MODEL_FEATURE_COLUMNS,
    )
    labels = [0] * 10 + [1] * 10
    model = train_random_forest(features, labels, n_estimators=10)

    scores = score_model(model, features, threshold=0.8)

    assert list(scores.columns) == ["rf_probability", "rf_prediction"]
    assert scores.index.equals(features.index)
    assert scores["rf_probability"].between(0.0, 1.0).all()
    assert set(scores["rf_prediction"].unique()).issubset({0, 1})


def test_rf_score_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="between 0 and 1"):
        score_model(object(), pd.DataFrame(columns=MODEL_FEATURE_COLUMNS), threshold=1.1)
