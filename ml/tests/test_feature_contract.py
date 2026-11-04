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
from feature_contract import (
    MODEL_FEATURE_COLUMNS,
    TEMPORAL_FEATURE_COLUMNS,
    raster_model_features,
    raster_temporal_features,
    validate_model_features,
    validate_temporal_features,
)
from model_inference import load_rf_model, score_model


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


def test_validate_temporal_features_success():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        rng.uniform(0.0, 1.0, size=(15, len(TEMPORAL_FEATURE_COLUMNS))),
        columns=TEMPORAL_FEATURE_COLUMNS,
    )
    validated = validate_temporal_features(df)
    assert list(validated.columns) == TEMPORAL_FEATURE_COLUMNS
    assert validated.shape == (15, len(TEMPORAL_FEATURE_COLUMNS))
    assert validated.dtypes.eq(np.float32).all()


def test_validate_temporal_features_missing_columns():
    df = pd.DataFrame({"delta_ndvi": [0.1, 0.2], "delta_swir1": [0.05, 0.03]})
    with pytest.raises(ValueError, match="temporal model features missing columns"):
        validate_temporal_features(df)


def test_validate_temporal_features_rejects_non_finite():
    df = pd.DataFrame(
        np.zeros((5, len(TEMPORAL_FEATURE_COLUMNS))),
        columns=TEMPORAL_FEATURE_COLUMNS,
    )
    df.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="temporal model features contain non-finite values"):
        validate_temporal_features(df)


def test_raster_temporal_features_matches_contract():
    scene = np.ones((6, 4, 4), dtype=np.float32) * 0.4
    scene[2] = 0.2
    scene[3] = 0.6
    hist = np.ones((6, 4, 4), dtype=np.float32) * 0.35
    hist[2] = 0.15
    hist[3] = 0.55

    features = raster_temporal_features(scene, hist)
    assert list(features.columns) == TEMPORAL_FEATURE_COLUMNS
    assert features.shape == (16, len(TEMPORAL_FEATURE_COLUMNS))
    assert features.dtypes.eq(np.float32).all()


def test_raster_temporal_features_shape_mismatch_raises():
    scene = np.ones((6, 4, 4), dtype=np.float32)
    hist = np.ones((6, 5, 5), dtype=np.float32)
    with pytest.raises(ValueError, match="identical shapes"):
        raster_temporal_features(scene, hist)


def test_raster_temporal_features_with_qa_mask():
    scene = np.ones((6, 4, 4), dtype=np.float32) * 0.3
    hist = np.ones((6, 4, 4), dtype=np.float32) * 0.3
    qa_mask = np.zeros((4, 4), dtype=bool)
    qa_mask[0, :] = True  # Mask 4 pixels

    features = raster_temporal_features(scene, hist, qa_mask=qa_mask)
    assert features.shape == (12, len(TEMPORAL_FEATURE_COLUMNS))


def test_score_model_temporal_routing():
    model_path = _ML_ROOT / "data" / "models" / "angat_rf_temporal.joblib"
    model = load_rf_model(model_path)

    rng = np.random.default_rng(42)
    features = pd.DataFrame(
        rng.uniform(0.1, 0.5, size=(10, len(TEMPORAL_FEATURE_COLUMNS))),
        columns=TEMPORAL_FEATURE_COLUMNS,
    )

    scores = score_model(model, features, threshold=0.84)
    assert list(scores.columns) == ["rf_probability", "rf_prediction"]
    assert len(scores) == 10
    assert scores["rf_probability"].between(0.0, 1.0).all()
    assert set(scores["rf_prediction"].unique()).issubset({0, 1})
