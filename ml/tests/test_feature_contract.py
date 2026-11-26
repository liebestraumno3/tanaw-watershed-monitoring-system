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
    TEMPORAL_V2_FEATURE_COLUMNS,
    _normalize_stack,
    compute_temporal_feature_maps,
    enrich_temporal_dataframe,
    raster_model_features,
    raster_temporal_features,
    raster_temporal_v2_features,
    validate_model_features,
    validate_temporal_features,
    validate_temporal_v2_features,
)
from model_inference import load_rf_model, score_model
from pipeline import build_mock_scene, process_scene
from train_temporal_model import filter_temporally_consistent_training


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


def test_raster_temporal_v2_and_csv_enrichment_match():
    scene = np.full((6, 2, 2), 0.2, dtype=np.float32)
    scene[0] = 0.05  # B2
    scene[1] = 0.08  # B3
    scene[2] = 0.14  # B4
    scene[3] = 0.22  # B8
    scene[4] = 0.26  # B11
    scene[5] = 0.16  # B12

    hist = np.full((6, 2, 2), 0.1, dtype=np.float32)
    hist[0] = 0.03
    hist[1] = 0.05
    hist[2] = 0.04
    hist[3] = 0.45
    hist[4] = 0.13
    hist[5] = 0.06

    v2_raster = raster_temporal_v2_features(scene, hist)
    assert list(v2_raster.columns) == TEMPORAL_V2_FEATURE_COLUMNS
    assert v2_raster.shape == (4, len(TEMPORAL_V2_FEATURE_COLUMNS))

    # Build equivalent CSV row inputs and confirm enrich_temporal_dataframe agrees
    csv_row = pd.DataFrame({
        "B2": [float(scene[0, 0, 0])],
        "B3": [float(scene[1, 0, 0])],
        "B4": [float(scene[2, 0, 0])],
        "B8": [float(scene[3, 0, 0])],
        "B11": [float(scene[4, 0, 0])],
        "B12": [float(scene[5, 0, 0])],
        "delta_blue": [float(scene[0, 0, 0] - hist[0, 0, 0])],
        "delta_green": [float(scene[1, 0, 0] - hist[1, 0, 0])],
        "delta_red": [float(scene[2, 0, 0] - hist[2, 0, 0])],
        "delta_nir": [float(scene[3, 0, 0] - hist[3, 0, 0])],
        "delta_swir1": [float(scene[4, 0, 0] - hist[4, 0, 0])],
        "delta_swir2": [float(scene[5, 0, 0] - hist[5, 0, 0])],
        "pre_ndvi": [float(v2_raster["pre_ndvi"].iloc[0])],
        "delta_ndvi": [float(v2_raster["delta_ndvi"].iloc[0])],
        "delta_ndmi": [float(v2_raster["delta_ndmi"].iloc[0])],
        "ndvi": [float(v2_raster["ndvi"].iloc[0])],
        "ndwi": [float(v2_raster["ndwi"].iloc[0])],
        "ndmi": [float(v2_raster["ndmi"].iloc[0])],
    })
    enriched = validate_temporal_v2_features(enrich_temporal_dataframe(csv_row))
    assert np.allclose(enriched.iloc[0].to_numpy(), v2_raster.iloc[0].to_numpy(), atol=1e-5)


def test_filter_temporally_consistent_training_and_historical_qa_mask():
    df = pd.DataFrame({
        "label": [1, 1, 0, 0],
        "delta_ndvi": [-0.25, 0.05, 0.01, -0.35],
    })
    filtered = filter_temporally_consistent_training(df)
    # Stale positive (index 1, delta_ndvi=0.05) is dropped; hard negative (index 3, -0.35) is retained.
    assert list(filtered.index) == [0, 2, 3]

    curr, hist, qa = build_mock_scene(42)
    hist_qa = np.zeros_like(qa)
    hist_qa[0, :5] = True
    res = process_scene(curr, qa, historical_stack=hist, historical_qa_mask=hist_qa)
    assert np.isnan(res["delta_ndvi"][0, :5]).all()


def test_score_model_temporal_routing():
    model_path = _ML_ROOT / "data" / "models" / "angat_rf_temporal.joblib"
    model = load_rf_model(model_path)

    rng = np.random.default_rng(42)
    features = pd.DataFrame(
        rng.uniform(0.1, 0.5, size=(10, len(TEMPORAL_V2_FEATURE_COLUMNS))),
        columns=TEMPORAL_V2_FEATURE_COLUMNS,
    )

    scores = score_model(model, features, threshold=0.84)
    assert list(scores.columns) == ["rf_probability", "rf_prediction"]
    assert len(scores) == 10
    assert scores["rf_probability"].between(0.0, 1.0).all()
    assert set(scores["rf_prediction"].unique()).issubset({0, 1})

    # Verify sentinel2-change-v1 backwards compatibility on a 9-feature RF
    v1_features = pd.DataFrame(
        rng.uniform(0.1, 0.5, size=(20, len(TEMPORAL_FEATURE_COLUMNS))),
        columns=TEMPORAL_FEATURE_COLUMNS,
    )
    v1_model = train_random_forest(v1_features, [0] * 10 + [1] * 10, n_estimators=10)
    v1_scores = score_model(v1_model, v1_features, threshold=0.84)
    assert len(v1_scores) == 20


def test_normalize_stack_preserves_scaled_and_handles_sensor_dn():
    # Already-scaled reflectance with sparse glint <= 10.0 must remain unscaled (scale=1.0)
    scaled = np.full((6, 2, 2), 0.25, dtype=np.float32)
    scaled[0, 0, 0] = 4.5
    np.testing.assert_allclose(_normalize_stack(scaled, source="sentinel-2"), scaled)
    np.testing.assert_allclose(_normalize_stack(scaled, source="landsat"), scaled)

    # Sentinel-2 DN (peak > 10.0) divides by 10000.0
    s2_dn = np.full((6, 2, 2), 2500.0, dtype=np.float32)
    s2_norm = _normalize_stack(s2_dn, source="sentinel-2")
    np.testing.assert_allclose(s2_norm, 0.25, atol=1e-6)
    np.testing.assert_allclose(_normalize_stack(s2_dn), 0.25, atol=1e-6)

    # Landsat C2 L2 DN (peak > 10.0) uses 0.0000275 * DN - 0.2 clamped to [0, 1]
    ls_dn = np.full((6, 2, 2), 20000.0, dtype=np.float32)
    ls_dn[0, 0, 0] = 5000.0   # 0.0000275 * 5000 - 0.2 = -0.0625 -> clamped to 0.0
    ls_dn[1, 0, 0] = 50000.0  # 0.0000275 * 50000 - 0.2 = 1.175 -> clamped to 1.0
    ls_dn[2, 0, 1] = np.nan
    ls_norm = _normalize_stack(ls_dn, source="landsat")
    assert ls_norm[0, 0, 0] == pytest.approx(0.0, abs=1e-6)
    assert ls_norm[1, 0, 0] == pytest.approx(1.0, abs=1e-6)
    assert np.isnan(ls_norm[2, 0, 1])
    assert ls_norm[3, 1, 1] == pytest.approx(0.35, abs=1e-6)


def test_compute_temporal_feature_maps_supports_cross_sensor_sources():
    # Current Landsat raw DN vs Historical Sentinel-2 raw DN
    ls_cur = np.full((6, 3, 3), 10000.0, dtype=np.float32)  # 0.075 reflectance
    ls_cur[2] = 14545.454  # Red ~0.20
    ls_cur[3] = 14545.454  # NIR ~0.20 -> NDVI = 0.0
    ls_cur[4] = 18181.818  # SWIR1 ~0.30
    ls_cur[5] = 14545.454  # SWIR2 ~0.20

    s2_hist = np.full((6, 3, 3), 1000.0, dtype=np.float32)  # 0.10 reflectance
    s2_hist[2] = 500.0   # Red 0.05
    s2_hist[3] = 4500.0  # NIR 0.45 -> NDVI = 0.80
    s2_hist[4] = 1200.0  # SWIR1 0.12
    s2_hist[5] = 600.0   # SWIR2 0.06

    maps = compute_temporal_feature_maps(
        ls_cur,
        s2_hist,
        source="landsat",
        historical_source="sentinel-2",
    )
    assert maps["B4"][0, 0] == pytest.approx(0.20, abs=1e-4)
    assert maps["B8"][0, 0] == pytest.approx(0.20, abs=1e-4)
    assert maps["pre_ndvi"][0, 0] == pytest.approx(0.80, abs=1e-4)
    assert maps["ndvi"][0, 0] == pytest.approx(0.0, abs=1e-4)
    assert maps["delta_ndvi"][0, 0] == pytest.approx(-0.80, abs=1e-4)
    assert maps["delta_swir1"][0, 0] == pytest.approx(0.18, abs=1e-4)

    # Pre-calibrated [0, 1] inputs from both sensors must yield identical features
    ls_scaled = _normalize_stack(ls_cur, source="landsat")
    s2_scaled = _normalize_stack(s2_hist, source="sentinel-2")
    maps_scaled = compute_temporal_feature_maps(
        ls_scaled,
        s2_scaled,
        source="landsat",
        historical_source="sentinel-2",
    )
    np.testing.assert_allclose(maps_scaled["delta_ndvi"], maps["delta_ndvi"], atol=1e-6)
    np.testing.assert_allclose(maps_scaled["B4"], maps["B4"], atol=1e-6)
