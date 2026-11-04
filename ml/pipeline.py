"""Local array-based TANAW detection pipeline.

GEE scene acquisition is deliberately injected at the boundary. This keeps the
pipeline testable without credentials while allowing a scheduled job to pass
real Sentinel-2/Landsat arrays later.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

try:
    from .detectors.rule_based import detect
    from .feature_contract import (
        TEMPORAL_FEATURE_COLUMNS,
        raster_model_features,
        raster_temporal_features,
    )
    from .ndvi.compute import cloud_masked_ndvi
except ImportError:
    from detectors.rule_based import detect
    from feature_contract import (
        TEMPORAL_FEATURE_COLUMNS,
        raster_model_features,
        raster_temporal_features,
    )
    from ndvi.compute import cloud_masked_ndvi


NDArrayF = NDArray[np.floating]


def process_scene(
    scene_stack: NDArrayF,
    qa_mask: NDArray[np.bool_],
    historical_stack: NDArrayF | None = None,
    ndvi_threshold: float = 0.35,
    delta_threshold: float = -0.15,
    min_pixel_area: int = 6,
    rf_model: Any | None = None,
    rf_threshold: float = 0.840,
) -> dict[str, Any]:
    """Mask a scene, compute NDVI/features, and produce rule-based candidates."""
    ndvi = cloud_masked_ndvi(scene_stack, qa_mask)
    historical_ndvi = None
    delta_ndvi = None
    if historical_stack is not None:
        from detectors.random_forest.features import compute_delta_ndvi
        historical_ndvi = cloud_masked_ndvi(
            historical_stack, np.zeros(historical_stack.shape[1:], dtype=bool)
        )
        delta_ndvi = compute_delta_ndvi(ndvi, historical_ndvi)

    candidates = detect(
        ndvi,
        delta_ndvi=delta_ndvi,
        ndvi_threshold=ndvi_threshold,
        delta_threshold=delta_threshold,
        min_pixel_area=min_pixel_area,
    )

    feature_names = getattr(rf_model, "feature_names_in_", None)
    contract_ver = (
        getattr(rf_model, "feature_contract_version", None)
        or getattr(rf_model, "contract_version", None)
    )
    is_temporal_model = False
    if rf_model is not None:
        if feature_names is not None:
            feature_set = set(feature_names)
            if "delta_ndvi" in feature_set or set(TEMPORAL_FEATURE_COLUMNS).issubset(feature_set) or len(feature_names) == 22:
                is_temporal_model = True
        elif contract_ver == "sentinel2-change-v1" or getattr(rf_model, "n_features_in_", None) == 22:
            is_temporal_model = True

    if is_temporal_model and historical_stack is not None:
        features = raster_temporal_features(
            scene_stack,
            historical_stack,
            qa_mask=qa_mask,
        )
    else:
        features = raster_model_features(
            scene_stack,
            qa_mask=qa_mask,
            historical_stack=historical_stack,
        )
    rf_scores = None
    if rf_model is not None:
        try:
            from .model_inference import score_model
        except ImportError:
            from model_inference import score_model
        rf_scores = score_model(
            rf_model,
            features,
            threshold=rf_threshold,
        )
    return {
        "ndvi": ndvi,
        "delta_ndvi": delta_ndvi,
        "features": features,
        "rf_scores": rf_scores,
        "candidates": candidates,
    }


def build_mock_scene(seed: int = 42) -> tuple[NDArrayF, NDArrayF, NDArray[np.bool_]]:
    """Build deterministic reflectance arrays for local integration testing."""
    rng = np.random.default_rng(seed)
    shape = (6, 32, 32)
    historical = rng.uniform(0.35, 0.45, size=shape).astype(np.float32)
    historical[2] = 0.2
    historical[3] = 0.6
    current = historical.copy()
    current[2, 10:18, 12:20] = 0.6
    current[3, 10:18, 12:20] = 0.2
    qa_mask = np.zeros(shape[1:], dtype=bool)
    return current, historical, qa_mask
