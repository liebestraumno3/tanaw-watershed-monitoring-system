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
        TEMPORAL_FEATURE_CONTRACT_VERSION,
        TEMPORAL_V2_FEATURE_CONTRACT_VERSION,
        detect_model_contract,
        raster_model_features,
        raster_temporal_features,
        raster_temporal_v2_features,
    )
    from .ndvi.compute import cloud_masked_ndvi
except ImportError:
    from detectors.rule_based import detect
    from feature_contract import (
        TEMPORAL_FEATURE_CONTRACT_VERSION,
        TEMPORAL_V2_FEATURE_CONTRACT_VERSION,
        detect_model_contract,
        raster_model_features,
        raster_temporal_features,
        raster_temporal_v2_features,
    )
    from ndvi.compute import cloud_masked_ndvi


NDArrayF = NDArray[np.floating]


def process_scene(
    scene_stack: NDArrayF,
    qa_mask: NDArray[np.bool_],
    historical_stack: NDArrayF | None = None,
    ndvi_threshold: float = 0.35,
    delta_threshold: float = -0.15,
    min_pixel_area: int | None = None,
    rf_model: Any | None = None,
    rf_threshold: float = 0.840,
    historical_qa_mask: NDArray[np.bool_] | None = None,
    candidate_exclusion_mask: NDArray[np.bool_] | None = None,
    pixel_size_m: float = 10.0,
) -> dict[str, Any]:
    """Mask a scene, compute NDVI/features, and produce rule-based candidates."""
    effective_qa_mask = qa_mask
    if historical_qa_mask is not None:
        if historical_qa_mask.shape != qa_mask.shape:
            raise ValueError(
                f"historical_qa_mask shape {historical_qa_mask.shape} must match qa_mask {qa_mask.shape}"
            )
        effective_qa_mask = qa_mask | historical_qa_mask

    ndvi = cloud_masked_ndvi(scene_stack, effective_qa_mask)
    historical_ndvi = None
    delta_ndvi = None
    if historical_stack is not None:
        from detectors.random_forest.features import compute_delta_ndvi
        hist_mask = (
            effective_qa_mask
            if historical_qa_mask is not None
            else np.zeros(historical_stack.shape[1:], dtype=bool)
        )
        historical_ndvi = cloud_masked_ndvi(historical_stack, hist_mask)
        delta_ndvi = compute_delta_ndvi(ndvi, historical_ndvi)

    detect_ndvi = ndvi
    detect_delta = delta_ndvi
    if candidate_exclusion_mask is not None:
        if candidate_exclusion_mask.shape != qa_mask.shape:
            raise ValueError(
                f"candidate_exclusion_mask shape {candidate_exclusion_mask.shape} must match qa_mask {qa_mask.shape}"
            )
        detect_ndvi = np.where(candidate_exclusion_mask, np.nan, ndvi).astype(np.float32)
        if delta_ndvi is not None:
            detect_delta = np.where(candidate_exclusion_mask, np.nan, delta_ndvi).astype(np.float32)

    candidates = detect(
        detect_ndvi,
        delta_ndvi=detect_delta,
        ndvi_threshold=ndvi_threshold,
        delta_threshold=delta_threshold,
        min_pixel_area=min_pixel_area,
        pixel_size_m=pixel_size_m,
    )

    contract = detect_model_contract(rf_model) if rf_model is not None else None
    if contract == TEMPORAL_V2_FEATURE_CONTRACT_VERSION and historical_stack is not None:
        features = raster_temporal_v2_features(
            scene_stack,
            historical_stack,
            qa_mask=effective_qa_mask,
        )
    elif contract == TEMPORAL_FEATURE_CONTRACT_VERSION and historical_stack is not None:
        features = raster_temporal_features(
            scene_stack,
            historical_stack,
            qa_mask=effective_qa_mask,
        )
    else:
        features = raster_model_features(
            scene_stack,
            qa_mask=effective_qa_mask,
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
