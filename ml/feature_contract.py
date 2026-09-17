"""Shared Sentinel-2 feature contract for training and raster inference."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from detectors.random_forest.features import raster_to_dataframe

SENTINEL2_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
MODEL_FEATURE_COLUMNS = [*SENTINEL2_BANDS, "ndvi", "ndwi", "ndmi"]
FEATURE_CONTRACT_VERSION = "sentinel2-sr-v1"

TEMPORAL_FEATURE_COLUMNS = [
    "delta_ndvi",
    "delta_swir1",
    "delta_swir2",
    "delta_red",
    "delta_nir",
    "delta_ndmi",
    "ndvi",
    "ndwi",
    "ndmi",
]
TEMPORAL_FEATURE_CONTRACT_VERSION = "sentinel2-change-v1"


def validate_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return model columns in contract order or raise a descriptive error."""
    missing = set(MODEL_FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"model features missing columns: {sorted(missing)}")
    features = frame[MODEL_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("model features contain non-finite values")
    return features.astype(np.float32)


def validate_temporal_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return temporal change columns in exact contract order or raise a descriptive error."""
    missing = set(TEMPORAL_FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"temporal model features missing columns: {sorted(missing)}")
    features = frame[TEMPORAL_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("temporal model features contain non-finite values")
    return features.astype(np.float32)


def raster_model_features(
    scene_stack: NDArray[np.floating],
    qa_mask: NDArray[np.bool_] | None = None,
    historical_stack: NDArray[np.floating] | None = None,
) -> pd.DataFrame:
    """Build the exact feature table expected by the trained Sentinel-2 model."""
    frame = raster_to_dataframe(
        scene_stack,
        qa_mask=qa_mask,
        historical_stack=historical_stack,
        band_names=SENTINEL2_BANDS,
        source="sentinel-2",
        normalize=False,
        include_texture=False,
    )
    frame = frame.rename(columns={
        "ndwi_mcfeeters": "ndwi",
        "ndwi_gao": "ndmi",
    })
    return validate_model_features(frame)


def validate_band_names(names: Iterable[str]) -> None:
    actual = list(names)
    if actual != SENTINEL2_BANDS:
        raise ValueError(
            f"Sentinel-2 bands must be ordered {SENTINEL2_BANDS}; got {actual}"
        )
