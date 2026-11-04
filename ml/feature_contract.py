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


def raster_temporal_features(
    scene_stack: NDArray[np.floating],
    historical_stack: NDArray[np.floating],
    qa_mask: NDArray[np.bool_] | None = None,
) -> pd.DataFrame:
    """Build the bi-temporal change feature table expected by sentinel2-change-v1 models."""
    if scene_stack.shape != historical_stack.shape:
        raise ValueError("scene_stack and historical_stack must have identical shapes")
    if scene_stack.ndim != 3 or scene_stack.shape[0] < len(SENTINEL2_BANDS):
        raise ValueError(
            f"scene_stack and historical_stack must have shape (>=6, rows, cols); got {scene_stack.shape}"
        )

    scale = 10000.0 if float(np.nanmax(scene_stack)) > 10.0 else 1.0
    cur = (scene_stack / scale).astype(np.float32)
    hist = (historical_stack / scale).astype(np.float32)

    def _normalized_diff(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
        den = b1 + b2
        with np.errstate(divide="ignore", invalid="ignore"):
            res = np.where(den == 0, 0.0, (b1 - b2) / den)
            res = np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=-1.0)
        return res.astype(np.float32)

    # Sentinel-2 band indices:
    # 0: B2 (blue), 1: B3 (green), 2: B4 (red), 3: B8 (nir), 4: B11 (swir1), 5: B12 (swir2)
    cur_ndvi = _normalized_diff(cur[3], cur[2])
    hist_ndvi = _normalized_diff(hist[3], hist[2])
    delta_ndvi = cur_ndvi - hist_ndvi

    cur_ndwi = _normalized_diff(cur[1], cur[3])
    cur_ndmi = _normalized_diff(cur[3], cur[4])
    hist_ndmi = _normalized_diff(hist[3], hist[4])
    delta_ndmi = cur_ndmi - hist_ndmi

    delta_swir1 = cur[4] - hist[4]
    delta_swir2 = cur[5] - hist[5]
    delta_red = cur[2] - hist[2]
    delta_nir = cur[3] - hist[3]

    raw_dict = {
        "delta_ndvi": delta_ndvi.reshape(-1),
        "delta_swir1": delta_swir1.reshape(-1),
        "delta_swir2": delta_swir2.reshape(-1),
        "delta_red": delta_red.reshape(-1),
        "delta_nir": delta_nir.reshape(-1),
        "delta_ndmi": delta_ndmi.reshape(-1),
        "ndvi": cur_ndvi.reshape(-1),
        "ndwi": cur_ndwi.reshape(-1),
        "ndmi": cur_ndmi.reshape(-1),
    }
    df = pd.DataFrame(raw_dict)
    if qa_mask is not None:
        if qa_mask.shape != scene_stack.shape[1:]:
            raise ValueError(
                f"qa_mask shape {qa_mask.shape} does not match scene dimensions {scene_stack.shape[1:]}"
            )
        keep = ~qa_mask.reshape(-1)
        df = df.loc[keep].reset_index(drop=True)
    df = df.fillna(0.0)
    return validate_temporal_features(df)


def validate_band_names(names: Iterable[str]) -> None:
    actual = list(names)
    if actual != SENTINEL2_BANDS:
        raise ValueError(
            f"Sentinel-2 bands must be ordered {SENTINEL2_BANDS}; got {actual}"
        )
