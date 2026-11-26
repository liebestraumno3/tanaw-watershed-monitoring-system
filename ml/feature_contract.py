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
ALPHAEARTH_EMBEDDING_BANDS = tuple(f"A{idx:02d}" for idx in range(64))
IMERG_HALF_HOURLY_HOURS = 0.5
COMPOUND_SIGNAL_FIELDS = (
    "elevation_m",
    "slope_deg",
    "rainfall_7d_mm",
    "rainfall_30d_mm",
    "thermal_hotspot_detected",
    "firms_max_brightness",
    "embedding_drift_score",
    "compound_hazard_score",
)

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

TEMPORAL_V2_FEATURE_COLUMNS = [
    *TEMPORAL_FEATURE_COLUMNS,
    "pre_ndvi",
    "rel_delta_ndvi",
    "nbr",
    "delta_nbr",
    "bsi",
    "delta_bsi",
    "B4",
    "B8",
    "B11",
    "B12",
]
TEMPORAL_V2_FEATURE_CONTRACT_VERSION = "sentinel2-change-v2"


def _validate_feature_subset(
    frame: pd.DataFrame,
    columns: list[str],
    label: str,
) -> pd.DataFrame:
    """Validate required columns in exact contract order and coerce to float32."""
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{label} missing columns: {sorted(missing)}")
    features = frame[columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError(f"{label} contain non-finite values")
    return features.astype(np.float32)


def validate_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return model columns in contract order or raise a descriptive error."""
    return _validate_feature_subset(frame, MODEL_FEATURE_COLUMNS, "model features")


def validate_temporal_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return temporal change columns in exact contract order or raise a descriptive error."""
    return _validate_feature_subset(frame, TEMPORAL_FEATURE_COLUMNS, "temporal model features")


def validate_temporal_v2_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return expanded bi-temporal v2 columns in exact contract order or raise an error."""
    return _validate_feature_subset(
        frame,
        TEMPORAL_V2_FEATURE_COLUMNS,
        "temporal model features",
    )


def _safe_normalized_diff(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """Compute (b1 - b2) / (b1 + b2) safely without division-by-zero artifacts."""
    num = np.asarray(b1, dtype=np.float32) - np.asarray(b2, dtype=np.float32)
    den = np.asarray(b1, dtype=np.float32) + np.asarray(b2, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.where(np.abs(den) < 1e-12, 0.0, num / den)
        res = np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=-1.0)
    return res.astype(np.float32)


def enrich_temporal_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Add v2 baseline-normalized, NBR, and BSI features to a temporal CSV DataFrame."""
    if all(col in frame.columns for col in TEMPORAL_V2_FEATURE_COLUMNS):
        return frame
    enriched = frame.copy()
    req = {"B2", "B4", "B8", "B11", "B12", "delta_blue", "delta_red", "delta_nir", "delta_swir1", "delta_swir2", "pre_ndvi", "delta_ndvi"}
    missing = req - set(enriched.columns)
    if missing:
        raise ValueError(f"cannot compute v2 temporal features; missing source columns: {sorted(missing)}")

    b2_post = enriched["B2"].to_numpy(dtype=np.float32)
    b4_post = enriched["B4"].to_numpy(dtype=np.float32)
    b8_post = enriched["B8"].to_numpy(dtype=np.float32)
    b11_post = enriched["B11"].to_numpy(dtype=np.float32)
    b12_post = enriched["B12"].to_numpy(dtype=np.float32)

    b2_pre = b2_post - enriched["delta_blue"].to_numpy(dtype=np.float32)
    b4_pre = b4_post - enriched["delta_red"].to_numpy(dtype=np.float32)
    b8_pre = b8_post - enriched["delta_nir"].to_numpy(dtype=np.float32)
    b11_pre = b11_post - enriched["delta_swir1"].to_numpy(dtype=np.float32)
    b12_pre = b12_post - enriched["delta_swir2"].to_numpy(dtype=np.float32)

    nbr_post = _safe_normalized_diff(b8_post, b12_post)
    nbr_pre = _safe_normalized_diff(b8_pre, b12_pre)
    bsi_post = _safe_normalized_diff(b11_post + b4_post, b8_post + b2_post)
    bsi_pre = _safe_normalized_diff(b11_pre + b4_pre, b8_pre + b2_pre)

    enriched["nbr"] = nbr_post
    enriched["delta_nbr"] = (nbr_post - nbr_pre).astype(np.float32)
    enriched["bsi"] = bsi_post
    enriched["delta_bsi"] = (bsi_post - bsi_pre).astype(np.float32)
    pre_ndvi = enriched["pre_ndvi"].to_numpy(dtype=np.float32)
    delta_ndvi = enriched["delta_ndvi"].to_numpy(dtype=np.float32)
    enriched["rel_delta_ndvi"] = (delta_ndvi / np.clip(pre_ndvi, 0.1, 1.0)).astype(np.float32)
    return enriched


def _normalize_stack(
    stack: NDArray[np.floating],
    source: str | None = None,
) -> np.ndarray:
    """Normalize raw DN stacks to [0, 1] reflectance while preserving scaled stacks."""
    arr = np.asarray(stack, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    peak = float(np.max(finite)) if finite.size else 0.0
    if peak <= 10.0:
        return arr.astype(np.float32, copy=False)
    src = (source or "").strip().lower()
    if src.startswith("landsat"):
        calibrated = arr.astype(np.float64) * 0.0000275 - 0.2
        return np.clip(calibrated, 0.0, 1.0).astype(np.float32)
    return (arr / np.float32(10000.0)).astype(np.float32)


def compute_temporal_feature_maps(
    scene_stack: NDArray[np.floating],
    historical_stack: NDArray[np.floating],
    source: str | None = None,
    historical_source: str | None = None,
) -> dict[str, np.ndarray]:
    """Compute 2-D spatial maps for all bi-temporal v1/v2 features from 6-band stacks."""
    if scene_stack.shape != historical_stack.shape:
        raise ValueError("scene_stack and historical_stack must have identical shapes")
    if scene_stack.ndim != 3 or scene_stack.shape[0] < len(SENTINEL2_BANDS):
        raise ValueError(
            f"scene_stack and historical_stack must have shape (>=6, rows, cols); got {scene_stack.shape}"
        )

    hist_source = source if historical_source is None else historical_source
    cur = _normalize_stack(scene_stack, source=source)
    hist = _normalize_stack(historical_stack, source=hist_source)

    # Sentinel-2 band indices:
    # 0: B2 (blue), 1: B3 (green), 2: B4 (red), 3: B8 (nir), 4: B11 (swir1), 5: B12 (swir2)
    cur_ndvi = _safe_normalized_diff(cur[3], cur[2])
    hist_ndvi = _safe_normalized_diff(hist[3], hist[2])
    delta_ndvi = (cur_ndvi - hist_ndvi).astype(np.float32)

    cur_ndwi = _safe_normalized_diff(cur[1], cur[3])
    cur_ndmi = _safe_normalized_diff(cur[3], cur[4])
    hist_ndmi = _safe_normalized_diff(hist[3], hist[4])
    delta_ndmi = (cur_ndmi - hist_ndmi).astype(np.float32)

    cur_nbr = _safe_normalized_diff(cur[3], cur[5])
    hist_nbr = _safe_normalized_diff(hist[3], hist[5])
    delta_nbr = (cur_nbr - hist_nbr).astype(np.float32)

    cur_bsi = _safe_normalized_diff(cur[4] + cur[2], cur[3] + cur[0])
    hist_bsi = _safe_normalized_diff(hist[4] + hist[2], hist[3] + hist[0])
    delta_bsi = (cur_bsi - hist_bsi).astype(np.float32)

    rel_delta_ndvi = (delta_ndvi / np.clip(hist_ndvi, 0.1, 1.0)).astype(np.float32)

    return {
        "delta_ndvi": delta_ndvi,
        "delta_swir1": (cur[4] - hist[4]).astype(np.float32),
        "delta_swir2": (cur[5] - hist[5]).astype(np.float32),
        "delta_red": (cur[2] - hist[2]).astype(np.float32),
        "delta_nir": (cur[3] - hist[3]).astype(np.float32),
        "delta_ndmi": delta_ndmi,
        "ndvi": cur_ndvi,
        "ndwi": cur_ndwi,
        "ndmi": cur_ndmi,
        "pre_ndvi": hist_ndvi,
        "rel_delta_ndvi": rel_delta_ndvi,
        "nbr": cur_nbr,
        "delta_nbr": delta_nbr,
        "bsi": cur_bsi,
        "delta_bsi": delta_bsi,
        "B4": cur[2].astype(np.float32),
        "B8": cur[3].astype(np.float32),
        "B11": cur[4].astype(np.float32),
        "B12": cur[5].astype(np.float32),
    }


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
    *,
    include_v2: bool = False,
    source: str | None = None,
    historical_source: str | None = None,
) -> pd.DataFrame:
    """Build the bi-temporal change feature table expected by sentinel2-change-v1/v2 models."""
    feature_maps = compute_temporal_feature_maps(
        scene_stack,
        historical_stack,
        source=source,
        historical_source=historical_source,
    )
    columns = TEMPORAL_V2_FEATURE_COLUMNS if include_v2 else TEMPORAL_FEATURE_COLUMNS
    df = pd.DataFrame({col: feature_maps[col].reshape(-1) for col in columns})
    if qa_mask is not None:
        if qa_mask.shape != scene_stack.shape[1:]:
            raise ValueError(
                f"qa_mask shape {qa_mask.shape} does not match scene dimensions {scene_stack.shape[1:]}"
            )
        keep = ~qa_mask.reshape(-1)
        df = df.loc[keep].reset_index(drop=True)
    df = df.fillna(0.0)
    if include_v2:
        return validate_temporal_v2_features(df)
    return validate_temporal_features(df)


def raster_temporal_v2_features(
    scene_stack: NDArray[np.floating],
    historical_stack: NDArray[np.floating],
    qa_mask: NDArray[np.bool_] | None = None,
    *,
    source: str | None = None,
    historical_source: str | None = None,
) -> pd.DataFrame:
    """Build the 19-feature bi-temporal v2 table for sentinel2-change-v2 models."""
    return raster_temporal_features(
        scene_stack,
        historical_stack,
        qa_mask=qa_mask,
        include_v2=True,
        source=source,
        historical_source=historical_source,
    )


def detect_model_contract(
    model: object | None,
    columns: Iterable[str] | None = None,
) -> str:
    """Identify which feature contract a trained estimator or feature table expects."""
    if model is not None:
        contract_ver = (
            getattr(model, "feature_contract_version", None)
            or getattr(model, "contract_version", None)
        )
        if contract_ver in {
            FEATURE_CONTRACT_VERSION,
            TEMPORAL_FEATURE_CONTRACT_VERSION,
            TEMPORAL_V2_FEATURE_CONTRACT_VERSION,
        }:
            return str(contract_ver)

        feature_names = getattr(model, "feature_names_in_", None)
        if feature_names is not None:
            feature_set = set(feature_names)
            if set(TEMPORAL_V2_FEATURE_COLUMNS).issubset(feature_set):
                return TEMPORAL_V2_FEATURE_CONTRACT_VERSION
            if (
                "delta_ndvi" in feature_set
                or set(TEMPORAL_FEATURE_COLUMNS).issubset(feature_set)
                or len(feature_names) == 22
            ):
                return TEMPORAL_FEATURE_CONTRACT_VERSION

        n_features = getattr(model, "n_features_in_", None)
        if n_features == len(TEMPORAL_V2_FEATURE_COLUMNS):
            return TEMPORAL_V2_FEATURE_CONTRACT_VERSION
        if n_features == 22:
            return TEMPORAL_FEATURE_CONTRACT_VERSION

    if columns is not None:
        col_set = set(columns)
        if set(TEMPORAL_V2_FEATURE_COLUMNS).issubset(col_set):
            return TEMPORAL_V2_FEATURE_CONTRACT_VERSION
        if set(TEMPORAL_FEATURE_COLUMNS).issubset(col_set):
            return TEMPORAL_FEATURE_CONTRACT_VERSION

    return FEATURE_CONTRACT_VERSION


def validate_band_names(names: Iterable[str]) -> None:
    actual = list(names)
    if actual != SENTINEL2_BANDS:
        raise ValueError(
            f"Sentinel-2 bands must be ordered {SENTINEL2_BANDS}; got {actual}"
        )


def coerce_finite_float(value: object) -> float | None:
    """Coerce non-boolean numeric values to a finite Python float or None."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, np.number, str)):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def imerg_half_hourly_sum_to_mm(precip_rate_sum: object) -> float | None:
    """Convert summed IMERG 30-minute precipitation rates (mm/hr) to total mm."""
    parsed = coerce_finite_float(precip_rate_sum)
    if parsed is None:
        return None
    return float(max(0.0, parsed) * IMERG_HALF_HOURLY_HOURS)


def embedding_dict_to_vector(
    mapping: dict[str, object],
    bands: Iterable[str] = ALPHAEARTH_EMBEDDING_BANDS,
) -> np.ndarray | None:
    """Extract ordered finite 64-D AlphaEarth embedding vector from band dictionary."""
    if not isinstance(mapping, dict):
        return None
    vals: list[float] = []
    for band in bands:
        coerced = coerce_finite_float(mapping.get(band))
        if coerced is None:
            return None
        vals.append(coerced)
    if not vals:
        return None
    return np.asarray(vals, dtype=np.float64)


def compute_embedding_drift_score(
    baseline_embedding: object,
    current_embedding: object,
) -> float | None:
    """Compute supplementary AlphaEarth structural drift score (1.0 - dot_product)."""
    if isinstance(baseline_embedding, dict):
        base_vec = embedding_dict_to_vector(baseline_embedding)
    else:
        base_vec = np.asarray(baseline_embedding, dtype=np.float64) if baseline_embedding is not None else None
    if isinstance(current_embedding, dict):
        curr_vec = embedding_dict_to_vector(current_embedding)
    else:
        curr_vec = np.asarray(current_embedding, dtype=np.float64) if current_embedding is not None else None

    if base_vec is None or curr_vec is None:
        return None
    base_flat = base_vec.reshape(-1)
    curr_flat = curr_vec.reshape(-1)
    if base_flat.size == 0 or base_flat.shape != curr_flat.shape:
        return None
    if not (np.all(np.isfinite(base_flat)) and np.all(np.isfinite(curr_flat))):
        return None

    dot_product = float(np.dot(base_flat, curr_flat))
    if not np.isfinite(dot_product):
        return None
    drift = 1.0 - dot_product
    return float(max(0.0, min(2.0, drift)))
