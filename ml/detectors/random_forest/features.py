"""
Feature extraction pipeline for the TANAW Random Forest detector.

Provides spectral indices (NDVI, NDWI, Delta NDVI), GLCM spatial texture
metrics (variance, contrast) targeted at detecting unnatural logging edges,
and an end-to-end preprocessing pipeline that handles QA cloud/water masking,
NaN imputation, and formatting into a normalised pandas DataFrame ready for
scikit-learn RandomForestClassifier training.

Raster shape convention
-----------------------
All multi-band arrays are expected to follow the rasterio / numpy stack
layout: ``(bands, rows, cols)`` where each band is a 2-D floating-point
surface reflectance array.  QA bands are passed separately so the caller can
use Sentinel-2 SCL / QA60, Landsat QA_PIXEL, or any custom bitmask.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler


NDArrayF = NDArray[np.floating]

S2_BAND_DEFAULT = {
    "blue": 0,
    "green": 1,
    "red": 2,
    "nir": 3,
    "swir1": 4,
    "swir2": 5,
}

LANDSAT_BAND_DEFAULT = {
    "blue": 0,
    "green": 1,
    "red": 2,
    "nir": 3,
    "swir1": 4,
    "swir2": 5,
}


def _safe_divide(num: NDArrayF, den: NDArrayF, nodata: float = np.nan) -> NDArrayF:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(den == 0, nodata, num / den)
        out = np.where(~np.isfinite(out), nodata, out)
    return out.astype(np.float32, copy=False)


def _resolve_band_index(
    band_map: Dict[str, int], key: str, explicit: Optional[int]
) -> int:
    if explicit is not None:
        return int(explicit)
    if key not in band_map:
        raise KeyError(
            f"Band '{key}' not found in band map. Provide an explicit index "
            f"or update band_map keys to include '{key}'."
        )
    return band_map[key]


def compute_ndvi(
    stack: NDArrayF,
    band_map: Optional[Dict[str, int]] = None,
    red_idx: Optional[int] = None,
    nir_idx: Optional[int] = None,
    source: str = "sentinel-2",
) -> NDArrayF:
    band_map = dict(S2_BAND_DEFAULT if source.lower().startswith("sentinel") else LANDSAT_BAND_DEFAULT) if band_map is None else band_map
    red = _resolve_band_index(band_map, "red", red_idx)
    nir = _resolve_band_index(band_map, "nir", nir_idx)
    if stack.ndim != 3 or stack.shape[0] <= max(red, nir):
        raise ValueError(
            "stack must have shape (bands, rows, cols) with enough bands for "
            f"red={red} and nir={nir}; got shape {stack.shape}"
        )
    red_b = stack[red].astype(np.float32, copy=False)
    nir_b = stack[nir].astype(np.float32, copy=False)
    return _safe_divide(nir_b - red_b, nir_b + red_b)


def compute_ndwi(
    stack: NDArrayF,
    band_map: Optional[Dict[str, int]] = None,
    green_idx: Optional[int] = None,
    nir_idx: Optional[int] = None,
    swir_idx: Optional[int] = None,
    variant: str = "mcfeeters",
    source: str = "sentinel-2",
) -> NDArrayF:
    band_map = dict(S2_BAND_DEFAULT if source.lower().startswith("sentinel") else LANDSAT_BAND_DEFAULT) if band_map is None else band_map
    variant_l = variant.lower()
    if variant_l == "mcfeeters":
        a = _resolve_band_index(band_map, "green", green_idx)
        b = _resolve_band_index(band_map, "nir", nir_idx)
    elif variant_l in ("gao", "ndmi"):
        a = _resolve_band_index(band_map, "nir", nir_idx)
        b = _resolve_band_index(band_map, "swir1", swir_idx)
    else:
        raise ValueError("variant must be 'mcfeeters' or 'gao'/'ndmi'")
    if stack.ndim != 3 or stack.shape[0] <= max(a, b):
        raise ValueError(
            "stack must have shape (bands, rows, cols) with enough bands for "
            f"indices {a}, {b}; got shape {stack.shape}"
        )
    a_b = stack[a].astype(np.float32, copy=False)
    b_b = stack[b].astype(np.float32, copy=False)
    return _safe_divide(a_b - b_b, a_b + b_b)


def compute_delta_ndvi(
    current_ndvi: NDArrayF,
    historical_ndvi: NDArrayF,
) -> NDArrayF:
    if current_ndvi.shape != historical_ndvi.shape:
        raise ValueError(
            "current_ndvi and historical_ndvi must have identical shapes; "
            f"got {current_ndvi.shape} vs {historical_ndvi.shape}"
        )
    cur = current_ndvi.astype(np.float32, copy=False)
    hist = historical_ndvi.astype(np.float32, copy=False)
    delta = cur - hist
    delta = np.where(~np.isfinite(cur) | ~np.isfinite(hist), np.nan, delta)
    return delta.astype(np.float32, copy=False)


def _quantize(image: NDArrayF, levels: int, nodata_mask: NDArray) -> Tuple[NDArray[np.uint8], NDArray]:
    finite = np.isfinite(image)
    valid = finite & ~nodata_mask
    if not np.any(valid):
        return np.zeros(image.shape, dtype=np.uint8), valid
    vmin = float(np.nanmin(np.where(valid, image, np.nan)))
    vmax = float(np.nanmax(np.where(valid, image, np.nan)))
    if vmax - vmin < 1e-8:
        q = np.zeros(image.shape, dtype=np.uint8)
        return q, valid
    scaled = (image - vmin) / (vmax - vmin) * (levels - 1)
    scaled[~valid] = 0
    q = np.clip(scaled, 0, levels - 1).astype(np.uint8)
    return q, valid


def _glcm_for_direction(
    q: NDArray[np.uint8],
    valid: NDArray,
    dx: int,
    dy: int,
    levels: int,
) -> NDArray[np.float64]:
    rows, cols = q.shape
    y0 = max(0, -dy)
    y1 = rows - max(0, dy)
    x0 = max(0, -dx)
    x1 = cols - max(0, dx)
    ref_y = np.arange(y0, y1)
    ref_x = np.arange(x0, x1)
    ry, rx = np.meshgrid(ref_y, ref_x, indexing="ij")
    ny = ry + dy
    nx = rx + dx
    pair_valid = valid[ry, rx] & valid[ny, nx]
    if not np.any(pair_valid):
        return np.zeros((levels, levels), dtype=np.float64)
    i_vals = q[ry, rx][pair_valid].astype(np.int64)
    j_vals = q[ny, nx][pair_valid].astype(np.int64)
    glcm = np.zeros((levels, levels), dtype=np.float64)
    np.add.at(glcm, (i_vals, j_vals), 1.0)
    total = glcm.sum()
    if total > 0:
        glcm /= total
    return glcm


def compute_glcm_metrics(
    image: NDArrayF,
    window: int = 5,
    levels: int = 32,
    nodata_mask: Optional[NDArray] = None,
    directions: Optional[List[Tuple[int, int]]] = None,
) -> Dict[str, NDArrayF]:
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D; got shape {image.shape}")
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer >= 3")
    if directions is None:
        directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
    if nodata_mask is None:
        nodata_mask = ~np.isfinite(image)

    rows, cols = image.shape
    pad = window // 2
    variance_map = np.full((rows, cols), np.nan, dtype=np.float32)
    contrast_map = np.full((rows, cols), np.nan, dtype=np.float32)

    for y in range(pad, rows - pad):
        for x in range(pad, cols - pad):
            patch = image[y - pad : y + pad + 1, x - pad : x + pad + 1]
            patch_nodata = nodata_mask[y - pad : y + pad + 1, x - pad : x + pad + 1]
            q, valid = _quantize(patch, levels, patch_nodata)
            if not np.any(valid):
                continue
            glcm_accum = np.zeros((levels, levels), dtype=np.float64)
            for dx, dy in directions:
                glcm_accum += _glcm_for_direction(q, valid, dx, dy, levels)
            if len(directions) > 0:
                glcm_accum /= len(directions)
            total = glcm_accum.sum()
            if total <= 0:
                continue

            ii, jj = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
            ii_f = ii.astype(np.float64)
            jj_f = jj.astype(np.float64)

            mean_i = float(np.sum(ii_f * glcm_accum))
            mean_j = float(np.sum(jj_f * glcm_accum))
            mu = 0.5 * (mean_i + mean_j)
            var_i = float(np.sum((ii_f - mean_i) ** 2 * glcm_accum))
            var_j = float(np.sum((jj_f - mean_j) ** 2 * glcm_accum))
            variance_map[y, x] = np.float32(0.5 * (var_i + var_j))

            diff = np.abs(ii_f - jj_f)
            contrast_map[y, x] = np.float32(np.sum(diff ** 2 * glcm_accum))
            _ = mu

    return {"variance": variance_map, "contrast": contrast_map}


def build_texture_feature_stack(
    ndvi: NDArrayF,
    nodata_mask: Optional[NDArray] = None,
    window: int = 5,
    levels: int = 32,
) -> Dict[str, NDArrayF]:
    metrics = compute_glcm_metrics(
        ndvi, window=window, levels=levels, nodata_mask=nodata_mask
    )
    return metrics


def apply_qa_mask(
    stack: NDArrayF,
    qa_mask: NDArray,
) -> NDArrayF:
    if stack.ndim != 3:
        raise ValueError(f"stack must be (bands, rows, cols); got {stack.shape}")
    if qa_mask.ndim != 2:
        raise ValueError(f"qa_mask must be 2-D; got {qa_mask.shape}")
    if qa_mask.shape != stack.shape[1:]:
        raise ValueError(
            "qa_mask spatial shape must match stack; "
            f"got {qa_mask.shape} vs {stack.shape[1:]}"
        )
    masked = stack.astype(np.float32, copy=True)
    masked[:, qa_mask] = np.nan
    return masked


def impute_nan(
    arr: NDArrayF,
    strategy: str = "local_mean",
    window: int = 3,
    fill_value: float = 0.0,
) -> NDArrayF:
    if arr.ndim not in (2, 3):
        raise ValueError(f"arr must be 2-D or 3-D; got shape {arr.shape}")
    strategy_l = strategy.lower()

    def _impute_2d(a: NDArrayF) -> NDArrayF:
        out = a.astype(np.float32, copy=True)
        nan_mask = ~np.isfinite(out)
        if not np.any(nan_mask):
            return out
        if strategy_l == "global_mean":
            fill = float(np.nanmean(out)) if np.any(~nan_mask) else fill_value
            out[nan_mask] = np.float32(fill)
        elif strategy_l == "global_median":
            fill = float(np.nanmedian(out)) if np.any(~nan_mask) else fill_value
            out[nan_mask] = np.float32(fill)
        elif strategy_l == "constant":
            out[nan_mask] = np.float32(fill_value)
        elif strategy_l == "local_mean":
            pad = max(1, window // 2)
            rows, cols = out.shape
            for y, x in zip(*np.where(nan_mask)):
                y0 = max(0, y - pad)
                y1 = min(rows, y + pad + 1)
                x0 = max(0, x - pad)
                x1 = min(cols, x + pad + 1)
                window_vals = out[y0:y1, x0:x1]
                finite_win = window_vals[np.isfinite(window_vals)]
                if finite_win.size > 0:
                    out[y, x] = np.float32(finite_win.mean())
                else:
                    global_mean = (
                        float(np.nanmean(out)) if np.any(np.isfinite(out)) else fill_value
                    )
                    out[y, x] = np.float32(global_mean)
        else:
            raise ValueError(
                "strategy must be one of 'local_mean', 'global_mean', "
                "'global_median', 'constant'"
            )
        return out

    if arr.ndim == 2:
        return _impute_2d(arr)
    bands = [_impute_2d(arr[b]) for b in range(arr.shape[0])]
    return np.stack(bands, axis=0).astype(np.float32, copy=False)


def extract_all_indices(
    stack: NDArrayF,
    historical_stack: Optional[NDArrayF] = None,
    band_map: Optional[Dict[str, int]] = None,
    source: str = "sentinel-2",
) -> Dict[str, NDArrayF]:
    if stack.ndim != 3:
        raise ValueError(f"stack must be 3-D (bands, rows, cols); got {stack.shape}")
    ndvi = compute_ndvi(stack, band_map=band_map, source=source)
    ndwi_mcfeeters = compute_ndwi(
        stack, band_map=band_map, variant="mcfeeters", source=source
    )
    ndwi_gao = compute_ndwi(
        stack, band_map=band_map, variant="gao", source=source
    )
    features: Dict[str, NDArrayF] = {
        "ndvi": ndvi,
        "ndwi_mcfeeters": ndwi_mcfeeters,
        "ndwi_gao": ndwi_gao,
    }
    if historical_stack is not None:
        if historical_stack.shape != stack.shape:
            raise ValueError(
                "historical_stack must match stack shape; "
                f"got {historical_stack.shape} vs {stack.shape}"
            )
        hist_ndvi = compute_ndvi(
            historical_stack, band_map=band_map, source=source
        )
        features["historical_ndvi"] = hist_ndvi
        features["delta_ndvi"] = compute_delta_ndvi(ndvi, hist_ndvi)
    return features


def build_feature_names(
    raw_bands: Optional[List[str]] = None,
    include_texture: bool = True,
    include_delta: bool = True,
) -> List[str]:
    names: List[str] = []
    if raw_bands is not None:
        names.extend(list(raw_bands))
    names.extend(["ndvi", "ndwi_mcfeeters", "ndwi_gao"])
    if include_delta:
        names.extend(["historical_ndvi", "delta_ndvi"])
    if include_texture:
        names.extend(["texture_variance", "texture_contrast"])
    return names


def _flatten_spatial(arr: NDArrayF) -> NDArrayF:
    if arr.ndim == 2:
        return arr.reshape(-1)
    if arr.ndim == 3:
        return arr.reshape(arr.shape[0], -1)
    raise ValueError("Expected 2-D or 3-D array")


def raster_to_dataframe(
    stack: NDArrayF,
    qa_mask: Optional[NDArray] = None,
    historical_stack: Optional[NDArrayF] = None,
    band_map: Optional[Dict[str, int]] = None,
    band_names: Optional[List[str]] = None,
    source: str = "sentinel-2",
    impute_strategy: str = "local_mean",
    impute_window: int = 3,
    impute_fill: float = 0.0,
    include_texture: bool = True,
    texture_window: int = 5,
    texture_levels: int = 32,
    normalize: bool = True,
    scaler: Optional[StandardScaler] = None,
    drop_remaining_nan: bool = True,
    return_scaler: bool = False,
    row_coords: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, StandardScaler]]:
    if stack.ndim != 3:
        raise ValueError(f"stack must be (bands, rows, cols); got {stack.shape}")

    work_stack = stack.astype(np.float32, copy=True)
    if qa_mask is not None:
        work_stack = apply_qa_mask(work_stack, qa_mask)

    num_bands = work_stack.shape[0]
    if band_names is None:
        band_names = [f"band_{i}" for i in range(num_bands)]
    if len(band_names) != num_bands:
        raise ValueError(
            f"band_names length ({len(band_names)}) must equal bands ({num_bands})"
        )

    indices_now = extract_all_indices(
        work_stack,
        historical_stack=historical_stack,
        band_map=band_map,
        source=source,
    )

    texture_now: Dict[str, NDArrayF] = {}
    if include_texture:
        nodata_texture = ~np.isfinite(indices_now["ndvi"])
        texture_now = build_texture_feature_stack(
            indices_now["ndvi"],
            nodata_mask=nodata_texture,
            window=texture_window,
            levels=texture_levels,
        )

    all_maps: Dict[str, NDArrayF] = {}
    for i, name in enumerate(band_names):
        all_maps[name] = work_stack[i]
    for k, v in indices_now.items():
        all_maps[k] = v
    for k, v in texture_now.items():
        all_maps[f"texture_{k}"] = v

    ordered_keys = build_feature_names(
        raw_bands=band_names,
        include_texture=include_texture,
        include_delta=(historical_stack is not None),
    )
    ordered_keys = [k for k in ordered_keys if k in all_maps]

    rows, cols = work_stack.shape[1:]
    num_pixels = rows * cols
    flat_dict: Dict[str, NDArrayF] = {}
    for key in ordered_keys:
        map2d = all_maps[key]
        if map2d.shape != (rows, cols):
            raise ValueError(
                f"Feature map '{key}' has shape {map2d.shape}, expected ({rows}, {cols})"
            )
        imputed = impute_nan(
            map2d,
            strategy=impute_strategy,
            window=impute_window,
            fill_value=impute_fill,
        )
        flat_dict[key] = imputed.reshape(-1).astype(np.float32)

    df = pd.DataFrame(flat_dict, columns=ordered_keys)

    if row_coords:
        yy, xx = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        df["row"] = yy.reshape(-1).astype(np.int32)
        df["col"] = xx.reshape(-1).astype(np.int32)

    if qa_mask is not None:
        qa_flat = qa_mask.reshape(-1)
        keep_mask = ~qa_flat
        if row_coords:
            df = df.loc[keep_mask].reset_index(drop=True)
        else:
            df = df.loc[keep_mask].reset_index(drop=True)

    if drop_remaining_nan:
        df = df.dropna().reset_index(drop=True)

    fitted_scaler: Optional[StandardScaler] = scaler
    if normalize:
        feature_cols = [c for c in ordered_keys if c in df.columns]
        if fitted_scaler is None:
            fitted_scaler = StandardScaler()
            scaled = fitted_scaler.fit_transform(df[feature_cols])
        else:
            scaled = fitted_scaler.transform(df[feature_cols])
        df[feature_cols] = pd.DataFrame(
            scaled, columns=feature_cols, index=df.index, dtype=np.float32
        )

    for c in [k for k in ordered_keys if k in df.columns]:
        df[c] = df[c].astype(np.float32)

    if return_scaler and fitted_scaler is not None:
        return df, fitted_scaler
    return df


__all__ = [
    "compute_ndvi",
    "compute_ndwi",
    "compute_delta_ndvi",
    "compute_glcm_metrics",
    "build_texture_feature_stack",
    "apply_qa_mask",
    "impute_nan",
    "extract_all_indices",
    "raster_to_dataframe",
    "build_feature_names",
    "S2_BAND_DEFAULT",
    "LANDSAT_BAND_DEFAULT",
]
