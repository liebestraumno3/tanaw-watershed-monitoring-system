"""Rule-based deforestation detector skeleton (cheatsheet §1 ML layout).

Fast, threshold-first candidate generator that runs *before* the Random
Forest classifier: it flags pixel neighbourhoods where

* current NDVI drops below ``ndvi_threshold`` AND
* ΔNDVI (vs. a historical baseline) is below ``delta_threshold``

and then groups connected pixels above ``min_pixel_area`` into candidate
rectangular bounding boxes with per-box aggregate stats that match the
shape consumed by ``DegradationEvent`` (hectares, ndvi_delta, confidence
proxy, detector_layer = rule_based).

The detector deliberately avoids a dependency on ``scikit-image`` (per
project conventions — GLCM already uses pure NumPy in ``features.py``);
connected-component labelling here is a trivial 4-connectivity flood fill
implemented with a deque stack, which is enough for the candidate volume
we expect (< 1% of a typical 1024×1024 Angat tile after NDVI masking).
"""
from __future__ import annotations

from collections import deque
import math
from typing import Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

NDArrayF = NDArray[np.floating]


def _connected_components(
    mask: NDArray[np.bool_],
    min_pixel_area: int = 1,
) -> List[List[tuple[int, int]]]:
    """Return 4-connected pixel clusters meeting ``min_pixel_area``."""
    if not np.any(mask):
        return []
    try:
        from scipy.ndimage import find_objects, label as ndimage_label

        labeled, num_features = ndimage_label(mask)
        if num_features == 0:
            return []
        counts = np.bincount(labeled.ravel())
        slices = find_objects(labeled)
        components: List[List[tuple[int, int]]] = []
        for label_id in range(1, num_features + 1):
            if counts[label_id] < min_pixel_area:
                continue
            slc = slices[label_id - 1]
            if slc is None:
                continue
            r_off, c_off = slc[0].start, slc[1].start
            local_coords = np.argwhere(labeled[slc] == label_id)
            components.append(
                [(int(r_off + r), int(c_off + c)) for r, c in local_coords]
            )
        return components
    except ImportError:
        pass

    rows, cols = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components = []
    for r0 in range(rows):
        for c0 in range(cols):
            if not mask[r0, c0] or visited[r0, c0]:
                continue
            stack: deque[tuple[int, int]] = deque()
            stack.append((r0, c0))
            visited[r0, c0] = True
            cluster: List[tuple[int, int]] = []
            while stack:
                r, c = stack.popleft()
                cluster.append((r, c))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if (
                        0 <= nr < rows
                        and 0 <= nc < cols
                        and not visited[nr, nc]
                        and mask[nr, nc]
                    ):
                        visited[nr, nc] = True
                        stack.append((nr, nc))
            if len(cluster) >= min_pixel_area:
                components.append(cluster)
    return components


def detect(
    ndvi: NDArrayF,
    delta_ndvi: Optional[NDArrayF] = None,
    ndvi_threshold: float = 0.35,
    delta_threshold: float = -0.15,
    min_pixel_area: Optional[int] = None,
    pixel_size_m: float = 10.0,
) -> List[dict]:
    """
    Extract rectangular candidate deforestation patches from a 2-D NDVI map
    (and, optionally, its historical delta).

    Parameters
    ----------
    ndvi :
        Current-date NDVI raster with shape ``(rows, cols)``.  ``NaN``
        pixels (clouds / masked) are skipped automatically.
    delta_ndvi :
        Same-shape delta = current NDVI − historical NDVI.  If ``None``,
        only the ``ndvi_threshold`` rule is used.
    ndvi_threshold :
        Pixels with NDVI strictly below this value are candidate pixels.
    delta_threshold :
        Pixels with ΔNDVI strictly below this value are candidate pixels.
    min_pixel_area :
        Clusters smaller than this (in pixel count) are dropped as
        likely noise / shadows.
    pixel_size_m :
        Ground-projected pixel edge length in metres.  Sentinel-2 uses
        10 m; the default matches the project's primary data source.

    Returns
    -------
    list[dict]
        Each candidate dict has shape-compatible keys with
        ``DegradationEvent`` so backend callers can map directly:

        * ``bbox_row_col`` — ``(r0, c0, r1, c1)`` inclusive bounding box
        * ``ndvi_mean`` — mean NDVI inside the patch (``float32``)
        * ``delta_ndvi_mean`` — mean ΔNDVI, or ``0.0`` if no delta given
        * ``pixel_count`` — number of flagged pixels
        * ``hectares_estimate`` — ``pixel_count * (pixel_size_m ** 2) / 10_000``
        * ``confidence_score`` — 0.0–1.0 proxy from fraction of pixels that
          crossed *both* the NDVI and delta thresholds, if delta supplied
        * ``detector_layer`` — always ``"rule_based"`` (string, matches the
          ``DetectorLayer.RULE_BASED`` enum value in the backend)
    """
    if ndvi.ndim != 2:
        raise ValueError(f"ndvi must be 2-D; got shape {ndvi.shape}")
    if delta_ndvi is not None and delta_ndvi.shape != ndvi.shape:
        raise ValueError(
            f"delta_ndvi shape {delta_ndvi.shape} must match ndvi {ndvi.shape}"
        )
    if pixel_size_m <= 0:
        raise ValueError(f"pixel_size_m must be positive; got {pixel_size_m}")

    if min_pixel_area is None:
        effective_min_pixel_area = max(1, math.ceil(2000.0 / (pixel_size_m ** 2)))
    else:
        if min_pixel_area < 1:
            raise ValueError(f"min_pixel_area must be >= 1; got {min_pixel_area}")
        effective_min_pixel_area = int(min_pixel_area)

    valid = np.isfinite(ndvi)
    low_ndvi = valid & (ndvi < ndvi_threshold)

    if delta_ndvi is not None:
        delta_valid = valid & np.isfinite(delta_ndvi)
        low_delta = delta_valid & (delta_ndvi < delta_threshold)
        combined = low_ndvi & low_delta
        # still count pixels that crossed only one rule as weak signals,
        # but require *either* rule to have fired
        # Historical comparisons require both signals, excluding stable
        # water, soil, and naturally low-NDVI areas from alerts.
        flag_mask = low_ndvi & low_delta
    else:
        low_delta = np.zeros_like(low_ndvi, dtype=bool)
        combined = low_ndvi
        flag_mask = low_ndvi

    components = _connected_components(flag_mask, min_pixel_area=effective_min_pixel_area)
    ndvi_f = ndvi.astype(np.float32, copy=False)
    delta_f = delta_ndvi.astype(np.float32, copy=False) if delta_ndvi is not None else None

    results: List[dict] = []
    for cluster in components:
        if len(cluster) < effective_min_pixel_area:
            continue
        rs = [p[0] for p in cluster]
        cs = [p[1] for p in cluster]
        r0, r1 = min(rs), max(rs)
        c0, c1 = min(cs), max(cs)

        # aggregate values over actual flagged pixels in the cluster
        # (not the entire axis-aligned bbox) to avoid diluting stats
        # with adjacent healthy pixels.
        arr_ndvi = np.array([ndvi_f[r, c] for r, c in cluster], dtype=np.float32)
        ndvi_mean = float(np.mean(arr_ndvi))

        if delta_f is not None:
            arr_delta = np.array([delta_f[r, c] for r, c in cluster], dtype=np.float32)
            delta_mean = float(np.mean(arr_delta))
            both = sum(
                1
                for r, c in cluster
                if combined[r, c]
            )
            confidence = float(both) / float(len(cluster))
            # blend with the delta magnitude — a big NDVI drop should
            # always appear high-confidence even if some pixels in the
            # cluster lacked a historical reading.
            magnitude_bonus = np.clip(-delta_mean * 3.0, 0.0, 0.3)
            confidence_score = float(np.clip(confidence + magnitude_bonus, 0.0, 1.0))
        else:
            delta_mean = 0.0
            # Pure-threshold confidence — lower, because there's no
            # historical signal to back it up.
            fraction_low = float(np.mean(arr_ndvi < ndvi_threshold))
            confidence_score = float(np.clip(0.5 * fraction_low, 0.0, 1.0))

        pixel_count = len(cluster)
        hectares_estimate = pixel_count * (pixel_size_m ** 2) / 10_000.0

        results.append({
            "bbox_row_col": (int(r0), int(c0), int(r1), int(c1)),
            "pixel_coords": [(int(r), int(c)) for r, c in cluster],
            "ndvi_mean": float(np.float32(ndvi_mean)),
            "delta_ndvi_mean": float(np.float32(delta_mean)),
            "pixel_count": int(pixel_count),
            "hectares_estimate": float(np.float32(hectares_estimate)),
            "confidence_score": float(np.float32(confidence_score)),
            "detector_layer": "rule_based",
        })

    return results
