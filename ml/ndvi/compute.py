"""NDVI wrappers that compose the primitives in detectors.random_forest.features.

Thin delegation layer required by cheatsheet §1 ML folder layout so ingestion
code can import ``from ndvi.compute import cloud_masked_ndvi`` without coupling
directly to the RF detector's feature module.

All output arrays are kept as ``np.float32`` per NFR-5 — callers must not widen
dtypes downstream.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

try:
    from ..detectors.random_forest.features import (
        apply_qa_mask,
        compute_delta_ndvi,
        compute_ndvi,
    )
except ImportError:
    from detectors.random_forest.features import (
        apply_qa_mask,
        compute_delta_ndvi,
        compute_ndvi,
    )

NDArrayF = NDArray[np.floating]


def ndvi_from_stack(
    stack: NDArrayF,
    band_map: Optional[Dict[str, int]] = None,
    source: str = "sentinel-2",
) -> NDArrayF:
    """
    Compute NDVI from a ``(bands, rows, cols)`` reflectance stack.

    Delegates to :func:`detectors.random_forest.features.compute_ndvi`
    which already implements zero-denominator safe-division and
    ``float32`` output.
    """
    return compute_ndvi(stack, band_map=band_map, source=source).astype(np.float32, copy=False)


def cloud_masked_ndvi(
    scene_stack: NDArrayF,
    qa_mask: NDArray[np.bool_],
    band_map: Optional[Dict[str, int]] = None,
    source: str = "sentinel-2",
) -> NDArrayF:
    """
    Apply a QA cloud/water/shadow mask to a scene, then compute NDVI.

    Masked pixels propagate to the NDVI result as ``NaN``.  The resulting
    raster can be fed directly into :func:`impute_nan` or
    :func:`raster_to_dataframe` from the features module.
    """
    masked = apply_qa_mask(scene_stack, qa_mask)
    return compute_ndvi(masked, band_map=band_map, source=source).astype(np.float32, copy=False)


def ndvi_timeseries_delta(
    scenes_list: List[NDArrayF],
    hist_idx: int = -1,
    band_map: Optional[Dict[str, int]] = None,
    source: str = "sentinel-2",
) -> List[NDArrayF]:
    """
    Given a list of ``(bands, rows, cols)`` reflectance stacks, compute the
    per-scene NDVI delta against the stack at ``hist_idx`` (default: the last
    entry = most recent historical baseline).

    Returns a list with the same length as ``scenes_list``.  The historical
    baseline slot itself is returned as a zero-array of matching shape so
    downstream code can zip input → output safely.

    All entries are ``float32``.
    """
    if not scenes_list:
        return []
    if not (-len(scenes_list) <= hist_idx < len(scenes_list)):
        raise IndexError(
            f"hist_idx {hist_idx} out of range for scene list of length "
            f"{len(scenes_list)}"
        )

    ndvis: List[NDArrayF] = [
        compute_ndvi(s, band_map=band_map, source=source).astype(np.float32, copy=False)
        for s in scenes_list
    ]
    baseline = ndvis[hist_idx]
    deltas: List[NDArrayF] = []
    for n in ndvis:
        if n.shape != baseline.shape:
            raise ValueError(
                "All scene NDVI outputs must share shape with the baseline; "
                f"got {n.shape} vs baseline {baseline.shape}"
            )
        if id(n) == id(baseline):
            deltas.append(np.zeros(n.shape, dtype=np.float32))
        else:
            deltas.append(compute_delta_ndvi(n, baseline).astype(np.float32, copy=False))
    return deltas
