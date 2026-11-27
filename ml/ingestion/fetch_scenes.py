"""Sentinel-2 first, Landsat fallback scene selection for Angat Watershed."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import inspect
import json
import logging
from http.client import HTTPException
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from typing import Any, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from feature_contract import (
    ALPHAEARTH_EMBEDDING_BANDS,
    coerce_finite_float,
    compute_embedding_drift_score,
    imerg_half_hourly_sum_to_mm,
)
from ingestion.angat_watershed import ANGAT_BOUNDS, ANGAT_WATERSHED_COORDINATES
from ingestion.gee_auth import initialize_earth_engine

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SceneQuery:
    date_start: str
    date_end: str
    cloud_pct: float = 20.0
    source: str = "sentinel-2"


COLLECTIONS = {
    "sentinel-2": "COPERNICUS/S2_SR_HARMONIZED",
    "landsat": "LANDSAT/LC08/C02/T1_L2",
}

LANDSAT_COLLECTIONS = (
    "LANDSAT/LC08/C02/T1_L2",
    "LANDSAT/LC09/C02/T1_L2",
)

JRC_GLOBAL_SURFACE_WATER_IMAGE = "JRC/GSW1_4/GlobalSurfaceWater"
DEFAULT_JRC_WATER_MASK_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "raw" / "angat_jrc_max_extent.tif"
)
COPERNICUS_DEM_COLLECTION = "COPERNICUS/DEM/GLO30_2024_1"
IMERG_PRECIPITATION_COLLECTION = "NASA/GPM_L3/IMERG_V07"
FIRMS_COLLECTION = "FIRMS"
ALPHAEARTH_EMBEDDING_COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
S1_GRD_COLLECTION = "COPERNICUS/S1_GRD"
SAR_DISTURBANCE_VH_DELTA_DB_THRESHOLD = -1.5
CLOUD_ESCALATION_THRESHOLDS = (50.0, 80.0)
FIRMS_BUFFER_METERS = 250.0
COMPOUND_SIGNALS_SIDECAR_SUFFIX = ".compound-signals.json"
DEFAULT_DEM_CACHE_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "raw" / "angat_copernicus_dem.tif"
)
LOW_USABLE_COVERAGE_THRESHOLD_PCT = 25.0

BANDS = {
    "sentinel-2": ["B2", "B3", "B4", "B8", "B11", "B12", "SCL"],
    "landsat": ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "QA_PIXEL"],
}

# Landsat C2 L2 QA_PIXEL bits: Fill (0), Dilated Cloud (1), Cirrus (2),
# Cloud (3), Cloud Shadow (4), Snow (5).
_LANDSAT_INVALID_QA_BITS = (
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
)

_TRANSIENT_GEE_ERROR_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "too many requests",
    "rate limit",
    "quota",
    "timed out",
    "timeout",
    "backend error",
    "internal error",
    "temporarily unavailable",
    "connection",
)


def _collection(ee: Any, query: SceneQuery) -> Any:
    source = query.source.lower()
    if source not in COLLECTIONS:
        raise ValueError(f"Unsupported source: {query.source}; use sentinel-2 or landsat")
    collection = ee.ImageCollection(COLLECTIONS[source])
    if source == "landsat" and hasattr(collection, "merge"):
        collection = collection.merge(ee.ImageCollection(LANDSAT_COLLECTIONS[1]))
    collection = (
        collection
        .filterBounds(ee.Geometry.Rectangle(list(ANGAT_BOUNDS)))
        .filterDate(query.date_start, query.date_end)
    )
    cloud_field = "CLOUDY_PIXEL_PERCENTAGE" if source == "sentinel-2" else "CLOUD_COVER"
    return collection.filter(ee.Filter.lt(cloud_field, query.cloud_pct))


def compute_usable_coverage_pct(
    usable_mask: Any,
    region_mask: Any | None = None,
) -> float:
    """Compute percentage (0.0..100.0) of usable pixels inside ``region_mask`` or the full grid."""
    import numpy as np

    usable = np.asarray(usable_mask, dtype=bool)
    if usable.size == 0:
        return 0.0
    if region_mask is not None:
        region = np.asarray(region_mask, dtype=bool)
        if region.shape != usable.shape:
            raise ValueError(
                f"region_mask shape {region.shape} must match usable_mask shape {usable.shape}"
            )
        if np.any(region):
            pct = float(np.mean(usable[region]) * 100.0)
            return min(100.0, max(0.0, round(pct, 2)))
    pct = float(np.mean(usable) * 100.0)
    return min(100.0, max(0.0, round(pct, 2)))


def recommended_scale_m(source: str) -> int:
    """Return recommended export resolution in meters (10 m Sentinel-2, 30 m Landsat)."""
    return 30 if (source or "").strip().lower() == "landsat" else 10


def _cloud_escalation_ladder(
    requested_cloud_pct: float,
    *,
    allow_cloud_escalation: bool = True,
) -> list[float]:
    req = float(requested_cloud_pct)
    if not allow_cloud_escalation:
        return [req]
    return sorted({float(c) for c in (req, *CLOUD_ESCALATION_THRESHOLDS) if float(c) >= req})


def build_acquisition_metadata(
    requested_source: str,
    selected_source: str,
    count: int,
    *,
    composite_used: bool,
    effective_cloud_pct: float | None = None,
    requested_cloud_pct: float | None = None,
) -> dict[str, Any]:
    """Summarize imagery quality, composite eligibility, and fallback warnings."""
    req = requested_source.lower()
    sel = selected_source.lower()
    is_landsat = sel == "landsat"
    is_single_scene = not composite_used

    fallback_reasons: list[str] = []
    quality_warnings: list[str] = []

    if is_landsat:
        fallback_reasons.append("landsat_fallback")
        if is_single_scene:
            fallback_reasons.append("single_scene_fallback")
            imagery_mode = "landsat_single_scene_fallback"
        else:
            imagery_mode = "landsat_median_composite"

        if req == "sentinel-2":
            mode_label = (
                "median composite" if composite_used else "single-scene (.first())"
            )
            quality_warnings.append(
                f"Landsat-8/9 fallback {mode_label} imagery used "
                "(LANDSAT/LC08/C02/T1_L2 + LANDSAT/LC09/C02/T1_L2, 30 m): "
                "Sentinel-2 had 0 matching scenes; RF scores are not natively calibrated for Landsat."
            )
        else:
            mode_label = "median composite" if composite_used else "single-scene"
            quality_warnings.append(
                f"Landsat-8/9 {mode_label} imagery used "
                "(LANDSAT/LC08/C02/T1_L2 + LANDSAT/LC09/C02/T1_L2, 30 m): "
                "RF scores are calibrated on Sentinel-2 composites."
            )
    elif is_single_scene:
        fallback_reasons.append("single_scene_fallback")
        quality_warnings.append(
            f"Single-scene Sentinel-2 fallback used (count={count}): imagery comes from a "
            "single .first() acquisition rather than a multi-scene cloud-masked median composite."
        )
        imagery_mode = "sentinel2_single_scene_fallback"
    else:
        imagery_mode = "sentinel2_median_composite"

    cloud_threshold_escalated = (
        effective_cloud_pct is not None
        and requested_cloud_pct is not None
        and float(effective_cloud_pct) > float(requested_cloud_pct)
        and int(count) > 0
    )
    if cloud_threshold_escalated:
        quality_warnings.append(
            f"Monsoon cloud threshold escalated from {float(requested_cloud_pct):.0f}% "
            f"to {float(effective_cloud_pct):.0f}% for cloud-masked median compositing "
            "(residual cloud-shadow gaps possible)."
        )

    metadata: dict[str, Any] = {
        "requested_source": req,
        "selected_source": sel,
        "collection_id": COLLECTIONS[sel],
        "scene_count": int(count),
        "composite_used": bool(composite_used),
        "imagery_mode": imagery_mode,
        "fallback_used": bool(is_landsat or is_single_scene),
        "fallback_reasons": fallback_reasons,
        "quality_warnings": quality_warnings,
        "cloud_threshold_escalated": cloud_threshold_escalated,
    }
    if effective_cloud_pct is not None:
        metadata["effective_cloud_pct"] = float(effective_cloud_pct)
    if requested_cloud_pct is not None:
        metadata["requested_cloud_pct"] = float(requested_cloud_pct)
    return metadata


def query_scenes(
    query: SceneQuery,
    ee_module: Any | None = None,
    *,
    allow_cloud_escalation: bool = True,
) -> dict:
    """Return metadata for the best available source, preferring Sentinel-2.

    The function intentionally returns metadata rather than downloading pixels;
    callers can use ``image.getDownloadURL`` after reviewing the selected scene.
    """
    ee = ee_module or initialize_earth_engine()
    _, selected_query, count = _resolve_collection(
        ee,
        query,
        allow_cloud_escalation=allow_cloud_escalation,
    )
    selected_source = selected_query.source.lower()
    composite_eligible = count > 1
    acq = build_acquisition_metadata(
        query.source,
        selected_source,
        count,
        composite_used=composite_eligible,
        effective_cloud_pct=selected_query.cloud_pct,
        requested_cloud_pct=query.cloud_pct,
    )
    return {
        "status": "ok",
        "source": selected_source,
        "collection_id": COLLECTIONS[selected_source],
        "count": count,
        "date_start": query.date_start,
        "date_end": query.date_end,
        "cloud_pct": query.cloud_pct,
        "effective_cloud_pct": selected_query.cloud_pct,
        "cloud_threshold_escalated": acq["cloud_threshold_escalated"],
        "bounds": ANGAT_BOUNDS,
        "composite_eligible": composite_eligible,
        "fallback_used": acq["fallback_used"],
        "imagery_mode": acq["imagery_mode"],
        "quality_warnings": acq["quality_warnings"],
    }


def _resolve_collection(
    ee: Any,
    query: SceneQuery,
    *,
    allow_cloud_escalation: bool = True,
) -> tuple[Any, SceneQuery, int]:
    req_source = query.source.lower()
    ladder = _cloud_escalation_ladder(
        query.cloud_pct,
        allow_cloud_escalation=allow_cloud_escalation,
    )
    sources_to_try = ("sentinel-2", "landsat") if req_source == "sentinel-2" else (req_source,)
    last_collection = None
    for candidate_source in sources_to_try:
        for cloud_thresh in ladder:
            candidate_query = (
                query
                if candidate_source == req_source and cloud_thresh == float(query.cloud_pct)
                else SceneQuery(
                    query.date_start,
                    query.date_end,
                    cloud_thresh,
                    candidate_source,
                )
            )
            collection = _collection(ee, candidate_query)
            count = int(collection.size().getInfo())
            last_collection = collection
            if count > 0:
                return collection, candidate_query, count

    fallback_source = "landsat" if req_source == "sentinel-2" else req_source
    return (
        last_collection,
        SceneQuery(query.date_start, query.date_end, query.cloud_pct, fallback_source),
        0,
    )


def _mask_s2_invalid(image: Any) -> Any:
    scl = image.select("SCL")
    invalid = [0, 1, 2, 3, 6, 7, 8, 9, 10, 11]
    return image.updateMask(scl.remap(invalid, [0] * len(invalid), 1))


def _mask_landsat_invalid(image: Any) -> Any:
    qa = image.select("QA_PIXEL")
    return image.updateMask(qa.bitwiseAnd(_LANDSAT_INVALID_QA_BITS).eq(0))


def _calibrate_spectral(image: Any, source: str) -> Any:
    """Scale raw GEE digital numbers to [0, 1] surface reflectance when supported."""
    source_lower = source.lower()
    if source_lower == "sentinel-2":
        if hasattr(image, "divide") and hasattr(image, "clamp"):
            return image.divide(10000.0).clamp(0.0, 1.0)
        return image
    if (
        hasattr(image, "multiply")
        and hasattr(image, "add")
        and hasattr(image, "clamp")
    ):
        return image.multiply(0.0000275).add(-0.2).clamp(0.0, 1.0)
    return image


def _calibrate_image(image: Any, source: str, *, include_qa: bool) -> Any:
    """Select and radiometrically calibrate spectral bands, preserving QA unscaled."""
    source_lower = source.lower()
    spectral_bands = BANDS[source_lower][:6]
    selected_bands = BANDS[source_lower] if include_qa else spectral_bands
    can_calibrate = (
        hasattr(image, "divide") and hasattr(image, "clamp")
        if source_lower == "sentinel-2"
        else hasattr(image, "multiply")
        and hasattr(image, "add")
        and hasattr(image, "clamp")
    )
    if not can_calibrate or (include_qa and not hasattr(image, "addBands")):
        return image.select(selected_bands)
    spectral = _calibrate_spectral(image.select(spectral_bands), source_lower)
    if hasattr(spectral, "toFloat"):
        spectral = spectral.toFloat()
    if not include_qa:
        return spectral
    qa = image.select(BANDS[source_lower][6])
    if hasattr(qa, "toFloat"):
        qa = qa.toFloat()
    return spectral.addBands(qa)


def _open_url(url: str, timeout: float) -> Any:
    """Invoke urlopen while remaining compatible with 1-arg test lambdas."""
    try:
        params = inspect.signature(urlopen).parameters
    except (TypeError, ValueError):
        params = None
    if (
        params is None
        or "timeout" in params
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    ):
        return urlopen(url, timeout=timeout)
    return urlopen(url)


def _is_transient_download_error(exc: Exception) -> bool:
    if isinstance(exc, HTTPError):
        return exc.code == 429 or 500 <= exc.code < 600
    if isinstance(exc, (URLError, TimeoutError, ConnectionError, HTTPException)):
        return True
    if type(exc).__name__ == "EEException":
        msg = str(exc).lower()
        return any(marker in msg for marker in _TRANSIENT_GEE_ERROR_MARKERS)
    return False


def _download_region_with_retries(
    image: Any,
    params: dict[str, Any],
    destination: Path,
    *,
    timeout: float,
    max_retries: int,
) -> None:
    for attempt in range(max_retries + 1):
        try:
            url = image.getDownloadURL(params)
            with _open_url(url, timeout) as response:
                payload = response.read()
            destination.write_bytes(payload)
            return
        except Exception as exc:
            if not _is_transient_download_error(exc) or attempt >= max_retries:
                raise
            delay = float(2**attempt)
            logger.warning(
                "Transient download error (attempt %d/%d): %s; retrying in %.1fs",
                attempt + 1,
                max_retries + 1,
                exc,
                delay,
            )
            time.sleep(delay)


def _download_image(
    image: Any,
    output_path: str | Path,
    *,
    scale_m: int = 10,
    tile_count: int = 1,
    timeout: float = 120.0,
    max_retries: int = 3,
) -> Path:
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if tile_count == 1:
        _download_region_with_retries(
            image,
            {
                "region": list(ANGAT_BOUNDS),
                "scale": scale_m,
                "format": "GEO_TIFF",
                "filePerBand": False,
            },
            destination,
            timeout=timeout,
            max_retries=max_retries,
        )
        return destination

    import rasterio
    from rasterio.merge import merge

    west, south, east, north = ANGAT_BOUNDS
    lon_step = (east - west) / tile_count
    lat_step = (north - south) / tile_count
    with TemporaryDirectory() as temporary_dir:
        tile_paths = []
        for row in range(tile_count):
            for col in range(tile_count):
                region = [
                    west + col * lon_step,
                    south + row * lat_step,
                    west + (col + 1) * lon_step,
                    south + (row + 1) * lat_step,
                ]
                tile_path = Path(temporary_dir) / f"tile-{row}-{col}.tif"
                _download_region_with_retries(
                    image,
                    {
                        "region": region,
                        "scale": scale_m,
                        "format": "GEO_TIFF",
                        "filePerBand": False,
                    },
                    tile_path,
                    timeout=timeout,
                    max_retries=max_retries,
                )
                tile_paths.append(tile_path)

        datasets = [rasterio.open(path) for path in tile_paths]
        try:
            mosaic, transform = merge(datasets)
            profile = datasets[0].profile.copy()
            profile.update(
                height=mosaic.shape[1],
                width=mosaic.shape[2],
                transform=transform,
            )
            with rasterio.open(destination, "w", **profile) as output:
                output.write(mosaic)
        finally:
            for dataset in datasets:
                dataset.close()
    return destination


def download_first_scene(
    query: SceneQuery,
    output_path: str | Path,
    scale_m: int = 10,
    include_qa: bool = True,
    tile_count: int = 1,
    ee_module: Any | None = None,
    *,
    timeout: float = 120.0,
    max_retries: int = 3,
) -> Path:
    """Download the least-cloudy matching image as a GeoTIFF/ZIP payload.

    Earth Engine credentials are required. The output format is determined by
    the selected ``filePerBand`` setting and should be recorded in the scene
    manifest for later NDVI processing. Sentinel-2 defaults to 10 m so the
    native-resolution B2/B3/B4/B8 bands retain their spatial detail; its 20 m
    bands and SCL mask are resampled onto that 10 m output grid. Large
    requests can be split into a square tile grid with ``tile_count``.
    """
    if tile_count < 1:
        raise ValueError("tile_count must be at least 1")
    ee = ee_module or initialize_earth_engine()
    collection, selected_query, count = _resolve_collection(ee, query)
    collection = collection.sort(
        "CLOUDY_PIXEL_PERCENTAGE"
        if selected_query.source.lower() == "sentinel-2"
        else "CLOUD_COVER"
    )
    image = collection.first()
    if count == 0 or image is None:
        raise RuntimeError("No matching satellite scene found")
    image = _calibrate_image(
        image,
        selected_query.source,
        include_qa=include_qa,
    )
    return _download_image(
        image,
        output_path,
        scale_m=scale_m,
        tile_count=tile_count,
        timeout=timeout,
        max_retries=max_retries,
    )


def download_composite_scene_with_metadata(
    query: SceneQuery,
    output_path: str | Path,
    scale_m: int = 10,
    include_qa: bool = True,
    tile_count: int = 1,
    ee_module: Any | None = None,
    *,
    timeout: float = 120.0,
    max_retries: int = 3,
    allow_cloud_escalation: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Download a cloud-masked median composite (or fallback) and return quality metadata."""
    if tile_count < 1:
        raise ValueError("tile_count must be at least 1")
    ee = ee_module or initialize_earth_engine()
    collection, selected_query, count = _resolve_collection(
        ee,
        query,
        allow_cloud_escalation=allow_cloud_escalation,
    )
    if count == 0:
        raise RuntimeError("No matching satellite scene found")

    source_lower = selected_query.source.lower()
    if (
        count > 1
        and hasattr(collection, "map")
        and hasattr(collection, "median")
        and hasattr(ee, "Image")
    ):
        spectral_bands = BANDS[source_lower][:6]
        mask_fn = _mask_s2_invalid if source_lower == "sentinel-2" else _mask_landsat_invalid
        masked_median = collection.map(mask_fn).median().select(spectral_bands)
        calibrated_median = _calibrate_spectral(masked_median, source_lower)
        if include_qa:
            qa_band = BANDS[source_lower][6]
            ref_band = spectral_bands[2]  # B4 or SR_B4 (Red)
            valid_qa_value = 4 if source_lower == "sentinel-2" else 0
            invalid_qa_value = 0 if source_lower == "sentinel-2" else 1
            valid_qa = (
                ee.Image(valid_qa_value)
                .updateMask(masked_median.select(ref_band).mask())
                .unmask(invalid_qa_value)
                .rename(qa_band)
                .toFloat()
            )
            image = calibrated_median.unmask(0).toFloat().addBands(valid_qa)
        else:
            image = calibrated_median.unmask(0).toFloat()
        dest = _download_image(
            image,
            output_path,
            scale_m=scale_m,
            tile_count=tile_count,
            timeout=timeout,
            max_retries=max_retries,
        )
        metadata = build_acquisition_metadata(
            query.source,
            source_lower,
            count,
            composite_used=True,
            effective_cloud_pct=selected_query.cloud_pct,
            requested_cloud_pct=query.cloud_pct,
        )
        return dest, metadata

    collection = collection.sort(
        "CLOUDY_PIXEL_PERCENTAGE" if source_lower == "sentinel-2" else "CLOUD_COVER"
    )
    image = collection.first()
    if image is None:
        raise RuntimeError("No matching satellite scene found")
    calibrated_first = _calibrate_image(
        image,
        source_lower,
        include_qa=include_qa,
    )
    dest = _download_image(
        calibrated_first,
        output_path,
        scale_m=scale_m,
        tile_count=tile_count,
        timeout=timeout,
        max_retries=max_retries,
    )
    metadata = build_acquisition_metadata(
        query.source,
        source_lower,
        count,
        composite_used=False,
        effective_cloud_pct=selected_query.cloud_pct,
        requested_cloud_pct=query.cloud_pct,
    )
    return dest, metadata


def download_composite_scene(
    query: SceneQuery,
    output_path: str | Path,
    scale_m: int = 10,
    include_qa: bool = True,
    tile_count: int = 1,
    ee_module: Any | None = None,
    *,
    timeout: float = 120.0,
    max_retries: int = 3,
) -> Path:
    """Download a cloud-masked median composite matching training features.

    Falls back to the least-cloudy single scene if only one image matches
    or if the collection object lacks ``map``/``median``.
    """
    dest, _ = download_composite_scene_with_metadata(
        query,
        output_path,
        scale_m=scale_m,
        include_qa=include_qa,
        tile_count=tile_count,
        ee_module=ee_module,
        timeout=timeout,
        max_retries=max_retries,
    )
    return dest


def fetch_jrc_max_extent_mask(
    output_path: str | Path | None = None,
    *,
    scale_m: int = 10,
    buffer_m: float = 0.0,
    tile_count: int = 1,
    ee_module: Any | None = None,
    force_refresh: bool = False,
    timeout: float = 120.0,
    max_retries: int = 3,
) -> Path:
    """Download or reuse the JRC Global Surface Water ``max_extent`` mask.

    Uses ``JRC/GSW1_4/GlobalSurfaceWater`` band ``max_extent`` over
    ``ANGAT_BOUNDS`` and optionally dilates water pixels server-side via
    ``.focalMax(buffer_m, "circle", "meters")``. Reuses an existing mask at
    ``output_path`` or the default cache under ``ml/data/raw/`` when offline
    or previously downloaded.
    """
    if tile_count < 1:
        raise ValueError("tile_count must be at least 1")
    if scale_m <= 0:
        raise ValueError("scale_m must be positive")
    if buffer_m < 0:
        raise ValueError("buffer_m must be non-negative")

    dest = Path(output_path) if output_path is not None else DEFAULT_JRC_WATER_MASK_PATH
    if not force_refresh and dest.is_file() and dest.stat().st_size > 0:
        return dest

    if (
        not force_refresh
        and ee_module is None
        and buffer_m == 0.0
        and dest != DEFAULT_JRC_WATER_MASK_PATH
        and DEFAULT_JRC_WATER_MASK_PATH.is_file()
        and DEFAULT_JRC_WATER_MASK_PATH.stat().st_size > 0
    ):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DEFAULT_JRC_WATER_MASK_PATH, dest)
        return dest

    try:
        ee = ee_module or initialize_earth_engine()
        jrc_image = ee.Image(JRC_GLOBAL_SURFACE_WATER_IMAGE).select("max_extent")
        if hasattr(jrc_image, "unmask"):
            jrc_image = jrc_image.unmask(0)
        if hasattr(jrc_image, "gt"):
            jrc_image = jrc_image.gt(0)
        if buffer_m > 0 and hasattr(jrc_image, "focalMax"):
            jrc_image = jrc_image.focalMax(buffer_m, "circle", "meters")
        if hasattr(jrc_image, "toUint8"):
            jrc_image = jrc_image.toUint8()
        elif hasattr(jrc_image, "toByte"):
            jrc_image = jrc_image.toByte()

        return _download_image(
            jrc_image,
            dest,
            scale_m=scale_m,
            tile_count=tile_count,
            timeout=timeout,
            max_retries=max_retries,
        )
    except Exception:
        if (
            not force_refresh
            and ee_module is None
            and dest != DEFAULT_JRC_WATER_MASK_PATH
            and DEFAULT_JRC_WATER_MASK_PATH.is_file()
            and DEFAULT_JRC_WATER_MASK_PATH.stat().st_size > 0
        ):
            logger.warning(
                "GEE JRC download unavailable; reusing cached water mask at %s",
                DEFAULT_JRC_WATER_MASK_PATH,
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(DEFAULT_JRC_WATER_MASK_PATH, dest)
            return dest
        raise


def compound_signals_sidecar_path(raster_path: str | Path) -> Path:
    """Return canonical JSON cache sidecar path for scene compound signals."""
    return Path(f"{raster_path}{COMPOUND_SIGNALS_SIDECAR_SUFFIX}")


def _read_json_sidecar(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    sidecar = Path(path)
    if not sidecar.is_file():
        return None
    try:
        loaded = json.loads(sidecar.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Failed to read compound signals cache %s: %s", sidecar, exc)
        return None


def _write_json_sidecar(path: str | Path | None, payload: dict[str, Any]) -> Path | None:
    if path is None:
        return None
    sidecar = Path(path)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = sidecar.with_name(f"{sidecar.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, sidecar)
    return sidecar


def _parse_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raw = str(value).strip()
    if len(raw) >= 10:
        return date.fromisoformat(raw[:10])
    return date.fromisoformat(raw)


def _shapely_from_any(geometry: Any):
    from shapely import wkt as shapely_wkt
    from shapely.geometry import shape

    if geometry is None:
        return None
    if isinstance(geometry, str):
        geom = shapely_wkt.loads(geometry)
    elif isinstance(geometry, dict):
        geom = shape(geometry)
    elif hasattr(geometry, "__geo_interface__"):
        return geometry
    else:
        return None
    return geom


def _geometry_to_ee(ee: Any, geometry: Any) -> Any:
    """Convert WKT, Shapely, or GeoJSON geometry into an Earth Engine Geometry."""
    if geometry is None:
        return ee.Geometry.Polygon([[[lon, lat] for lon, lat in ANGAT_WATERSHED_COORDINATES]])
    if hasattr(geometry, "getInfo") and not hasattr(geometry, "__geo_interface__"):
        return geometry

    if isinstance(geometry, dict) and "coordinates" in geometry:
        return ee.Geometry(geometry)

    shapely_geom = _shapely_from_any(geometry)
    if shapely_geom is not None:
        geojson = shapely_geom.__geo_interface__
        geom_type = geojson.get("type")
        coords = geojson.get("coordinates")
        if geom_type == "Polygon" and hasattr(ee.Geometry, "Polygon"):
            return ee.Geometry.Polygon(coords)
        if hasattr(ee, "Geometry"):
            try:
                return ee.Geometry(geojson)
            except Exception:
                bounds = getattr(shapely_geom, "bounds", None)
                if bounds and len(bounds) == 4:
                    return ee.Geometry.Rectangle(list(bounds))

    return ee.Geometry.Rectangle(list(ANGAT_BOUNDS))


def _watershed_ee_geometry(ee: Any) -> Any:
    ring = [[float(lon), float(lat)] for lon, lat in ANGAT_WATERSHED_COORDINATES]
    if hasattr(ee.Geometry, "Polygon"):
        return ee.Geometry.Polygon([ring])
    return ee.Geometry.Rectangle(list(ANGAT_BOUNDS))


def _try_init_ee(ee_module: Any | None) -> Any | None:
    if ee_module is not None:
        return ee_module
    try:
        return initialize_earth_engine()
    except Exception as exc:
        logger.warning("Earth Engine unavailable for compound signal enrichment: %s", exc)
        return None


def _read_dem_stats_from_raster(
    dem_path: Path,
    geometries: Sequence[Any],
) -> list[dict[str, float | None]] | None:
    """Sample cached 2-band [elevation_m, slope_deg] GeoTIFF per candidate geometry."""
    if not dem_path.is_file() or dem_path.stat().st_size == 0:
        return None
    try:
        import numpy as np
        import rasterio
        from rasterio.mask import mask as rio_mask
        from rasterio.warp import transform_geom

        results: list[dict[str, float | None]] = []
        with rasterio.open(dem_path) as src:
            if src.count < 2:
                return None
            for geom in geometries:
                shapely_geom = _shapely_from_any(geom)
                if shapely_geom is None or shapely_geom.is_empty:
                    results.append({"elevation_m": None, "slope_deg": None})
                    continue
                geom_mapping = shapely_geom.__geo_interface__
                if src.crs is not None:
                    geom_mapping = transform_geom("EPSG:4326", src.crs, geom_mapping)
                try:
                    cropped, _ = rio_mask(
                        src,
                        [geom_mapping],
                        crop=True,
                        all_touched=True,
                        filled=True,
                        nodata=np.nan,
                    )
                except ValueError:
                    results.append({"elevation_m": None, "slope_deg": None})
                    continue
                elev_vals = cropped[0].astype(np.float64)
                slope_vals = cropped[1].astype(np.float64)
                elev_finite = elev_vals[np.isfinite(elev_vals)]
                slope_finite = slope_vals[np.isfinite(slope_vals)]
                results.append(
                    {
                        "elevation_m": (
                            round(float(np.mean(elev_finite)), 2) if elev_finite.size > 0 else None
                        ),
                        "slope_deg": (
                            round(float(np.mean(slope_finite)), 2) if slope_finite.size > 0 else None
                        ),
                    }
                )
        return results
    except Exception as exc:
        logger.warning("Failed to sample cached DEM raster %s: %s", dem_path, exc)
        return None


def _build_dem_slope_image(ee: Any) -> Any:
    dem_collection = ee.ImageCollection(COPERNICUS_DEM_COLLECTION).select("DEM")
    dem_img = dem_collection.mosaic() if hasattr(dem_collection, "mosaic") else dem_collection.first()
    slope_img = ee.Terrain.slope(dem_img)
    return dem_img.addBands(slope_img)


def fetch_dem_slope_raster(
    output_path: str | Path | None = None,
    *,
    scale_m: int = 30,
    tile_count: int = 1,
    ee_module: Any | None = None,
    force_refresh: bool = False,
    timeout: float = 120.0,
    max_retries: int = 3,
) -> Path:
    """Download or reuse a 2-band [elevation_m, slope_deg] Copernicus GLO-30 GeoTIFF cache."""
    dest = Path(output_path) if output_path is not None else DEFAULT_DEM_CACHE_PATH
    if not force_refresh and dest.is_file() and dest.stat().st_size > 0:
        return dest

    if (
        not force_refresh
        and ee_module is None
        and dest != DEFAULT_DEM_CACHE_PATH
        and DEFAULT_DEM_CACHE_PATH.is_file()
        and DEFAULT_DEM_CACHE_PATH.stat().st_size > 0
    ):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DEFAULT_DEM_CACHE_PATH, dest)
        return dest

    ee = ee_module or initialize_earth_engine()
    dem_stack = _build_dem_slope_image(ee)
    if hasattr(dem_stack, "toFloat"):
        dem_stack = dem_stack.toFloat()
    return _download_image(
        dem_stack,
        dest,
        scale_m=scale_m,
        tile_count=tile_count,
        timeout=timeout,
        max_retries=max_retries,
    )


def fetch_candidate_terrain(
    geometries: Sequence[Any],
    *,
    ee_module: Any | None = None,
    dem_cache_path: str | Path | None = None,
    force_refresh: bool = False,
) -> list[dict[str, float | None]]:
    """Compute mean COPERNICUS/DEM/GLO30_2024_1 elevation_m and slope_deg per candidate cluster."""
    geom_list = list(geometries)
    if not geom_list:
        return []

    cache_file = Path(dem_cache_path) if dem_cache_path is not None else None
    if not force_refresh and cache_file is not None:
        cached = _read_dem_stats_from_raster(cache_file, geom_list)
        if cached is not None:
            return cached

    ee = _try_init_ee(ee_module)
    if ee is None:
        if cache_file is not None and DEFAULT_DEM_CACHE_PATH.is_file():
            cached = _read_dem_stats_from_raster(DEFAULT_DEM_CACHE_PATH, geom_list)
            if cached is not None:
                return cached
        return [{"elevation_m": None, "slope_deg": None} for _ in geom_list]

    try:
        dem_stack = _build_dem_slope_image(ee)
        reducer = ee.Reducer.mean()
        results: list[dict[str, float | None]] = []
        for geom in geom_list:
            ee_geom = _geometry_to_ee(ee, geom)
            info = (
                dem_stack.reduceRegion(
                    reducer=reducer,
                    geometry=ee_geom,
                    scale=30,
                    maxPixels=int(1e8),
                ).getInfo()
                or {}
            )
            elev = coerce_finite_float(
                info.get("elevation_m")
                if "elevation_m" in info
                else info.get("DEM", info.get("elevation"))
            )
            slope = coerce_finite_float(
                info.get("slope_deg") if "slope_deg" in info else info.get("slope")
            )
            results.append(
                {
                    "elevation_m": round(elev, 2) if elev is not None else None,
                    "slope_deg": round(slope, 2) if slope is not None else None,
                }
            )
        return results
    except Exception as exc:
        logger.warning("COPERNICUS/DEM/GLO30_2024_1 terrain enrichment failed: %s", exc)
        return [{"elevation_m": None, "slope_deg": None} for _ in geom_list]


def fetch_watershed_rainfall_summary(
    reference_date: str | date | datetime,
    *,
    ee_module: Any | None = None,
    cache_path: str | Path | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Compute rolling 7-day and 30-day IMERG V07 accumulated precipitation (mm) over Angat."""
    ref_day = _parse_date(reference_date)
    if not force_refresh and cache_path is not None:
        cached = _read_json_sidecar(cache_path)
        if cached is not None and isinstance(cached.get("watershed_precipitation"), dict):
            return dict(cached["watershed_precipitation"])

    end_exclusive = ref_day + timedelta(days=1)
    start_7d = end_exclusive - timedelta(days=7)
    start_30d = end_exclusive - timedelta(days=30)

    unavailable = {
        "rainfall_7d_mm": None,
        "rainfall_30d_mm": None,
        "reference_date": ref_day.isoformat(),
        "window_7d": [start_7d.isoformat(), end_exclusive.isoformat()],
        "window_30d": [start_30d.isoformat(), end_exclusive.isoformat()],
        "status": "unavailable",
    }

    ee = _try_init_ee(ee_module)
    if ee is None:
        return unavailable

    try:
        watershed_geom = _watershed_ee_geometry(ee)

        def _window_total_mm(start_day: date) -> float | None:
            col = (
                ee.ImageCollection(IMERG_PRECIPITATION_COLLECTION)
                .filterBounds(watershed_geom)
                .filterDate(start_day.isoformat(), end_exclusive.isoformat())
                .select("precipitation")
            )
            if hasattr(col, "size"):
                count = int(col.size().getInfo())
                if count <= 0:
                    return None
            sum_img = col.sum()
            applied_multiplier = hasattr(sum_img, "multiply")
            target_img = sum_img.multiply(0.5) if applied_multiplier else sum_img
            info = (
                target_img.reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=watershed_geom,
                    scale=10000,
                    maxPixels=int(1e8),
                ).getInfo()
                or {}
            )
            raw_val = coerce_finite_float(info.get("precipitation"))
            if raw_val is None:
                return None
            total_mm = raw_val if applied_multiplier else imerg_half_hourly_sum_to_mm(raw_val)
            return round(float(total_mm), 2) if total_mm is not None else None

        rain_7d = _window_total_mm(start_7d)
        rain_30d = _window_total_mm(start_30d)
        result = {
            "rainfall_7d_mm": rain_7d,
            "rainfall_30d_mm": rain_30d,
            "reference_date": ref_day.isoformat(),
            "window_7d": [start_7d.isoformat(), end_exclusive.isoformat()],
            "window_30d": [start_30d.isoformat(), end_exclusive.isoformat()],
            "status": "ok" if (rain_7d is not None or rain_30d is not None) else "empty",
        }
        return result
    except Exception as exc:
        logger.warning("NASA/GPM_L3/IMERG_V07 rainfall enrichment failed: %s", exc)
        return unavailable


def fetch_candidate_firms_hotspots(
    geometries: Sequence[Any],
    *,
    date_end: str | date | datetime,
    date_start: str | date | datetime | None = None,
    buffer_meters: float = FIRMS_BUFFER_METERS,
    ee_module: Any | None = None,
) -> list[dict[str, Any]]:
    """Check FIRMS active-fire thermal hotspot overlap within 250m during scene window."""
    geom_list = list(geometries)
    if not geom_list:
        return []

    end_day = _parse_date(date_end)
    start_day = _parse_date(date_start) if date_start is not None else (end_day - timedelta(days=7))
    if start_day > end_day:
        start_day = end_day
    end_exclusive = end_day + timedelta(days=1)

    ee = _try_init_ee(ee_module)
    if ee is None:
        return [{"thermal_hotspot_detected": None, "firms_max_brightness": None} for _ in geom_list]

    try:
        watershed_geom = _watershed_ee_geometry(ee)
        firms_col = (
            ee.ImageCollection(FIRMS_COLLECTION)
            .filterBounds(watershed_geom)
            .filterDate(start_day.isoformat(), end_exclusive.isoformat())
        )
        if hasattr(firms_col, "size"):
            if int(firms_col.size().getInfo()) <= 0:
                return [
                    {"thermal_hotspot_detected": False, "firms_max_brightness": None}
                    for _ in geom_list
                ]

        t21_col = firms_col.select("T21") if hasattr(firms_col, "select") else firms_col
        firms_max_img = t21_col.max() if hasattr(t21_col, "max") else t21_col.first()

        results: list[dict[str, Any]] = []
        for geom in geom_list:
            ee_geom = _geometry_to_ee(ee, geom)
            search_geom = (
                ee_geom.buffer(buffer_meters)
                if buffer_meters > 0 and hasattr(ee_geom, "buffer")
                else ee_geom
            )
            info = (
                firms_max_img.reduceRegion(
                    reducer=ee.Reducer.max(),
                    geometry=search_geom,
                    scale=1000,
                    maxPixels=int(1e8),
                ).getInfo()
                or {}
            )
            brightness = coerce_finite_float(info.get("T21"))
            results.append(
                {
                    "thermal_hotspot_detected": brightness is not None,
                    "firms_max_brightness": round(brightness, 2) if brightness is not None else None,
                }
            )
        return results
    except Exception as exc:
        logger.warning("FIRMS active-fire enrichment failed: %s", exc)
        return [{"thermal_hotspot_detected": None, "firms_max_brightness": None} for _ in geom_list]


def fetch_candidate_embedding_drift(
    geometries: Sequence[Any],
    *,
    current_year: int,
    baseline_year: int | None = None,
    ee_module: Any | None = None,
) -> list[dict[str, float | None]]:
    """Compute AlphaEarth 64-D structural drift (1.0 - dot_product) when annual layers exist."""
    geom_list = list(geometries)
    if not geom_list:
        return []

    eff_base_year = (current_year - 1) if baseline_year is None else int(baseline_year)
    if eff_base_year >= int(current_year):
        return [{"embedding_drift_score": None} for _ in geom_list]

    ee = _try_init_ee(ee_module)
    if ee is None:
        return [{"embedding_drift_score": None} for _ in geom_list]

    try:
        watershed_geom = _watershed_ee_geometry(ee)
        band_list = list(ALPHAEARTH_EMBEDDING_BANDS)

        def _annual_image(year: int) -> Any | None:
            col = (
                ee.ImageCollection(ALPHAEARTH_EMBEDDING_COLLECTION)
                .filterBounds(watershed_geom)
                .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
                .select(band_list)
            )
            if hasattr(col, "size") and int(col.size().getInfo()) <= 0:
                return None
            return col.mosaic() if hasattr(col, "mosaic") else col.first()

        base_img = _annual_image(eff_base_year)
        curr_img = _annual_image(int(current_year))
        if base_img is None or curr_img is None:
            return [{"embedding_drift_score": None} for _ in geom_list]

        reducer = ee.Reducer.mean()
        results: list[dict[str, float | None]] = []
        for geom in geom_list:
            ee_geom = _geometry_to_ee(ee, geom)
            base_info = (
                base_img.reduceRegion(
                    reducer=reducer,
                    geometry=ee_geom,
                    scale=10,
                    maxPixels=int(1e8),
                ).getInfo()
                or {}
            )
            curr_info = (
                curr_img.reduceRegion(
                    reducer=reducer,
                    geometry=ee_geom,
                    scale=10,
                    maxPixels=int(1e8),
                ).getInfo()
                or {}
            )
            drift = compute_embedding_drift_score(base_info, curr_info)
            results.append(
                {
                    "embedding_drift_score": round(drift, 4) if drift is not None else None,
                }
            )
        return results
    except Exception as exc:
        logger.warning("AlphaEarth structural embedding enrichment failed: %s", exc)
        return [{"embedding_drift_score": None} for _ in geom_list]


def _build_s1_collection(ee: Any, date_start: str, date_end: str) -> Any:
    collection = (
        ee.ImageCollection(S1_GRD_COLLECTION)
        .filterBounds(ee.Geometry.Rectangle(list(ANGAT_BOUNDS)))
        .filterDate(date_start, date_end)
    )
    if hasattr(collection, "filter") and hasattr(ee, "Filter"):
        if hasattr(ee.Filter, "eq"):
            collection = collection.filter(ee.Filter.eq("instrumentMode", "IW"))
        if hasattr(ee.Filter, "listContains"):
            collection = collection.filter(
                ee.Filter.listContains("transmitterReceiverPolarisation", "VH")
            )
            collection = collection.filter(
                ee.Filter.listContains("transmitterReceiverPolarisation", "VV")
            )
    return collection


def query_sentinel1_sar(
    date_start: str | date | datetime,
    date_end: str | date | datetime,
    ee_module: Any | None = None,
) -> dict[str, Any]:
    """Query cloud-penetrating Sentinel-1 GRD IW VH+VV scenes over ANGAT_BOUNDS."""
    start_str = _parse_date(date_start).isoformat()
    end_str = _parse_date(date_end).isoformat()
    base = {
        "collection_id": S1_GRD_COLLECTION,
        "date_start": start_str,
        "date_end": end_str,
        "bounds": ANGAT_BOUNDS,
        "instrument_mode": "IW",
        "polarisations": ["VH", "VV"],
    }
    ee = _try_init_ee(ee_module)
    if ee is None:
        return {**base, "status": "unavailable", "count": 0}
    try:
        collection = _build_s1_collection(ee, start_str, end_str)
        count = int(collection.size().getInfo()) if hasattr(collection, "size") else 0
        return {
            **base,
            "status": "ok" if count > 0 else "empty",
            "count": count,
        }
    except Exception as exc:
        logger.warning("Sentinel-1 SAR query failed: %s", exc)
        return {**base, "status": "unavailable", "count": 0}


def compute_sar_change_signal(
    candidate_geometries: Sequence[Any],
    *,
    date_start: str | date | datetime,
    date_end: str | date | datetime,
    historical_date_start: str | date | datetime | None = None,
    historical_date_end: str | date | datetime | None = None,
    ee_module: Any | None = None,
) -> list[dict[str, Any]]:
    """Compute per-candidate Sentinel-1 VH backscatter delta (dB) and disturbance flag."""
    geom_list = list(candidate_geometries)
    if not geom_list:
        return []

    curr_start = _parse_date(date_start)
    curr_end = _parse_date(date_end)
    if historical_date_start is not None and historical_date_end is not None:
        hist_start = _parse_date(historical_date_start)
        hist_end = _parse_date(historical_date_end)
    elif historical_date_end is not None:
        hist_end = _parse_date(historical_date_end)
        hist_start = hist_end - (curr_end - curr_start)
    elif historical_date_start is not None:
        hist_start = _parse_date(historical_date_start)
        hist_end = hist_start + (curr_end - curr_start)
    else:
        hist_start = curr_start - timedelta(days=365)
        hist_end = curr_end - timedelta(days=365)

    unavailable = [{"sar_delta_vh_db": None, "sar_disturbance_flag": None} for _ in geom_list]
    ee = _try_init_ee(ee_module)
    if ee is None:
        return unavailable

    try:
        curr_col = _build_s1_collection(ee, curr_start.isoformat(), curr_end.isoformat())
        hist_col = _build_s1_collection(ee, hist_start.isoformat(), hist_end.isoformat())
        if (hasattr(curr_col, "size") and int(curr_col.size().getInfo()) <= 0) or (
            hasattr(hist_col, "size") and int(hist_col.size().getInfo()) <= 0
        ):
            return unavailable

        curr_vh_col = curr_col.select("VH") if hasattr(curr_col, "select") else curr_col
        hist_vh_col = hist_col.select("VH") if hasattr(hist_col, "select") else hist_col
        curr_img = (
            curr_vh_col.median()
            if hasattr(curr_vh_col, "median")
            else curr_vh_col.first()
        )
        hist_img = (
            hist_vh_col.median()
            if hasattr(hist_vh_col, "median")
            else hist_vh_col.first()
        )
        reducer = ee.Reducer.mean()
        results: list[dict[str, Any]] = []
        for geom in geom_list:
            ee_geom = _geometry_to_ee(ee, geom)
            curr_info = (
                curr_img.reduceRegion(
                    reducer=reducer,
                    geometry=ee_geom,
                    scale=10,
                    maxPixels=int(1e8),
                ).getInfo()
                or {}
            )
            hist_info = (
                hist_img.reduceRegion(
                    reducer=reducer,
                    geometry=ee_geom,
                    scale=10,
                    maxPixels=int(1e8),
                ).getInfo()
                or {}
            )
            curr_vh = coerce_finite_float(curr_info.get("VH"))
            hist_vh = coerce_finite_float(hist_info.get("VH"))
            if curr_vh is None or hist_vh is None:
                results.append({"sar_delta_vh_db": None, "sar_disturbance_flag": None})
            else:
                delta_vh_db = round(float(curr_vh - hist_vh), 4)
                results.append(
                    {
                        "sar_delta_vh_db": delta_vh_db,
                        "sar_disturbance_flag": bool(
                            delta_vh_db <= SAR_DISTURBANCE_VH_DELTA_DB_THRESHOLD
                        ),
                    }
                )
        return results
    except Exception as exc:
        logger.warning("Sentinel-1 SAR change signal enrichment failed: %s", exc)
        return unavailable


def enrich_scene_compound_signals(
    geometries: Sequence[Any],
    *,
    capture_date: str | date | datetime,
    date_start: str | date | datetime | None = None,
    date_end: str | date | datetime | None = None,
    historical_date_start: str | date | datetime | None = None,
    historical_date_end: str | date | datetime | None = None,
    cache_path: str | Path | None = None,
    dem_cache_path: str | Path | None = None,
    ee_module: Any | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Enrich candidate clusters with terrain, IMERG rainfall, FIRMS hotspots, and AlphaEarth drift.

    Results are cached in a JSON sidecar so subsequent runs reuse fetched co-occurrence signals.
    """
    geom_list = list(geometries)
    if not force_refresh and cache_path is not None:
        cached = _read_json_sidecar(cache_path)
        if (
            cached is not None
            and isinstance(cached.get("candidates"), list)
            and len(cached["candidates"]) == len(geom_list)
        ):
            return cached

    ref_day = _parse_date(date_end or capture_date)
    hist_day = _parse_date(historical_date_end or historical_date_start) if (historical_date_end or historical_date_start) else None
    ee = _try_init_ee(ee_module)

    precip = fetch_watershed_rainfall_summary(
        ref_day,
        ee_module=ee,
        cache_path=None if force_refresh else cache_path,
        force_refresh=force_refresh,
    )
    terrain = fetch_candidate_terrain(
        geom_list,
        ee_module=ee,
        dem_cache_path=dem_cache_path,
        force_refresh=force_refresh,
    )
    firms = fetch_candidate_firms_hotspots(
        geom_list,
        date_end=ref_day,
        date_start=date_start,
        ee_module=ee,
    )
    embeddings = fetch_candidate_embedding_drift(
        geom_list,
        current_year=ref_day.year,
        baseline_year=hist_day.year if hist_day is not None else ref_day.year - 1,
        ee_module=ee,
    )
    if ee is not None and hasattr(ee, "Filter") and geom_list:
        sar_signals = compute_sar_change_signal(
            geom_list,
            date_start=date_start or (ref_day - timedelta(days=20)),
            date_end=date_end or ref_day,
            historical_date_start=historical_date_start,
            historical_date_end=historical_date_end,
            ee_module=ee,
        )
    else:
        sar_signals = [{"sar_delta_vh_db": None, "sar_disturbance_flag": None} for _ in geom_list]

    candidate_signals: list[dict[str, Any]] = []
    for idx in range(len(geom_list)):
        t_row = terrain[idx] if idx < len(terrain) else {}
        f_row = firms[idx] if idx < len(firms) else {}
        e_row = embeddings[idx] if idx < len(embeddings) else {}
        s_row = sar_signals[idx] if idx < len(sar_signals) else {}
        candidate_signals.append(
            {
                "elevation_m": t_row.get("elevation_m"),
                "slope_deg": t_row.get("slope_deg"),
                "rainfall_7d_mm": precip.get("rainfall_7d_mm"),
                "rainfall_30d_mm": precip.get("rainfall_30d_mm"),
                "thermal_hotspot_detected": f_row.get("thermal_hotspot_detected"),
                "firms_max_brightness": f_row.get("firms_max_brightness"),
                "embedding_drift_score": e_row.get("embedding_drift_score"),
                "sar_delta_vh_db": s_row.get("sar_delta_vh_db"),
                "sar_disturbance_flag": s_row.get("sar_disturbance_flag"),
            }
        )

    payload = {
        "co_occurrence_note": (
            "Supplementary terrain, rainfall, active-fire, and structural embedding metrics "
            "capture spatial/temporal co-occurrence only and do not establish causation."
        ),
        "watershed_precipitation": precip,
        "candidates": candidate_signals,
    }
    if cache_path is not None and (
        ee is not None
        or any(
            row.get("elevation_m") is not None or row.get("slope_deg") is not None
            for row in candidate_signals
        )
    ):
        _write_json_sidecar(cache_path, payload)
    return payload
