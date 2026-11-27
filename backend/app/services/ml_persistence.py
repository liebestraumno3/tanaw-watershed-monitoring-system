"""Persist ML scene metadata and detection candidates into the backend schema."""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import struct
from typing import Any, Iterable, Sequence
import zlib

from geoalchemy2.shape import from_shape, to_shape
from shapely import wkt
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.enums import DetectorLayer, EventStatus, Municipality, ProcessingStatus
from app.models.models import (
    DegradationEvent,
    MunicipalityBoundary,
    NdviScene,
    WatershedBoundary,
)
from app.services import raster_storage
from app.services.correlation import (
    COMPOUND_HAZARD_CO_OCCURRENCE_NOTE,
    compute_compound_hazard_score,
)

logger = logging.getLogger(__name__)

SCENE_METADATA_SUFFIX = ".metadata.json"
JRC_WATER_SIDECAR_SUFFIX = ".jrc-water.tif"
DEFAULT_SHORELINE_BUFFER_M = 30.0
DEDUPLICATION_WINDOW_DAYS = 60
DEDUPLICATION_IOU_THRESHOLD = 0.30
WORSENING_DELTA_NDVI_STEP = 0.10

_MINI_GLYPHS_3X5: dict[str, tuple[str, ...]] = {
    "A": ("010", "101", "111", "101", "101"),
    "B": ("110", "101", "110", "101", "110"),
    "C": ("011", "100", "100", "100", "011"),
    "E": ("111", "100", "110", "100", "111"),
    "F": ("111", "100", "110", "100", "100"),
    "G": ("011", "100", "101", "101", "011"),
    "I": ("111", "010", "010", "010", "111"),
    "O": ("010", "101", "101", "101", "010"),
    "R": ("110", "101", "110", "101", "101"),
    "S": ("011", "100", "010", "001", "110"),
    "T": ("111", "010", "010", "010", "010"),
    "W": ("101", "101", "111", "111", "101"),
    " ": ("000", "000", "000", "000", "000"),
}


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)


def _encode_rgb_png(rgb_uint8) -> bytes:
    import numpy as np

    arr = np.ascontiguousarray(rgb_uint8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB uint8 array; got {arr.shape}")
    height, width, _ = arr.shape
    scanlines = np.hstack(
        [np.zeros((height, 1), dtype=np.uint8), arr.reshape(height, width * 3)]
    ).tobytes()
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(scanlines, level=6))
        + _png_chunk(b"IEND", b"")
    )


def _draw_mini_label(canvas, y0: int, x0: int, text: str, color: tuple[int, int, int]) -> None:
    cursor_x = x0
    height, width, _ = canvas.shape
    for ch in text.upper():
        glyph = _MINI_GLYPHS_3X5.get(ch)
        if glyph is None:
            cursor_x += 4
            continue
        for dy, row_bits in enumerate(glyph):
            py = y0 + dy
            if not (0 <= py < height):
                continue
            for dx, bit in enumerate(row_bits):
                if bit == "1":
                    px = cursor_x + dx
                    if 0 <= px < width:
                        canvas[py, px] = color
        cursor_x += 4


def resolve_evidence_output_path(
    raster_path: str | Path,
    event_id: int,
    *,
    storage_root: str | Path | None = None,
) -> Path:
    """Resolve evidence PNG location under ``RASTER_STORAGE_ROOT`` when configured.

    When neither ``storage_root`` nor ``RASTER_STORAGE_ROOT`` is configured
    (typical in isolated temporary-directory unit tests), store alongside
    ``raster_path`` so test outputs stay inside ``tmp_path``.
    """
    src = Path(raster_path)
    filename = f"{src.name}.event-{int(event_id)}.evidence.png"

    configured_root = os.getenv("RASTER_STORAGE_ROOT", "").strip()
    if storage_root is None and not configured_root and not Path("/ml").is_dir():
        return src.parent / filename

    root = Path(storage_root) if storage_root is not None else raster_storage.get_raster_storage_root()
    root.mkdir(parents=True, exist_ok=True)
    root_resolved = root.resolve()
    try:
        src_resolved = src.resolve()
    except OSError:
        src_resolved = src.absolute()

    if root_resolved in src_resolved.parents:
        return src.parent / filename
    return root / filename


def _build_rgb_crop_panel(
    stack_crop,
    band_indices: tuple[int, int, int],
    *,
    out_size: int = 128,
    swir_highlight_mask=None,
):
    import numpy as np

    _ensure_ml_importable()
    from feature_contract import _normalize_stack

    if stack_crop is None:
        panel = np.full((out_size, out_size, 3), 38, dtype=np.uint8)
        return panel

    norm = _normalize_stack(stack_crop)
    rgb = np.stack([norm[idx] for idx in band_indices], axis=-1).astype(np.float32)
    finite = rgb[np.isfinite(rgb)]
    hi = max(0.32, float(np.percentile(finite, 99))) if finite.size > 0 else 0.35
    scaled = np.clip(np.nan_to_num(rgb, nan=0.0, posinf=hi, neginf=0.0) / hi, 0.0, 1.0)
    panel_float = (scaled * 255.0).astype(np.float32)

    if swir_highlight_mask is not None and np.any(swir_highlight_mask):
        tint = np.asarray([255.0, 105.0, 30.0], dtype=np.float32)
        hl = np.asarray(swir_highlight_mask, dtype=bool)
        panel_float[hl] = panel_float[hl] * 0.55 + tint * 0.45

    src_h, src_w, _ = panel_float.shape
    row_idx = np.clip(np.floor(np.linspace(0, src_h - 1e-6, out_size)).astype(np.intp), 0, src_h - 1)
    col_idx = np.clip(np.floor(np.linspace(0, src_w - 1e-6, out_size)).astype(np.intp), 0, src_w - 1)
    resized = panel_float[np.ix_(row_idx, col_idx)]
    return np.clip(resized, 0.0, 255.0).astype(np.uint8)


def _overlay_polygon_outline(
    panel,
    geometry_wkt: str,
    crop_bounds: tuple[float, float, float, float],
    raster_crs,
    *,
    color: tuple[int, int, int] = (255, 224, 51),
) -> None:
    try:
        from rasterio.features import rasterize
        from rasterio.transform import from_bounds
        from rasterio.warp import transform_geom
        from shapely.geometry import mapping, shape

        poly = wkt.loads(geometry_wkt)
        if poly is None or poly.is_empty:
            return
        geom_geojson = mapping(poly)
        if raster_crs is not None:
            geom_geojson = transform_geom("EPSG:4326", raster_crs, geom_geojson)
        projected = shape(geom_geojson)
        boundary = projected.boundary
        if boundary is None or boundary.is_empty:
            boundary = projected

        west, south, east, north = crop_bounds
        out_h, out_w, _ = panel.shape
        panel_transform = from_bounds(west, south, east, north, out_w, out_h)
        mask = rasterize(
            [(boundary, 1)],
            out_shape=(out_h, out_w),
            transform=panel_transform,
            all_touched=True,
            fill=0,
            dtype="uint8",
        )
        panel[mask == 1] = color
    except Exception as exc:
        logger.debug("Skipping evidence polygon outline overlay: %s", exc)


def render_event_evidence_card(
    *,
    raster,
    scene_stack,
    historical_stack,
    candidate: dict[str, Any],
    geometry_wkt: str,
    output_path: str | Path,
    delta_ndvi=None,
    panel_size: int = 128,
) -> str | None:
    """Render side-by-side Before vs After PNG (RGB + SWIR false-color highlight + outline)."""
    import numpy as np
    from rasterio.transform import array_bounds
    from rasterio.windows import Window

    try:
        r0, c0, r1, c1 = (int(v) for v in candidate["bbox_row_col"])
        span = max(r1 - r0 + 1, c1 - c0 + 1)
        pad = max(8, span)
        crop_r0 = max(0, r0 - pad)
        crop_c0 = max(0, c0 - pad)
        crop_r1 = min(raster.height - 1, r1 + pad)
        crop_c1 = min(raster.width - 1, c1 + pad)
        crop_h = max(1, crop_r1 - crop_r0 + 1)
        crop_w = max(1, crop_c1 - crop_c0 + 1)

        window = Window(crop_c0, crop_r0, crop_w, crop_h)
        win_transform = raster.window_transform(window)
        crop_bounds = array_bounds(crop_h, crop_w, win_transform)

        cur_crop = scene_stack[:, crop_r0 : crop_r1 + 1, crop_c0 : crop_c1 + 1]
        hist_crop = (
            historical_stack[:, crop_r0 : crop_r1 + 1, crop_c0 : crop_c1 + 1]
            if historical_stack is not None
            else None
        )

        swir_hl = None
        if hist_crop is not None:
            _ensure_ml_importable()
            from feature_contract import _normalize_stack

            cur_norm = _normalize_stack(cur_crop)
            hist_norm = _normalize_stack(hist_crop)
            swir_inc = (cur_norm[4] - hist_norm[4]) > 0.03
            if delta_ndvi is not None:
                ndvi_crop = delta_ndvi[crop_r0 : crop_r1 + 1, crop_c0 : crop_c1 + 1]
                swir_hl = swir_inc | (ndvi_crop <= -0.10)
            else:
                swir_hl = swir_inc

        before_rgb = _build_rgb_crop_panel(hist_crop, (2, 1, 0), out_size=panel_size)
        after_rgb = _build_rgb_crop_panel(cur_crop, (2, 1, 0), out_size=panel_size)
        before_swir = _build_rgb_crop_panel(hist_crop, (4, 3, 2), out_size=panel_size)
        after_swir = _build_rgb_crop_panel(
            cur_crop, (4, 3, 2), out_size=panel_size, swir_highlight_mask=swir_hl
        )

        for panel in (before_rgb, after_rgb, before_swir, after_swir):
            _overlay_polygon_outline(panel, geometry_wkt, crop_bounds, raster.crs)

        header_h = 14
        gap = 4
        canvas_h = (header_h + panel_size) * 2 + gap * 3
        canvas_w = panel_size * 2 + gap * 3
        canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

        col0_x = gap
        col1_x = gap * 2 + panel_size
        row0_y = gap + header_h
        row1_y = gap * 2 + header_h * 2 + panel_size

        _draw_mini_label(canvas, gap + 4, col0_x + 4, "BEFORE RGB", (229, 231, 235))
        _draw_mini_label(canvas, gap + 4, col1_x + 4, "AFTER RGB", (229, 231, 235))
        _draw_mini_label(canvas, row1_y - header_h + 4, col0_x + 4, "BEFORE SWIR", (229, 231, 235))
        _draw_mini_label(canvas, row1_y - header_h + 4, col1_x + 4, "AFTER SWIR", (253, 186, 116))

        canvas[row0_y : row0_y + panel_size, col0_x : col0_x + panel_size] = before_rgb
        canvas[row0_y : row0_y + panel_size, col1_x : col1_x + panel_size] = after_rgb
        canvas[row1_y : row1_y + panel_size, col0_x : col0_x + panel_size] = before_swir
        canvas[row1_y : row1_y + panel_size, col1_x : col1_x + panel_size] = after_swir

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out.with_name(f"{out.name}.tmp")
        tmp_out.write_bytes(_encode_rgb_png(canvas))
        os.replace(tmp_out, out)
        return str(out)
    except Exception as exc:
        logger.warning("Failed to render evidence PNG %s: %s", output_path, exc)
        return None


def _ensure_ml_importable() -> None:
    import sys

    candidates = [Path("/ml"), Path(__file__).resolve().parents[3] / "ml"]
    for candidate in candidates:
        if (candidate / "pipeline.py").is_file() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
            return


def _load_temporal_rf_model(model_path: str | Path | None = None):
    """Load the calibrated Random Forest temporal model artifact."""
    import joblib


    if model_path is not None:
        p = Path(model_path)
        if p.is_file():
            return joblib.load(p)
    candidates = [
        Path("/ml/data/models/angat_rf_temporal.joblib"),
        Path(__file__).resolve().parents[3] / "ml" / "data" / "models" / "angat_rf_temporal.joblib",
    ]
    for c in candidates:
        if c.is_file():
            return joblib.load(c)
    return None


def extract_candidate_temporal_v2_features(
    candidates: Sequence[dict],
    scene_stack,
    historical_stack,
    qa_mask=None,
    *,
    source: str | None = None,
    historical_source: str | None = None,
):
    """Compute validated 19-feature bi-temporal v2 DataFrame over unmasked cluster pixels."""
    import numpy as np
    import pandas as pd

    _ensure_ml_importable()
    from feature_contract import (
        TEMPORAL_V2_FEATURE_COLUMNS,
        compute_temporal_feature_maps,
        validate_temporal_v2_features,
    )

    if not candidates:
        return pd.DataFrame(columns=TEMPORAL_V2_FEATURE_COLUMNS)

    feature_maps = compute_temporal_feature_maps(
        scene_stack,
        historical_stack,
        source=source,
        historical_source=historical_source,
    )

    rows: list[dict[str, float]] = []
    for cand in candidates:
        pixel_coords = cand.get("pixel_coords")
        valid_bbox = None
        if pixel_coords:
            rs = np.asarray([p[0] for p in pixel_coords], dtype=np.intp)
            cs = np.asarray([p[1] for p in pixel_coords], dtype=np.intp)
            if qa_mask is not None:
                valid = ~qa_mask[rs, cs]
                if np.any(valid):
                    rs, cs = rs[valid], cs[valid]
            indexer: tuple[Any, Any] = (rs, cs)
        else:
            r0, c0, r1, c1 = cand["bbox_row_col"]
            if qa_mask is not None:
                bbox_mask = ~qa_mask[r0:r1 + 1, c0:c1 + 1]
                if np.any(bbox_mask):
                    valid_bbox = bbox_mask
            indexer = (slice(r0, r1 + 1), slice(c0, c1 + 1))

        row: dict[str, float] = {}
        for col in TEMPORAL_V2_FEATURE_COLUMNS:
            vals = feature_maps[col][indexer]
            if valid_bbox is not None:
                vals = vals[valid_bbox]
            finite = vals[np.isfinite(vals)]
            mean_val = float(np.mean(finite)) if finite.size > 0 else 0.0
            row[col] = float(np.nan_to_num(mean_val, nan=0.0, posinf=0.0, neginf=0.0))
        rows.append(row)

    df = pd.DataFrame(rows, columns=TEMPORAL_V2_FEATURE_COLUMNS)
    df = df.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return validate_temporal_v2_features(df)


def attach_candidate_feature_snapshots(
    candidates: list[dict],
    scene_stack,
    historical_stack,
    *,
    qa_mask=None,
    rf_threshold: float = 0.840,
    source: str | None = None,
    historical_source: str | None = None,
    imagery_mode: str | None = None,
    fallback_used: bool | None = None,
    usable_coverage_pct: float | None = None,
    v2_features_df=None,
) -> list[dict]:
    """Attach 19-feature bi-temporal v2 snapshots and metadata to candidates."""
    if not candidates:
        return candidates

    import numpy as np

    _ensure_ml_importable()
    from feature_contract import TEMPORAL_V2_FEATURE_COLUMNS

    if v2_features_df is None:
        v2_features_df = extract_candidate_temporal_v2_features(
            candidates,
            scene_stack,
            historical_stack,
            qa_mask=qa_mask,
            source=source,
            historical_source=historical_source,
        )

    resolved_imagery_mode = imagery_mode
    resolved_fallback = fallback_used
    if resolved_fallback is None:
        if source or historical_source:
            meta = build_scene_processing_metadata(
                source or "",
                historical_source=historical_source,
            )
            resolved_fallback = bool(meta.get("fallback_used", False))
            if resolved_imagery_mode is None:
                resolved_imagery_mode = meta.get("imagery_mode")
        else:
            resolved_fallback = False

    normalized_coverage: float | None = None
    if usable_coverage_pct is not None and not isinstance(usable_coverage_pct, bool):
        parsed_coverage = float(usable_coverage_pct)
        if math.isfinite(parsed_coverage):
            normalized_coverage = round(max(0.0, min(100.0, parsed_coverage)), 2)

    for cand, (_, row) in zip(candidates, v2_features_df.iterrows()):
        snapshot: dict[str, Any] = {
            col: float(np.nan_to_num(float(row[col]), nan=0.0, posinf=0.0, neginf=0.0))
            for col in TEMPORAL_V2_FEATURE_COLUMNS
        }
        raw_prob = cand.get("rf_probability")
        snapshot["rf_probability"] = (
            float(np.nan_to_num(float(raw_prob), nan=0.0, posinf=1.0, neginf=0.0))
            if raw_prob is not None
            else None
        )
        snapshot["rf_threshold"] = float(rf_threshold)
        snapshot["imagery_mode"] = resolved_imagery_mode
        snapshot["fallback_used"] = bool(resolved_fallback)
        snapshot["source"] = source
        snapshot["historical_source"] = historical_source
        if normalized_coverage is not None:
            snapshot["usable_coverage_pct"] = normalized_coverage
        cand["feature_snapshot"] = snapshot

    return candidates


def score_candidate_patches(
    candidates: list[dict],
    scene_stack,
    historical_stack,
    rf_model,
    rf_threshold: float = 0.840,
    qa_mask=None,
    *,
    source: str | None = None,
    historical_source: str | None = None,
    imagery_mode: str | None = None,
    fallback_used: bool | None = None,
    usable_coverage_pct: float | None = None,
) -> list[dict]:
    """Score candidate patches using angat_rf_temporal.joblib and calibrated threshold.

    Uses the shared temporal contract (sentinel2-change-v1 or sentinel2-change-v2)
    and aggregates over unmasked cluster pixels (avoiding bbox forest/cloud dilution),
    and attaches all 19 TEMPORAL_V2_FEATURE_COLUMNS in ``feature_snapshot``.
    """
    if not candidates:
        return candidates

    _ensure_ml_importable()
    from feature_contract import (
        TEMPORAL_FEATURE_COLUMNS,
        TEMPORAL_V2_FEATURE_CONTRACT_VERSION,
        detect_model_contract,
        validate_temporal_features,
    )

    v2_df = extract_candidate_temporal_v2_features(
        candidates,
        scene_stack,
        historical_stack,
        qa_mask=qa_mask,
        source=source,
        historical_source=historical_source,
    )

    if rf_model is not None:
        contract = detect_model_contract(rf_model)
        val_df = (
            v2_df
            if contract == TEMPORAL_V2_FEATURE_CONTRACT_VERSION
            else validate_temporal_features(v2_df[TEMPORAL_FEATURE_COLUMNS])
        )
        probs = rf_model.predict_proba(val_df)[:, 1]

        for cand, prob in zip(candidates, probs):
            cand["rf_probability"] = float(prob)
            cand["confidence_score"] = float(prob)
            if prob >= rf_threshold:
                cand["detector_layer"] = DetectorLayer.BOTH.value
            else:
                cand["detector_layer"] = DetectorLayer.RULE_BASED.value

    return attach_candidate_feature_snapshots(
        candidates,
        scene_stack,
        historical_stack,
        qa_mask=qa_mask,
        rf_threshold=rf_threshold,
        source=source,
        historical_source=historical_source,
        imagery_mode=imagery_mode,
        fallback_used=fallback_used,
        usable_coverage_pct=usable_coverage_pct,
        v2_features_df=v2_df,
    )


def _resolve_water_mask_path(
    *,
    raster=None,
    water_mask_path: str | Path | None = None,
) -> Path | None:
    """Locate a JRC water-extent GeoTIFF from explicit path, sidecar, or cache."""
    if water_mask_path is not None:
        explicit = Path(water_mask_path)
        if explicit.is_file():
            return explicit
        logger.warning("Provided water_mask_path does not exist: %s", explicit)
        return None

    raster_name = getattr(raster, "name", None) if raster is not None else None
    if raster_name:
        sidecar = Path(f"{raster_name}{JRC_WATER_SIDECAR_SUFFIX}")
        if sidecar.is_file():
            return sidecar

    from app.services import raster_storage

    cached_candidates: list[Path] = []
    try:
        cached_candidates.append(raster_storage.get_raster_storage_root() / "angat_jrc_max_extent.tif")
    except OSError as exc:
        logger.warning("Unable to resolve raster storage root for JRC cache: %s", exc)
    cached_candidates.extend(
        [
            Path("/ml/data/raw/angat_jrc_max_extent.tif"),
            Path(__file__).resolve().parents[3] / "ml" / "data" / "raw" / "angat_jrc_max_extent.tif",
        ]
    )
    for candidate in cached_candidates:
        if candidate.is_file():
            return candidate
    return None


def _load_jrc_water_mask(
    target_shape: tuple[int, int],
    *,
    raster=None,
    water_mask_path: str | Path | None = None,
):
    """Load and reproject a JRC Global Surface Water GeoTIFF onto the raster grid."""
    mask_path = _resolve_water_mask_path(raster=raster, water_mask_path=water_mask_path)
    if mask_path is None:
        return None

    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.errors import RasterioError
    from rasterio.warp import reproject

    target_h, target_w = target_shape
    try:
        with rasterio.open(mask_path) as src:
            src_data = src.read(1)
            if (
                raster is not None
                and getattr(raster, "crs", None) is not None
                and getattr(raster, "transform", None) is not None
                and src.crs is not None
                and src.transform is not None
            ):
                dst = np.zeros((target_h, target_w), dtype=src_data.dtype)
                reproject(
                    source=src_data,
                    destination=dst,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=raster.transform,
                    dst_crs=raster.crs,
                    src_nodata=src.nodata,
                    dst_nodata=0,
                    resampling=Resampling.nearest,
                )
                return np.asarray(dst > 0, dtype=bool)
            if src_data.shape == (target_h, target_w):
                return np.asarray(src_data > 0, dtype=bool)
            logger.warning(
                "Skipping JRC water mask %s: shape %s != %s without georeferencing",
                mask_path,
                src_data.shape,
                (target_h, target_w),
            )
            return None
    except (OSError, RasterioError) as exc:
        logger.warning("Failed to load JRC water mask %s: %s", mask_path, exc)
        return None


def _estimate_pixel_size_m(raster, source: str) -> float:
    """Estimate ground pixel size in meters from raster metadata or sensor source."""
    if raster is not None and getattr(raster, "res", None) is not None:
        res_x, res_y = raster.res
        res_min = min(abs(float(res_x)), abs(float(res_y)))
        if res_min > 0:
            crs = getattr(raster, "crs", None)
            if crs is not None and getattr(crs, "is_geographic", False):
                return res_min * 111_000.0
            if crs is None and res_min < 0.01:
                return res_min * 111_000.0
            return res_min
    return 30.0 if (source or "").strip().lower() == "landsat" else 10.0


def _build_candidate_exclusion_mask(
    scene_stack,
    historical_stack,
    *,
    raster=None,
    water_mask_path: str | Path | None = None,
    pixel_size_m: float = 10.0,
    shoreline_buffer_m: float = DEFAULT_SHORELINE_BUFFER_M,
    apply_shoreline_buffer: bool | None = None,
):
    """Exclude non-forest baseline pixels, JRC/spectral water, and ~30m reservoir shorelines."""
    _ensure_ml_importable()
    from feature_contract import _safe_normalized_diff

    cur_ndwi = _safe_normalized_diff(scene_stack[1], scene_stack[3])
    if historical_stack is not None:
        hist_ndvi = _safe_normalized_diff(historical_stack[3], historical_stack[2])
        hist_ndwi = _safe_normalized_diff(historical_stack[1], historical_stack[3])
        spectral_water = (cur_ndwi > 0.15) | (hist_ndwi > 0.15)
        exclusion = (hist_ndvi < 0.45) | spectral_water
    else:
        spectral_water = cur_ndwi > 0.15
        exclusion = spectral_water.copy()

    eff_pixel_size_m = float(pixel_size_m) if pixel_size_m and pixel_size_m > 0 else 10.0
    buffer_px = (
        max(1, round(float(shoreline_buffer_m) / eff_pixel_size_m))
        if shoreline_buffer_m > 0
        else 0
    )

    if apply_shoreline_buffer is None:
        should_buffer_shoreline = raster is not None or water_mask_path is not None
    else:
        should_buffer_shoreline = bool(apply_shoreline_buffer)

    if raster is not None or water_mask_path is not None:
        jrc_mask = _load_jrc_water_mask(
            scene_stack.shape[1:],
            raster=raster,
            water_mask_path=water_mask_path,
        )
        if jrc_mask is not None:
            if buffer_px > 0:
                jrc_mask = _dilate_mask(jrc_mask, radius_px=buffer_px)
            exclusion = exclusion | jrc_mask

    if should_buffer_shoreline and buffer_px > 0:
        exclusion = exclusion | _dilate_mask(spectral_water, radius_px=buffer_px)

    return exclusion


def scene_metadata_path(raster_ref: str) -> Path:
    return Path(f"{raster_ref}{SCENE_METADATA_SUFFIX}")


def _read_raw_scene_metadata(raster_ref: str | None) -> dict[str, Any] | None:
    if not raster_ref or str(raster_ref).startswith("mock://"):
        return None
    meta_path = scene_metadata_path(str(raster_ref))
    if not meta_path.is_file():
        return None
    try:
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Failed to read scene metadata %s: %s", meta_path, exc)
        return None


def _write_scene_metadata(raster_path: str, metadata: dict[str, Any]) -> None:
    if not raster_path or str(raster_path).startswith("mock://"):
        return
    meta_path = scene_metadata_path(str(raster_path))
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def build_scene_processing_metadata(
    source: str,
    *,
    scene_metadata: dict[str, Any] | None = None,
    historical_metadata: dict[str, Any] | None = None,
    historical_source: str | None = None,
    historical_raster_path: str | Path | None = None,
    clip_to_watershed: bool | None = None,
    geometry_mode: str | None = None,
    candidate_count_before_cap: int | None = None,
    candidate_count_persisted: int | None = None,
    deduplication_stats: dict[str, int] | None = None,
    reservoir_mask_applied: bool | None = None,
    reservoir_mask_source: str | None = None,
    usable_coverage_pct: float | None = None,
    scene_ndvi_mean: float | None = None,
) -> dict[str, Any]:
    """Build scene processing and imagery quality summary metadata."""
    _ensure_ml_importable()
    from ingestion.fetch_scenes import LOW_USABLE_COVERAGE_THRESHOLD_PCT

    src_norm = (source or "").strip().lower()
    base = dict(scene_metadata) if scene_metadata else {}
    selected_source = str(base.get("selected_source") or src_norm or "unknown").lower()
    fallback_reasons = list(dict.fromkeys(str(r) for r in (base.get("fallback_reasons") or [])))
    quality_warnings = list(dict.fromkeys(str(w) for w in (base.get("quality_warnings") or [])))
    fallback_used = bool(base.get("fallback_used", False))
    imagery_mode = base.get("imagery_mode")

    if selected_source == "landsat":
        fallback_used = True
        if "landsat_fallback" not in fallback_reasons:
            fallback_reasons.append("landsat_fallback")
        if not imagery_mode:
            imagery_mode = "landsat_single_scene_fallback"
        if not any("landsat" in w.lower() for w in quality_warnings):
            quality_warnings.append(
                "Landsat-8/9 fallback imagery used "
                "(LANDSAT/LC08/C02/T1_L2 + LANDSAT/LC09/C02/T1_L2, 30 m): "
                "RF scores are calibrated on Sentinel-2 composites."
            )

    hist_source = (
        (historical_source or "").strip().lower()
        or str(
            (historical_metadata or {}).get("selected_source")
            or (historical_metadata or {}).get("source")
            or base.get("historical_source")
            or ""
        ).strip().lower()
    )

    if historical_metadata:
        base["historical_imagery_mode"] = historical_metadata.get("imagery_mode")
        base["historical_scene_count"] = historical_metadata.get("scene_count")
        base["historical_fallback_used"] = bool(historical_metadata.get("fallback_used", False))
        if historical_metadata.get("fallback_used"):
            fallback_used = True
            for reason in historical_metadata.get("fallback_reasons") or []:
                tagged_reason = (
                    str(reason)
                    if str(reason).startswith("historical_")
                    else f"historical_{reason}"
                )
                if tagged_reason not in fallback_reasons:
                    fallback_reasons.append(tagged_reason)
            for warning in historical_metadata.get("quality_warnings") or []:
                tagged_warning = (
                    str(warning)
                    if str(warning).startswith("Historical baseline:")
                    else f"Historical baseline: {warning}"
                )
                if tagged_warning not in quality_warnings:
                    quality_warnings.append(tagged_warning)

    if hist_source:
        base["historical_source"] = hist_source
        if selected_source not in ("", "unknown") and selected_source != hist_source:
            fallback_used = True
            base["cross_sensor_comparison"] = True
            if "cross_sensor_comparison" not in fallback_reasons:
                fallback_reasons.append("cross_sensor_comparison")
            if not any("cross-sensor" in w.lower() for w in quality_warnings):
                quality_warnings.append(
                    f"Cross-sensor comparison used (historical={hist_source}, current={selected_source}): "
                    "both scenes are radiometrically calibrated to [0, 1] surface reflectance, "
                    "though residual bandpass and spatial resolution differences (10 m vs 30 m) remain."
                )

    raw_usable_pct = (
        usable_coverage_pct if usable_coverage_pct is not None else base.get("usable_coverage_pct")
    )
    resolved_usable_pct: float | None = None
    if raw_usable_pct is not None and not isinstance(raw_usable_pct, bool):
        try:
            parsed_pct = float(raw_usable_pct)
        except (TypeError, ValueError):
            parsed_pct = None
        if parsed_pct is not None and math.isfinite(parsed_pct):
            resolved_usable_pct = round(max(0.0, min(100.0, parsed_pct)), 2)

    low_usable_coverage = (
        bool(float(resolved_usable_pct) < float(LOW_USABLE_COVERAGE_THRESHOLD_PCT))
        if resolved_usable_pct is not None
        else False
    )
    if low_usable_coverage and resolved_usable_pct is not None:
        if not any(
            "low_usable_coverage" in w.lower() or "usable cloud-free coverage" in w.lower()
            for w in quality_warnings
        ):
            quality_warnings.append(
                f"low_usable_coverage: only {resolved_usable_pct:.2f}% usable cloud-free coverage "
                f"inside the watershed (below {LOW_USABLE_COVERAGE_THRESHOLD_PCT:.0f}% threshold); "
                "monsoon cloud blind spots may obscure ground changes."
            )

    raw_scene_ndvi_mean = (
        scene_ndvi_mean if scene_ndvi_mean is not None else base.get("scene_ndvi_mean")
    )
    resolved_scene_ndvi_mean: float | None = None
    if raw_scene_ndvi_mean is not None and not isinstance(raw_scene_ndvi_mean, bool):
        try:
            parsed_ndvi = float(raw_scene_ndvi_mean)
        except (TypeError, ValueError):
            parsed_ndvi = None
        if parsed_ndvi is not None and math.isfinite(parsed_ndvi):
            resolved_scene_ndvi_mean = round(parsed_ndvi, 4)

    metadata: dict[str, Any] = {
        **base,
        "selected_source": selected_source,
        "imagery_mode": imagery_mode,
        "fallback_used": fallback_used,
        "fallback_reasons": fallback_reasons,
        "quality_warnings": quality_warnings,
        "usable_coverage_pct": resolved_usable_pct,
        "low_usable_coverage": low_usable_coverage,
    }
    if resolved_scene_ndvi_mean is not None:
        metadata["scene_ndvi_mean"] = resolved_scene_ndvi_mean
    else:
        metadata.pop("scene_ndvi_mean", None)
    if clip_to_watershed is not None:
        metadata["watershed_clipped"] = bool(clip_to_watershed)
    if geometry_mode is not None:
        metadata["geometry_mode"] = geometry_mode
    if candidate_count_before_cap is not None:
        metadata["candidate_count_before_cap"] = int(candidate_count_before_cap)
    if candidate_count_persisted is not None:
        metadata["candidate_count_persisted"] = int(candidate_count_persisted)
    if deduplication_stats is not None:
        metadata["deduplicated_suppressed_count"] = int(
            deduplication_stats.get("deduplicated_suppressed_count", 0)
        )
        metadata["deduplicated_active_suppressed_count"] = int(
            deduplication_stats.get("deduplicated_active_suppressed_count", 0)
        )
        metadata["deduplicated_dismissed_suppressed_count"] = int(
            deduplication_stats.get("deduplicated_dismissed_suppressed_count", 0)
        )
        metadata["deduplicated_reopened_worsened_count"] = int(
            deduplication_stats.get("deduplicated_reopened_worsened_count", 0)
        )
    if reservoir_mask_applied is not None:
        metadata["reservoir_mask_applied"] = bool(reservoir_mask_applied)
    if reservoir_mask_source is not None:
        metadata["reservoir_mask_source"] = reservoir_mask_source
    if historical_raster_path is not None and str(historical_raster_path).strip():
        metadata["historical_raster_path"] = str(historical_raster_path)
    return metadata


def read_scene_metadata(raster_ref: str | None, source: str | None = None) -> dict[str, Any]:
    """Return normalized quality/fallback metadata for a persisted scene."""
    raw = _read_raw_scene_metadata(raster_ref)
    src_norm = (source or "").strip().lower()
    if raw is None and src_norm != "landsat":
        return {
            "fallback_used": False,
            "imagery_mode": None,
            "quality_warnings": [],
            "usable_coverage_pct": None,
            "low_usable_coverage": False,
            "scene_ndvi_mean": None,
            "processing_metadata": None,
        }
    resolved = build_scene_processing_metadata(source or "", scene_metadata=raw)
    return {
        "fallback_used": bool(resolved["fallback_used"]),
        "imagery_mode": resolved.get("imagery_mode"),
        "quality_warnings": list(resolved.get("quality_warnings") or []),
        "usable_coverage_pct": resolved.get("usable_coverage_pct"),
        "low_usable_coverage": bool(resolved.get("low_usable_coverage", False)),
        "scene_ndvi_mean": resolved.get("scene_ndvi_mean"),
        "processing_metadata": resolved,
    }


def _resolve_watershed_polygon(db: Session | None = None):
    """Load the Angat Watershed polygon from DB or ingestion constants."""
    from shapely.geometry import Polygon

    if db is not None:
        try:
            boundary = db.query(WatershedBoundary).first()
            if boundary is not None and boundary.geometry is not None:
                geom = to_shape(boundary.geometry)
                if not geom.is_valid:
                    geom = geom.buffer(0)
                if not geom.is_empty:
                    return geom
        except Exception as exc:
            logger.warning(
                "Failed to load watershed_boundary from DB; using constant polygon: %s",
                exc,
            )

    _ensure_ml_importable()
    from ingestion.angat_watershed import ANGAT_WATERSHED_COORDINATES

    return Polygon(ANGAT_WATERSHED_COORDINATES)


def upsert_watershed_boundary(db: Session) -> WatershedBoundary:
    """Idempotently seed or update the official Angat Proclamation boundary."""
    from shapely.geometry import Polygon

    _ensure_ml_importable()
    from ingestion.angat_watershed import ANGAT_WATERSHED_COORDINATES

    poly = Polygon(ANGAT_WATERSHED_COORDINATES)
    geom = from_shape(poly, srid=4326)
    municipalities = [
        Municipality.NORZAGARAY,
        Municipality.DRT,
        Municipality.SAN_JOSE_DEL_MONTE,
    ]
    proclamation = "Proclamation No. 391, s. 1968 (amended by Proc. No. 712, s. 1991)"

    boundary = db.query(WatershedBoundary).first()
    if boundary is None:
        boundary = WatershedBoundary(
            geometry=geom,
            proclamation_ref=proclamation,
            municipality=municipalities,
        )
        db.add(boundary)
    else:
        boundary.geometry = geom
        boundary.proclamation_ref = proclamation
        boundary.municipality = municipalities
    db.commit()
    db.refresh(boundary)
    return boundary


def upsert_municipality_boundaries(db: Session) -> list[MunicipalityBoundary]:
    """Idempotently seed or update Angat LGU boundary polygons."""
    from shapely.geometry import Polygon

    _ensure_ml_importable()
    from ingestion.angat_watershed import MUNICIPALITY_BOUNDARY_SPECS

    persisted: list[MunicipalityBoundary] = []
    for key, spec in MUNICIPALITY_BOUNDARY_SPECS.items():
        mun_enum = Municipality(key)
        poly = Polygon(spec["coordinates"])
        geom = from_shape(poly, srid=4326)
        name = str(spec["name"])

        existing = (
            db.query(MunicipalityBoundary)
            .filter(MunicipalityBoundary.municipality == mun_enum)
            .first()
        )
        if existing is None:
            row = MunicipalityBoundary(
                municipality=mun_enum,
                name=name,
                geometry=geom,
            )
            db.add(row)
            persisted.append(row)
        else:
            existing.name = name
            existing.geometry = geom
            persisted.append(existing)

    db.commit()
    for row in persisted:
        db.refresh(row)
    return persisted


def bootstrap_reference_boundaries(
    db: Session,
) -> tuple[WatershedBoundary, list[MunicipalityBoundary]]:
    """Idempotently bootstrap watershed_boundary, municipality_boundaries, and corridors."""
    from app.services.spatial_utils import upsert_access_corridors

    watershed = upsert_watershed_boundary(db)
    municipalities = upsert_municipality_boundaries(db)
    upsert_access_corridors(db)
    return watershed, municipalities


def resolve_event_municipality(db: Session, geometry_wkt: str) -> Municipality:
    """Resolve the municipality polygon with largest spatial intersection for an event."""
    try:
        event_geom = wkt.loads(geometry_wkt)
    except Exception as exc:
        logger.warning("Failed to parse event geometry WKT for routing: %s", exc)
        return Municipality.NORZAGARAY

    if event_geom is None or event_geom.is_empty:
        return Municipality.NORZAGARAY
    if not event_geom.is_valid:
        event_geom = event_geom.buffer(0)
    if event_geom.is_empty:
        return Municipality.NORZAGARAY

    def _pick_best(candidates: Sequence[tuple[Municipality, Any]]) -> Municipality | None:
        best_mun: Municipality | None = None
        best_area = -1.0
        best_dist = float("inf")
        centroid = event_geom.centroid
        for mun, poly in candidates:
            if poly is None or poly.is_empty:
                continue
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not event_geom.intersects(poly):
                continue
            area = float(event_geom.intersection(poly).area)
            dist = float(centroid.distance(poly))
            if area > best_area or (area == best_area and dist < best_dist):
                best_area = area
                best_dist = dist
                best_mun = mun
        return best_mun

    has_db_boundaries = False
    try:
        candidate_shape = from_shape(event_geom, srid=4326)
        db_rows = (
            db.query(MunicipalityBoundary)
            .filter(func.ST_Intersects(MunicipalityBoundary.geometry, candidate_shape))
            .all()
        )
        if db_rows:
            parsed: list[tuple[Municipality, Any]] = []
            for row in db_rows:
                mun = (
                    row.municipality
                    if isinstance(row.municipality, Municipality)
                    else Municipality(str(row.municipality).lower())
                )
                parsed.append((mun, to_shape(row.geometry)))
            resolved = _pick_best(parsed)
            if resolved is not None:
                return resolved
        has_db_boundaries = db.query(MunicipalityBoundary.id).first() is not None
    except Exception as exc:
        logger.warning(
            "Spatial municipality lookup failed; falling back to static polygons: %s",
            exc,
        )

    if not has_db_boundaries:
        try:
            from shapely.geometry import Polygon

            _ensure_ml_importable()
            from ingestion.angat_watershed import MUNICIPALITY_BOUNDARIES

            static_candidates = [
                (Municipality(key), Polygon(coords))
                for key, coords in MUNICIPALITY_BOUNDARIES.items()
            ]
            resolved = _pick_best(static_candidates)
            if resolved is not None:
                return resolved
        except Exception as exc:
            logger.warning("Static municipality fallback lookup failed: %s", exc)

    return Municipality.NORZAGARAY


def _build_outside_watershed_mask(raster, watershed_polygon):
    """Return boolean mask where True indicates pixels outside the watershed boundary."""
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    from shapely.geometry import mapping

    geom_geojson = mapping(watershed_polygon)
    if raster.crs is not None:
        geom_geojson = transform_geom("EPSG:4326", raster.crs, geom_geojson)

    return geometry_mask(
        [geom_geojson],
        out_shape=(raster.height, raster.width),
        transform=raster.transform,
        invert=False,
        all_touched=True,
    )


def _ensure_single_polygon(geom):
    """Normalize geometry to a valid non-empty single Polygon for PostGIS storage."""
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty:
        return None
    if geom.geom_type == "Polygon":
        return geom if geom.is_valid and geom.area > 0 else None
    polys = [
        g
        for g in getattr(geom, "geoms", ())
        if g.geom_type == "Polygon" and g.is_valid and not g.is_empty and g.area > 0
    ]
    if not polys:
        return None
    return max(polys, key=lambda g: g.area)


def _candidate_bbox_polygon_wkt(candidate: dict, raster) -> str:
    from rasterio.warp import transform_geom
    from shapely.geometry import box, mapping, shape

    r0, c0, r1, c1 = candidate["bbox_row_col"]
    corners = [
        raster.transform @ (c0, r0),
        raster.transform @ (c1 + 1, r0),
        raster.transform @ (c1 + 1, r1 + 1),
        raster.transform @ (c0, r1 + 1),
    ]
    polygon = box(
        min(x for x, _ in corners),
        min(y for _, y in corners),
        max(x for x, _ in corners),
        max(y for _, y in corners),
    )
    geom = mapping(polygon)
    if raster.crs is not None:
        geom = transform_geom(raster.crs, "EPSG:4326", geom)
    return shape(geom).wkt


def _cluster_polygon_wkt(candidate: dict, raster) -> str:
    """Vectorize a connected cluster of pixels into an EPSG:4326 Polygon WKT."""
    pixel_coords = candidate.get("pixel_coords")
    if not pixel_coords:
        return _candidate_bbox_polygon_wkt(candidate, raster)

    import numpy as np
    from rasterio.features import shapes
    from rasterio.warp import transform_geom
    from rasterio.windows import Window
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union

    try:
        bounded = [
            (int(r), int(c))
            for r, c in pixel_coords
            if 0 <= int(r) < raster.height and 0 <= int(c) < raster.width
        ]
        if not bounded:
            return _candidate_bbox_polygon_wkt(candidate, raster)

        r0 = min(r for r, _ in bounded)
        r1 = max(r for r, _ in bounded)
        c0 = min(c for _, c in bounded)
        c1 = max(c for _, c in bounded)

        cluster_mask = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=np.uint8)
        rs = np.asarray([r - r0 for r, _ in bounded], dtype=np.intp)
        cs = np.asarray([c - c0 for _, c in bounded], dtype=np.intp)
        cluster_mask[rs, cs] = 1

        window = Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)
        win_transform = raster.window_transform(window)
        parts = [
            shape(geom_dict)
            for geom_dict, val in shapes(
                cluster_mask,
                mask=(cluster_mask == 1),
                connectivity=4,
                transform=win_transform,
            )
            if val == 1
        ]
        merged = unary_union(parts) if parts else None
        if merged is None or merged.is_empty:
            return _candidate_bbox_polygon_wkt(candidate, raster)
        if not merged.is_valid:
            merged = merged.buffer(0)

        geom_geojson = mapping(merged)
        if raster.crs is not None:
            geom_geojson = transform_geom(raster.crs, "EPSG:4326", geom_geojson)
        wgs84_poly = _ensure_single_polygon(shape(geom_geojson))
        if wgs84_poly is None:
            return _candidate_bbox_polygon_wkt(candidate, raster)

        min_x, min_y, max_x, max_y = wgs84_poly.bounds
        tol = min(0.000045, max(max_x - min_x, max_y - min_y) * 0.05)
        if tol > 0:
            simplified = _ensure_single_polygon(
                wgs84_poly.simplify(tol, preserve_topology=True)
            )
            if simplified is not None:
                wgs84_poly = simplified
        return wgs84_poly.wkt
    except Exception as exc:
        logger.warning("Falling back to candidate bbox geometry: %s", exc)
        return _candidate_bbox_polygon_wkt(candidate, raster)


def persist_downloaded_scene(
    db: Session,
    *,
    raster_path: str,
    capture_date: datetime,
    source: str,
    cloud_cover_pct: float,
    historical_raster_path: str | None = None,
    historical_source: str | None = None,
    min_pixel_area: int = 20,
    min_confidence: float = 0.6,
    max_candidates: int = 100,
    rf_threshold: float = 0.840,
    rf_model_path: str | None = None,
    correlate_alerts: bool = True,
    clip_to_watershed: bool = True,
    scene_metadata: dict[str, Any] | None = None,
    historical_metadata: dict[str, Any] | None = None,
    water_mask_path: str | Path | None = None,
    date_start: str | None = None,
    date_end: str | None = None,
    historical_date_start: str | None = None,
    historical_date_end: str | None = None,
    compound_signals: dict[str, Any] | None = None,
    enrich_compound_signals: bool = False,
    render_evidence: bool = True,
    ee_module: Any | None = None,
) -> NdviScene:
    """Run the detector on a downloaded six-band raster and persist results.

    The downloader requests bands in the order expected by the ML pipeline:
    blue, green, red, NIR, SWIR1, SWIR2. A historical raster is optional; no
    NDVI delta is invented when it is absent. Detections are clipped to the
    Angat Watershed boundary when ``clip_to_watershed`` is True while keeping
    full-scene NDVI and change-map rasters intact, and each cluster's pixel
    footprint is vectorized into a WGS84 polygon before persistence.
    """
    import numpy as np
    import rasterio
    from rasterio.warp import transform_bounds
    from shapely.geometry import box

    _ensure_ml_importable()
    from pipeline import process_scene

    effective_scene_meta = scene_metadata
    if effective_scene_meta is None:
        existing_meta = _read_raw_scene_metadata(str(raster_path))
        if existing_meta is not None:
            effective_scene_meta = existing_meta

    has_historical_context = (
        historical_raster_path is not None
        or historical_metadata is not None
        or historical_source is not None
    )
    resolved_historical_source = (
        (historical_source or "").strip().lower()
        or str(
            (historical_metadata or {}).get("selected_source")
            or (historical_metadata or {}).get("source")
            or ""
        ).strip().lower()
    )
    qa_historical_source = resolved_historical_source or source

    with rasterio.open(raster_path) as raster:
        if raster.count < 6:
            raise ValueError("downloaded raster must contain at least six ML bands")
        scene_stack = raster.read(list(range(1, 7))).astype(np.float32)
        qa_mask = _read_qa_mask(raster, source)
        historical_stack, historical_qa_mask = _read_historical_stack_and_qa(
            historical_raster_path,
            qa_historical_source,
            reference_raster=raster,
        )
        effective_qa_mask = (
            qa_mask | historical_qa_mask
            if historical_qa_mask is not None
            else qa_mask
        )
        pixel_size_m = _estimate_pixel_size_m(raster, source)
        resolved_water_mask = _resolve_water_mask_path(
            raster=raster,
            water_mask_path=water_mask_path,
        )
        reservoir_mask_source = (
            "jrc_gsw_max_extent"
            if resolved_water_mask is not None
            else "spectral_ndwi_shoreline_buffer"
        )
        exclusion_mask = _build_candidate_exclusion_mask(
            scene_stack,
            historical_stack,
            raster=raster,
            water_mask_path=water_mask_path,
            pixel_size_m=pixel_size_m,
        )
        watershed_poly = _resolve_watershed_polygon(db)
        outside_watershed = _build_outside_watershed_mask(raster, watershed_poly)
        if clip_to_watershed:
            exclusion_mask = (
                exclusion_mask | outside_watershed
                if exclusion_mask is not None
                else outside_watershed
            )
        from ingestion.fetch_scenes import compute_usable_coverage_pct

        usable_mask = (~effective_qa_mask) & np.all(np.isfinite(scene_stack), axis=0)
        usable_coverage_pct = compute_usable_coverage_pct(
            usable_mask,
            region_mask=~outside_watershed,
        )
        stage1_ndvi_threshold = 0.80 if historical_stack is not None else 0.35
        stage1_delta_threshold = -0.10 if historical_stack is not None else -0.15
        effective_min_pixel_area = (
            max(1, math.ceil((int(min_pixel_area) * 100.0) / (pixel_size_m ** 2)))
            if pixel_size_m > 10.0
            else int(min_pixel_area)
        )
        result = process_scene(
            scene_stack,
            qa_mask,
            historical_stack=historical_stack,
            ndvi_threshold=stage1_ndvi_threshold,
            delta_threshold=stage1_delta_threshold,
            min_pixel_area=effective_min_pixel_area,
            historical_qa_mask=historical_qa_mask,
            candidate_exclusion_mask=exclusion_mask,
            pixel_size_m=pixel_size_m,
        )
        _write_derived_rasters(
            raster,
            raster_path,
            scene_stack,
            result["ndvi"],
            result["delta_ndvi"],
        )
        ndvi_arr = np.asarray(result["ndvi"], dtype=np.float32)
        in_watershed_valid = usable_mask & (~outside_watershed) & np.isfinite(ndvi_arr)
        if np.any(in_watershed_valid):
            scene_ndvi_mean: float | None = round(float(np.mean(ndvi_arr[in_watershed_valid])), 4)
        else:
            finite_ndvi = ndvi_arr[np.isfinite(ndvi_arr)]
            scene_ndvi_mean = (
                round(float(np.mean(finite_ndvi)), 4) if finite_ndvi.size > 0 else None
            )
        preliminary_metadata = build_scene_processing_metadata(
            source=source,
            scene_metadata=effective_scene_meta,
            historical_metadata=historical_metadata,
            historical_source=(
                resolved_historical_source or (source if has_historical_context else None)
            ),
            historical_raster_path=historical_raster_path,
            clip_to_watershed=clip_to_watershed,
            geometry_mode="cluster_polygon",
            reservoir_mask_applied=True,
            reservoir_mask_source=reservoir_mask_source,
            usable_coverage_pct=usable_coverage_pct,
            scene_ndvi_mean=scene_ndvi_mean,
        )
        candidates = result["candidates"]
        if historical_stack is not None:
            snapshot_source = preliminary_metadata.get("selected_source") or source
            snapshot_historical_source = (
                preliminary_metadata.get("historical_source") or qa_historical_source
            )
            snapshot_imagery_mode = preliminary_metadata.get("imagery_mode")
            snapshot_fallback_used = bool(preliminary_metadata.get("fallback_used", False))
            rf_model = _load_temporal_rf_model(rf_model_path)
            if rf_model is not None:
                candidates = score_candidate_patches(
                    candidates,
                    scene_stack,
                    historical_stack,
                    rf_model,
                    rf_threshold=rf_threshold,
                    qa_mask=effective_qa_mask,
                    source=snapshot_source,
                    historical_source=snapshot_historical_source,
                    imagery_mode=snapshot_imagery_mode,
                    fallback_used=snapshot_fallback_used,
                    usable_coverage_pct=usable_coverage_pct,
                )
            else:
                candidates = attach_candidate_feature_snapshots(
                    candidates,
                    scene_stack,
                    historical_stack,
                    qa_mask=effective_qa_mask,
                    rf_threshold=rf_threshold,
                    source=snapshot_source,
                    historical_source=snapshot_historical_source,
                    imagery_mode=snapshot_imagery_mode,
                    fallback_used=snapshot_fallback_used,
                    usable_coverage_pct=usable_coverage_pct,
                )

        candidates = [
            candidate
            for candidate in candidates
            if candidate["confidence_score"] >= min_confidence
        ]
        candidate_count_before_cap = len(candidates)
        candidates.sort(
            key=lambda candidate: (
                1 if candidate.get("detector_layer") == DetectorLayer.BOTH.value else 0,
                candidate["confidence_score"],
                candidate["hectares_estimate"],
            ),
            reverse=True,
        )
        candidates = candidates[:max_candidates]
        src_crs = raster.crs or "EPSG:4326"
        bounds = transform_bounds(src_crs, "EPSG:4326", *raster.bounds)
        scene_geometry = box(*bounds).wkt
        candidate_geometries = [
            _cluster_polygon_wkt(candidate, raster) for candidate in candidates
        ]

        resolved_signals = compound_signals
        if resolved_signals is None and candidates:
            from ingestion.fetch_scenes import (
                _read_json_sidecar,
                compound_signals_sidecar_path,
                enrich_scene_compound_signals,
            )

            sidecar_path = compound_signals_sidecar_path(raster_path)
            dem_cache = Path(raster_path).parent / "angat_copernicus_dem.tif"
            cached_sidecar = _read_json_sidecar(sidecar_path)
            if (
                cached_sidecar is not None
                and isinstance(cached_sidecar.get("candidates"), list)
                and len(cached_sidecar["candidates"]) == len(candidates)
            ):
                resolved_signals = cached_sidecar
            elif ee_module is not None or enrich_compound_signals:
                try:
                    resolved_signals = enrich_scene_compound_signals(
                        candidate_geometries,
                        capture_date=capture_date,
                        date_start=date_start,
                        date_end=date_end,
                        historical_date_start=historical_date_start,
                        historical_date_end=historical_date_end,
                        cache_path=sidecar_path,
                        dem_cache_path=dem_cache if dem_cache.is_file() else None,
                        ee_module=ee_module,
                    )
                except Exception as exc:
                    logger.warning(
                        "Stage 4 compound signal enrichment unavailable for %s: %s",
                        raster_path,
                        exc,
                    )
                    resolved_signals = None

        signal_rows = (
            resolved_signals.get("candidates")
            if isinstance(resolved_signals, dict)
            and isinstance(resolved_signals.get("candidates"), list)
            else []
        )
        watershed_precip = (
            resolved_signals.get("watershed_precipitation")
            if isinstance(resolved_signals, dict)
            and isinstance(resolved_signals.get("watershed_precipitation"), dict)
            else {}
        )
        for idx, candidate in enumerate(candidates):
            sig = signal_rows[idx] if idx < len(signal_rows) and isinstance(signal_rows[idx], dict) else {}
            elev_val = sig.get("elevation_m")
            slope_val = sig.get("slope_deg")
            rain7_val = sig.get("rainfall_7d_mm", watershed_precip.get("rainfall_7d_mm"))
            rain30_val = sig.get("rainfall_30d_mm", watershed_precip.get("rainfall_30d_mm"))
            fire_val = sig.get("thermal_hotspot_detected")
            drift_val = sig.get("embedding_drift_score")
            sar_val = sig.get("sar_delta_vh_db")

            candidate["elevation_m"] = float(elev_val) if elev_val is not None else None
            candidate["slope_deg"] = float(slope_val) if slope_val is not None else None
            candidate["rainfall_7d_mm"] = float(rain7_val) if rain7_val is not None else None
            candidate["rainfall_30d_mm"] = float(rain30_val) if rain30_val is not None else None
            candidate["thermal_hotspot_detected"] = bool(fire_val) if fire_val is not None else None
            candidate["embedding_drift_score"] = float(drift_val) if drift_val is not None else None
            candidate["compound_hazard_score"] = compute_compound_hazard_score(
                hectares_lost=float(candidate["hectares_estimate"]),
                slope_deg=candidate["slope_deg"],
                rainfall_7d_mm=candidate["rainfall_7d_mm"],
            )
            likely_driver, driver_rationale = classify_disturbance_driver(
                slope_deg=candidate["slope_deg"],
                rainfall_7d_mm=candidate["rainfall_7d_mm"],
                rainfall_30d_mm=candidate["rainfall_30d_mm"],
                thermal_hotspot_detected=candidate["thermal_hotspot_detected"],
                sar_delta_vh_db=float(sar_val) if sar_val is not None else None,
            )
            snapshot = candidate.get("feature_snapshot")
            snapshot_dict = dict(snapshot) if isinstance(snapshot, dict) else {}
            snapshot_dict["likely_driver"] = likely_driver
            snapshot_dict["driver_rationale"] = driver_rationale
            if sar_val is not None:
                snapshot_dict["sar_delta_vh_db"] = float(sar_val)
            candidate["feature_snapshot"] = snapshot_dict

        dedup_stats: dict[str, int] = {}
        persisted_records: list[tuple[DegradationEvent, dict[str, Any], str]] = []
        scene = persist_scene_result(
            db,
            capture_date=capture_date,
            source=source,
            cloud_cover_pct=cloud_cover_pct,
            raster_ref=str(raster_path),
            scene_geometry_wkt=scene_geometry,
            candidates=candidates,
            candidate_geometries_wkt=candidate_geometries,
            correlate_alerts=correlate_alerts,
            dedup_stats=dedup_stats,
            persisted_records=persisted_records,
        )

        if render_evidence and persisted_records:
            evidence_updated = False
            for persisted_event, cand_item, geom_wkt in persisted_records:
                evidence_path = resolve_evidence_output_path(raster_path, persisted_event.id)
                rendered_path = render_event_evidence_card(
                    raster=raster,
                    scene_stack=scene_stack,
                    historical_stack=historical_stack,
                    candidate=cand_item,
                    geometry_wkt=geom_wkt,
                    output_path=evidence_path,
                    delta_ndvi=result.get("delta_ndvi"),
                )
                if rendered_path:
                    persisted_event.evidence_image_path = rendered_path
                    evidence_updated = True
            if evidence_updated:
                saved_dedup = getattr(scene, "_dedup_stats", None)
                db.commit()
                db.refresh(scene)
                if saved_dedup is not None:
                    scene._dedup_stats = saved_dedup

    persisted_count = (
        dedup_stats["candidate_count_persisted"]
        if "candidate_count_persisted" in dedup_stats
        else len(scene.events)
    )
    processing_summary = build_scene_processing_metadata(
        source=source,
        scene_metadata=effective_scene_meta,
        historical_metadata=historical_metadata,
        historical_source=(
            resolved_historical_source or (source if has_historical_context else None)
        ),
        historical_raster_path=historical_raster_path,
        clip_to_watershed=clip_to_watershed,
        geometry_mode="cluster_polygon",
        candidate_count_before_cap=candidate_count_before_cap,
        candidate_count_persisted=persisted_count,
        deduplication_stats=dedup_stats if dedup_stats else None,
        reservoir_mask_applied=True,
        reservoir_mask_source=reservoir_mask_source,
        usable_coverage_pct=usable_coverage_pct,
        scene_ndvi_mean=scene_ndvi_mean,
    )
    processing_summary["compound_hazard_co_occurrence_note"] = COMPOUND_HAZARD_CO_OCCURRENCE_NOTE
    _write_scene_metadata(str(raster_path), processing_summary)
    return scene


def _dilate_mask(mask, radius_px: int = 2):
    """Expand True regions by a Chebyshev radius to suppress cloud/shadow halos."""
    import numpy as np

    if radius_px <= 0 or not np.any(mask):
        return mask
    rows, cols = mask.shape
    out = mask.copy()
    for dr in range(-radius_px, radius_px + 1):
        for dc in range(-radius_px, radius_px + 1):
            if dr == 0 and dc == 0:
                continue
            r_src0, r_src1 = max(0, -dr), min(rows, rows - dr)
            c_src0, c_src1 = max(0, -dc), min(cols, cols - dc)
            r_dst0, r_dst1 = max(0, dr), min(rows, rows + dr)
            c_dst0, c_dst1 = max(0, dc), min(cols, cols + dc)
            if r_src0 < r_src1 and c_src0 < c_src1:
                out[r_dst0:r_dst1, c_dst0:c_dst1] |= mask[r_src0:r_src1, c_src0:c_src1]
    return out


def classify_disturbance_driver(
    *,
    slope_deg: float | None = None,
    rainfall_7d_mm: float | None = None,
    rainfall_30d_mm: float | None = None,
    thermal_hotspot_detected: bool | None = None,
    sar_delta_vh_db: float | None = None,
) -> tuple[str, str]:
    """Classify likely disturbance driver from co-occurring terrain, rainfall, fire, and SAR signals."""
    sar_corroborated = (
        sar_delta_vh_db is not None
        and not isinstance(sar_delta_vh_db, bool)
        and math.isfinite(float(sar_delta_vh_db))
        and float(sar_delta_vh_db) <= -1.5
    )
    sar_suffix = (
        f" Corroborated by Sentinel-1 SAR VH backscatter drop ({float(sar_delta_vh_db):.2f} dB)."
        if sar_corroborated
        else ""
    )
    if thermal_hotspot_detected is True:
        return (
            "kaingin_or_fire_suspected",
            "Active FIRMS thermal hotspot co-occurred with canopy loss (triage heuristic, not causal proof)."
            + sar_suffix,
        )
    if (
        slope_deg is not None
        and math.isfinite(float(slope_deg))
        and float(slope_deg) >= 30.0
        and (
            (
                rainfall_7d_mm is not None
                and math.isfinite(float(rainfall_7d_mm))
                and float(rainfall_7d_mm) >= 100.0
            )
            or (
                rainfall_30d_mm is not None
                and math.isfinite(float(rainfall_30d_mm))
                and float(rainfall_30d_mm) >= 300.0
            )
        )
    ):
        return (
            "landslide_or_storm_suspected",
            "Steep terrain (>=30 deg) with heavy antecedent rainfall co-occurred with canopy loss (triage heuristic, not causal proof)."
            + sar_suffix,
        )
    return (
        "clearing_or_logging_suspected",
        "Canopy loss without co-occurring fire hotspot or extreme steep-slope storm rainfall (triage heuristic, requires field verification)."
        + sar_suffix,
    )


def _qa_array_to_mask(qa, source: str, *, cloud_buffer_px: int = 2):
    import numpy as np

    if source.lower() == "sentinel-2":
        # Dilate cloud & cloud-shadow classes (3, 8, 9, 10) to avoid edge halos;
        # keep water/no-data/saturated/snow un-dilated so shorelines stay crisp.
        cloud_shadow = _dilate_mask(np.isin(qa, [3, 8, 9, 10]), radius_px=cloud_buffer_px)
        static_invalid = np.isin(qa, [0, 1, 2, 6, 7, 11]) | (~np.isfinite(qa))
        return cloud_shadow | static_invalid
    # Float32 rasters exported via GEE .toFloat() store QA_PIXEL as floats;
    # cast to int64 before bitmasking and treat NaNs as Fill (bit 0 = 1).
    qa_int = np.rint(np.nan_to_num(qa, nan=1.0)).astype(np.int64)
    cloud_shadow = _dilate_mask(
        ((qa_int & (1 << 1)) != 0)
        | ((qa_int & (1 << 2)) != 0)
        | ((qa_int & (1 << 3)) != 0)
        | ((qa_int & (1 << 4)) != 0),
        radius_px=cloud_buffer_px,
    )
    static_invalid = ((qa_int & (1 << 0)) != 0) | ((qa_int & (1 << 5)) != 0)
    return cloud_shadow | static_invalid


def _read_qa_mask(raster, source: str, *, cloud_buffer_px: int = 2):
    import numpy as np

    if raster.count < 7:
        return np.zeros((raster.height, raster.width), dtype=bool)
    qa = raster.read(7)
    return _qa_array_to_mask(qa, source, cloud_buffer_px=cloud_buffer_px)


def _read_historical_stack(raster_path: str | None):
    stack, _ = _read_historical_stack_and_qa(raster_path, "sentinel-2")
    return stack


def _read_historical_stack_and_qa(
    raster_path: str | None,
    source: str,
    reference_raster: Any | None = None,
):
    if raster_path is None:
        return None, None
    import numpy as np
    import rasterio

    with rasterio.open(raster_path) as raster:
        if raster.count < 6:
            raise ValueError("historical raster must contain at least six ML bands")
        stack = raster.read(list(range(1, 7))).astype(np.float32)

        needs_reproject = False
        if reference_raster is not None:
            ref_h = getattr(reference_raster, "height", None)
            ref_w = getattr(reference_raster, "width", None)
            ref_transform = getattr(reference_raster, "transform", None)
            ref_crs = getattr(reference_raster, "crs", None)
            grid_differs = (
                (raster.height, raster.width) != (ref_h, ref_w)
                or raster.transform != ref_transform
                or raster.crs != ref_crs
            )
            if grid_differs:
                if (
                    raster.crs is not None
                    and raster.transform is not None
                    and ref_crs is not None
                    and ref_transform is not None
                ):
                    needs_reproject = True
                else:
                    logger.warning(
                        "Cannot reproject historical raster %s onto reference grid without CRS/transform",
                        raster_path,
                    )

        if needs_reproject:
            from rasterio.enums import Resampling
            from rasterio.warp import reproject

            dst_h = int(reference_raster.height)
            dst_w = int(reference_raster.width)
            aligned_stack = np.zeros((6, dst_h, dst_w), dtype=np.float32)
            src_nodata = raster.nodata if raster.nodata is not None else np.nan
            reproject(
                source=stack,
                destination=aligned_stack,
                src_transform=raster.transform,
                src_crs=raster.crs,
                dst_transform=reference_raster.transform,
                dst_crs=reference_raster.crs,
                src_nodata=src_nodata,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            stack = aligned_stack

            if raster.count >= 7:
                qa_raw = raster.read(7).astype(np.float32)
                aligned_qa = np.zeros((dst_h, dst_w), dtype=np.float32)
                qa_invalid_nodata = 0.0 if source.lower() == "sentinel-2" else 1.0
                reproject(
                    source=qa_raw,
                    destination=aligned_qa,
                    src_transform=raster.transform,
                    src_crs=raster.crs,
                    dst_transform=reference_raster.transform,
                    dst_crs=reference_raster.crs,
                    src_nodata=np.nan,
                    dst_nodata=qa_invalid_nodata,
                    resampling=Resampling.nearest,
                )
                qa_mask = _qa_array_to_mask(aligned_qa, source)
            else:
                qa_mask = None
            return stack, qa_mask

        qa_mask = _read_qa_mask(raster, source) if raster.count >= 7 else None
        return stack, qa_mask


def persist_mock_scene_result(db: Session, *, seed: int = 42) -> NdviScene:
    """Run the local ML pipeline on synthetic data and persist its events.

    This is deterministic so development can verify database wiring before
    GEE credentials and reviewed labels are available.
    """
    from datetime import datetime, timezone

    from shapely.geometry import box

    from ml.pipeline import build_mock_scene, process_scene

    current, historical, qa_mask = build_mock_scene(seed)
    result = process_scene(
        current,
        qa_mask,
        historical_stack=historical,
        min_pixel_area=6,
    )
    geometries = []
    for candidate in result["candidates"]:
        r0, c0, r1, c1 = candidate["bbox_row_col"]
        geometries.append(box(c0 / 32, r0 / 32, (c1 + 1) / 32, (r1 + 1) / 32).wkt)

    return persist_scene_result(
        db,
        capture_date=datetime.now(timezone.utc).replace(tzinfo=None),
        source="mock",
        cloud_cover_pct=0.0,
        raster_ref=f"mock://scene-{seed}",
        scene_geometry_wkt="POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
        candidates=result["candidates"],
        candidate_geometries_wkt=geometries,
    )


def _write_derived_rasters(raster, raster_path: str, scene_stack, ndvi, delta_ndvi) -> None:
    """Persist frontend-ready single-band and RGB GeoTIFF sidecars."""
    import numpy as np
    import rasterio

    profile = raster.profile.copy()
    profile.update(count=1, dtype="float32", nodata=np.nan, compress="deflate")
    with rasterio.open(f"{raster_path}.ndvi.tif", "w", **profile) as output:
        output.write(np.asarray(ndvi, dtype=np.float32), 1)

    rgb_profile = raster.profile.copy()
    rgb_profile.update(count=3, dtype="float32", nodata=None, compress="deflate")
    with rasterio.open(f"{raster_path}.true-color.tif", "w", **rgb_profile) as output:
        output.write(np.asarray(scene_stack[[2, 1, 0]], dtype=np.float32))

    if delta_ndvi is not None:
        with rasterio.open(f"{raster_path}.change-map.tif", "w", **profile) as output:
            output.write(np.asarray(delta_ndvi, dtype=np.float32), 1)


def _normalize_capture_date(capture_date: datetime) -> datetime:
    if capture_date.tzinfo is not None:
        return capture_date.astimezone(timezone.utc).replace(tzinfo=None)
    return capture_date


def _check_spatial_deduplication(
    db: Session,
    *,
    scene_id: int,
    capture_date: datetime,
    geometry_wkt: str,
    candidate_delta_ndvi: float,
) -> tuple[str, str | None]:
    """Evaluate cross-scene overlap against recent DegradationEvent rows.

    Returns ``("suppress", reason)`` if a duplicate within 60 days (IoU > 0.30)
    should be suppressed, or ``("persist", note)`` if it should be inserted.
    """
    try:
        candidate_poly = wkt.loads(geometry_wkt)
    except Exception as exc:
        logger.warning("Skipping deduplication for unparseable WKT: %s", exc)
        return "persist", None

    if candidate_poly is None or candidate_poly.is_empty:
        return "persist", None
    if not candidate_poly.is_valid:
        candidate_poly = candidate_poly.buffer(0)
    if candidate_poly.is_empty:
        return "persist", None

    window_start = capture_date - timedelta(days=DEDUPLICATION_WINDOW_DAYS)
    window_end = capture_date + timedelta(days=1)
    candidate_shape = from_shape(candidate_poly, srid=4326)

    overlapping = (
        db.query(DegradationEvent)
        .join(NdviScene, DegradationEvent.scene_id == NdviScene.id)
        .filter(
            NdviScene.id != scene_id,
            NdviScene.capture_date >= window_start,
            NdviScene.capture_date <= window_end,
            func.ST_Intersects(DegradationEvent.geometry, candidate_shape),
        )
        .all()
    )

    dismissed_suppress = False
    reopened_worsened = False
    for existing_event in overlapping:
        existing_poly = to_shape(existing_event.geometry)
        if existing_poly is None or existing_poly.is_empty:
            continue
        if not existing_poly.is_valid:
            existing_poly = existing_poly.buffer(0)
        if existing_poly.is_empty:
            continue

        union_area = float(candidate_poly.union(existing_poly).area)
        if union_area <= 0.0:
            continue
        intersection_area = float(candidate_poly.intersection(existing_poly).area)
        iou = intersection_area / union_area
        if iou <= DEDUPLICATION_IOU_THRESHOLD:
            continue

        status = (
            existing_event.status
            if isinstance(existing_event.status, EventStatus)
            else EventStatus(str(existing_event.status).lower())
        )
        if status in {
            EventStatus.NEW,
            EventStatus.UNDER_REVIEW,
            EventStatus.CONFIRMED,
        }:
            return "suppress", "active"

        if status in {EventStatus.FALSE_POSITIVE, EventStatus.DISMISSED}:
            existing_delta = float(existing_event.ndvi_delta)
            worsened = (
                existing_delta - float(candidate_delta_ndvi)
                >= WORSENING_DELTA_NDVI_STEP - 1e-6
            )
            if not worsened:
                dismissed_suppress = True
            else:
                reopened_worsened = True

    if dismissed_suppress:
        return "suppress", "dismissed"
    if reopened_worsened:
        return "persist", "reopened_worsened"
    return "persist", None


def persist_scene_result(
    db: Session,
    *,
    capture_date: datetime,
    source: str,
    cloud_cover_pct: float,
    raster_ref: str,
    scene_geometry_wkt: str,
    candidates: Iterable[dict] = (),
    candidate_geometries_wkt: Sequence[str] | None = None,
    correlate_alerts: bool = True,
    dedup_stats: dict[str, int] | None = None,
    persisted_records: list[tuple[DegradationEvent, dict[str, Any], str]] | None = None,
) -> NdviScene:
    """Persist a processed scene and optional detector results.

    ``raster_ref`` points to object/file storage; NDVI pixels are not stuffed
    into a relational row. Candidate geometries must be supplied by the raster
    georeferencing step because row/column bounding boxes alone are not GIS
    polygons.
    """
    existing = (
        db.query(NdviScene)
        .filter(NdviScene.source == source, NdviScene.raster_ref == raster_ref)
        .first()
    )
    if existing is not None:
        return existing

    candidates_list = list(candidates)
    geometries = list(candidate_geometries_wkt or [])
    if geometries and len(geometries) != len(candidates_list):
        raise ValueError("candidate_geometries_wkt must match candidates length")
    if candidates_list and not geometries:
        raise ValueError("georeferenced candidate polygons are required for events")

    normalized_date = _normalize_capture_date(capture_date)
    stats = {
        "deduplicated_suppressed_count": 0,
        "deduplicated_active_suppressed_count": 0,
        "deduplicated_dismissed_suppressed_count": 0,
        "deduplicated_reopened_worsened_count": 0,
        "candidate_count_persisted": 0,
    }

    try:
        scene = NdviScene(
            capture_date=normalized_date,
            source=source,
            cloud_cover_pct=float(cloud_cover_pct),
            geometry=from_shape(wkt.loads(scene_geometry_wkt), srid=4326),
            raster_ref=raster_ref,
            processing_status=ProcessingStatus.COMPLETE,
        )
        db.add(scene)
        db.flush()

        for candidate, geometry_wkt in zip(candidates_list, geometries):
            delta_ndvi_val = float(candidate["delta_ndvi_mean"])
            decision, note = _check_spatial_deduplication(
                db,
                scene_id=scene.id,
                capture_date=normalized_date,
                geometry_wkt=geometry_wkt,
                candidate_delta_ndvi=delta_ndvi_val,
            )
            if decision == "suppress":
                stats["deduplicated_suppressed_count"] += 1
                if note == "active":
                    stats["deduplicated_active_suppressed_count"] += 1
                elif note == "dismissed":
                    stats["deduplicated_dismissed_suppressed_count"] += 1
                continue
            if note == "reopened_worsened":
                stats["deduplicated_reopened_worsened_count"] += 1

            raw_layer = candidate.get("detector_layer", "rule_based")
            if isinstance(raw_layer, DetectorLayer):
                layer = raw_layer
            else:
                layer = DetectorLayer(str(raw_layer).lower())
            slope_val = candidate.get("slope_deg")
            elev_val = candidate.get("elevation_m")
            rain7_val = candidate.get("rainfall_7d_mm")
            rain30_val = candidate.get("rainfall_30d_mm")
            hazard_val = candidate.get("compound_hazard_score")
            if hazard_val is None:
                hazard_val = compute_compound_hazard_score(
                    hectares_lost=float(candidate["hectares_estimate"]),
                    slope_deg=float(slope_val) if slope_val is not None else None,
                    rainfall_7d_mm=float(rain7_val) if rain7_val is not None else None,
                )
            fire_val = candidate.get("thermal_hotspot_detected")
            drift_val = candidate.get("embedding_drift_score")
            evidence_val = candidate.get("evidence_image_path")

            event = DegradationEvent(
                scene_id=scene.id,
                geometry=from_shape(wkt.loads(geometry_wkt), srid=4326),
                hectares_lost=float(candidate["hectares_estimate"]),
                ndvi_delta=delta_ndvi_val,
                detector_layer=layer,
                confidence_score=float(candidate["confidence_score"]),
                status=EventStatus.NEW,
                reviewed=False,
                feature_snapshot=candidate.get("feature_snapshot"),
                slope_deg=float(slope_val) if slope_val is not None else None,
                elevation_m=float(elev_val) if elev_val is not None else None,
                rainfall_7d_mm=float(rain7_val) if rain7_val is not None else None,
                rainfall_30d_mm=float(rain30_val) if rain30_val is not None else None,
                compound_hazard_score=float(hazard_val) if hazard_val is not None else None,
                thermal_hotspot_detected=bool(fire_val) if fire_val is not None else None,
                embedding_drift_score=float(drift_val) if drift_val is not None else None,
                evidence_image_path=str(evidence_val) if evidence_val else None,
            )
            db.add(event)
            db.flush()
            stats["candidate_count_persisted"] += 1
            if persisted_records is not None:
                persisted_records.append((event, candidate, geometry_wkt))

            resolved_municipality = resolve_event_municipality(db, geometry_wkt)
            if correlate_alerts:
                try:
                    from app.services.correlation import correlate_event

                    correlate_event(db, event, resolved_municipality)
                except Exception as exc:
                    logger.warning(
                        "Alert correlation failed for event %s (%s): %s",
                        event.id,
                        resolved_municipality.value,
                        exc,
                    )

            if event.detector_layer in {DetectorLayer.RANDOM_FOREST, DetectorLayer.BOTH}:
                try:
                    from app.services.hydrology import trigger_rf_runoff_simulation

                    with db.begin_nested():
                        trigger_rf_runoff_simulation(
                            db, event, resolved_municipality, commit=False
                        )
                except (ImportError, Exception) as exc:
                    logger.warning(
                        "RF runoff simulation hook skipped/failed for event %s: %s",
                        event.id,
                        exc,
                    )

            if (
                not correlate_alerts
                and event.slope_deg is not None
                and float(event.slope_deg) > 30.0
            ):
                try:
                    from app.services.microclimate import evaluate_erosion_landslide_risk

                    with db.begin_nested():
                        evaluate_erosion_landslide_risk(
                            db,
                            event,
                            resolved_municipality,
                            primary_alert=None,
                            commit=False,
                        )
                except (ImportError, Exception) as exc:
                    logger.warning(
                        "Erosion/landslide hook skipped/failed for event %s: %s",
                        event.id,
                        exc,
                    )
        db.commit()
        db.refresh(scene)
        if dedup_stats is not None:
            dedup_stats.update(stats)
        scene._dedup_stats = dict(stats)
        return scene
    except Exception:
        db.rollback()
        raise
