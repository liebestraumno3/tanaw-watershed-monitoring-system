"""Predictive Illegal Logging Threat Matrix spatial vulnerability engine.

Implements dual-dialect geospatial evaluation:
- Native PostGIS 3.5 SQL (`POSTGIS_THREAT_MATRIX_SQL`) using ST_SquareGrid,
  ST_Transform(..., 32651), geography-cast ST_Distance / ST_DWithin,
  ST_ExteriorRing, and ST_AsGeoJSON when connected to PostgreSQL.
- Exact Shapely + local tangent-plane metric parity path (`to_metric_xy`) when
  running under SQLite.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from fastapi import HTTPException
from geoalchemy2.shape import from_shape, to_shape
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import transform
from shapely.prepared import prep
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.enums import EventStatus, Municipality, ThreatTier
from app.models.models import (
    AccessCorridor,
    DegradationEvent,
    MunicipalityBoundary,
    NdviScene,
    ThreatZone,
    WatershedBoundary,
)
from app.schemas.threat_matrix import (
    CorridorFeature,
    CorridorFeatureCollection,
    CorridorProperties,
    ThreatCellProperties,
    ThreatCentroid,
    ThreatFactors,
    ThreatFeature,
    ThreatHeatmapFeatureCollection,
    ThreatHeatmapMetadata,
    ThreatMetrics,
    ThreatMunicipalitySummary,
    ThreatRecomputeOut,
    ThreatSummaryOut,
)
from app.services import raster_storage
from app.services.spatial_utils import (
    ANGAT_REF_LAT,
    ANGAT_REF_LON,
    M_PER_DEG_LAT,
    M_PER_DEG_LON,
    estimate_angat_slope_deg,
    geometry_to_geojson,
    is_postgis,
    to_metric_xy,
)

logger = logging.getLogger(__name__)

MODEL_VERSION = "threat-matrix-v1"

ROAD_DECAY_LAMBDA_M = 1200.0
ROAD_MAX_SEARCH_M = 12000.0
PERIMETER_PROXY_WEIGHT = 0.75
PERIMETER_PROXY_LAMBDA_M = 1500.0

CLEARING_MAX_DIST_M = 4000.0
CLEARING_SPATIAL_LAMBDA_M = 800.0
CLEARING_TEMPORAL_LAMBDA_DAYS = 365.0

SLOPE_MIDPOINT_DEG = 22.0
SLOPE_STEEPNESS_K = 0.18
SLOPE_IDW_RADIUS_M = 3000.0

EDGE_MAX_DIST_M = 1000.0
EDGE_SPATIAL_LAMBDA_M = 450.0

TIER_MIN_SCORES: dict[ThreatTier, float] = {
    ThreatTier.LOW: 0.0,
    ThreatTier.MODERATE: 0.35,
    ThreatTier.HIGH: 0.55,
    ThreatTier.IMMINENT: 0.75,
}

THREAT_MODEL_DISCLAIMER = (
    "Predictive GIS spatial vulnerability index combining corridor proximity, "
    "historical clearing contagion, terrain slope accessibility, and recent "
    "forest-edge canopy thinning; represents relative risk prioritization, not "
    "confirmed illegal logging."
)

POSTGIS_THREAT_MATRIX_SQL = """
WITH wb AS (
    SELECT geometry, ST_Transform(geometry, 32651) AS geom_utm
    FROM watershed_boundary
    LIMIT 1
),
corridor_meta AS (
    SELECT COUNT(*) AS corridor_count FROM access_corridors
),
grid AS (
    SELECT
        ('angat_' || CAST(:cell_size_m AS INTEGER) || 'm_' || g.i || '_' || g.j) AS cell_id,
        ST_Transform(g.geom, 4326) AS geom_4326,
        ST_Centroid(ST_Transform(g.geom, 4326)) AS centroid_4326,
        ST_ExteriorRing(wb.geometry) AS wb_ring_4326
    FROM wb,
    LATERAL ST_SquareGrid(CAST(:cell_size_m AS DOUBLE PRECISION), wb.geom_utm) AS g
    WHERE ST_Intersects(g.geom, wb.geom_utm)
),
scored AS (
    SELECT
        grid.cell_id,
        LOWER(m.municipality::text) AS municipality,
        ST_AsGeoJSON(grid.geom_4326, 5) AS geojson,
        ST_Y(grid.centroid_4326) AS centroid_lat,
        ST_X(grid.centroid_4326) AS centroid_lon,
        CASE
            WHEN corridor_meta.corridor_count > 0 THEN road.min_road_m
            ELSE ST_Distance(grid.centroid_4326::geography, grid.wb_ring_4326::geography)
        END AS distance_to_road_m,
        CASE WHEN corridor_meta.corridor_count > 0 THEN 1 ELSE 0 END AS has_road_layer,
        CASE
            WHEN corridor_meta.corridor_count > 0 THEN COALESCE(road.f_road, 0.0)
            ELSE 0.75 * EXP(-ST_Distance(grid.centroid_4326::geography, grid.wb_ring_4326::geography) / 1500.0)
        END AS road_proximity_score,
        clr.min_clearing_m AS distance_to_clearing_m,
        COALESCE(clr.f_clear, 0.0) AS clearing_proximity_score,
        COALESCE(
            slp.idw_slope_deg,
            LEAST(
                45.0,
                GREATEST(
                    3.0,
                    6.0
                    + 115.0 * GREATEST(0.0, ST_X(grid.centroid_4326) - 120.99)
                    + 18.0 * GREATEST(0.0, ST_Y(grid.centroid_4326) - 14.92)
                )
            )
        ) AS slope_deg,
        CASE WHEN slp.idw_slope_deg IS NOT NULL THEN 1 ELSE 0 END AS has_idw_slope,
        1.0 / (
            1.0 + EXP(
                0.18 * (
                    COALESCE(
                        slp.idw_slope_deg,
                        LEAST(
                            45.0,
                            GREATEST(
                                3.0,
                                6.0
                                + 115.0 * GREATEST(0.0, ST_X(grid.centroid_4326) - 120.99)
                                + 18.0 * GREATEST(0.0, ST_Y(grid.centroid_4326) - 14.92)
                            )
                        )
                    ) - 22.0
                )
            )
        ) AS slope_accessibility_score,
        COALESCE(edge.f_edge, 0.0) AS edge_thinning_score
    FROM grid
    CROSS JOIN corridor_meta
    LEFT JOIN LATERAL (
        SELECT mb.municipality
        FROM municipality_boundaries mb
        WHERE ST_Intersects(mb.geometry, grid.centroid_4326)
        LIMIT 1
    ) m ON TRUE
    LEFT JOIN LATERAL (
        SELECT
            MIN(ST_Distance(grid.centroid_4326::geography, ac.geometry::geography)) AS min_road_m,
            MAX(
                ac.access_weight * EXP(
                    -ST_Distance(grid.centroid_4326::geography, ac.geometry::geography) / 1200.0
                )
            ) AS f_road
        FROM access_corridors ac
        WHERE ST_DWithin(grid.centroid_4326::geography, ac.geometry::geography, 12000.0)
    ) road ON TRUE
    LEFT JOIN LATERAL (
        SELECT
            MIN(ST_Distance(grid.centroid_4326::geography, de.geometry::geography)) AS min_clearing_m,
            1.0 - EXP(
                SUM(
                    LN(
                        GREATEST(
                            0.05,
                            1.0 - LEAST(
                                0.95,
                                (
                                    LEAST(
                                        1.0,
                                        GREATEST(
                                            0.5,
                                            0.5 + 0.5 * LEAST(1.0, GREATEST(0.0, de.hectares_lost) / 5.0)
                                        )
                                    )
                                    * LEAST(1.0, GREATEST(0.4, de.confidence_score))
                                )
                                * EXP(-ST_Distance(grid.centroid_4326::geography, de.geometry::geography) / 800.0)
                                * EXP(-GREATEST(0.0, EXTRACT(EPOCH FROM (CAST(:ref_now AS TIMESTAMP) - ns.capture_date)) / 86400.0) / 365.0)
                            )
                        )
                    )
                )
            ) AS f_clear
        FROM degradation_events de
        JOIN ndvi_scenes ns ON ns.id = de.scene_id
        WHERE de.status NOT IN ('FALSE_POSITIVE', 'DISMISSED')
          AND ST_DWithin(grid.centroid_4326::geography, de.geometry::geography, 4000.0)
    ) clr ON TRUE
    LEFT JOIN LATERAL (
        SELECT
            MAX(
                LEAST(
                    1.0,
                    GREATEST(
                        0.0,
                        ABS(LEAST(0.0, de.ndvi_delta)) / 0.45
                        + CASE
                            WHEN COALESCE(CAST(de.feature_snapshot->>'delta_ndmi' AS DOUBLE PRECISION), 0.0) < -0.05
                              OR COALESCE(CAST(de.feature_snapshot->>'delta_bsi' AS DOUBLE PRECISION), 0.0) > 0.05
                            THEN 0.15
                            ELSE 0.0
                        END
                    )
                ) * EXP(-ST_Distance(grid.centroid_4326::geography, de.geometry::geography) / 450.0)
            ) AS f_edge
        FROM degradation_events de
        JOIN ndvi_scenes ns ON ns.id = de.scene_id
        WHERE de.status NOT IN ('FALSE_POSITIVE', 'DISMISSED')
          AND ns.capture_date >= CAST(:cutoff_date AS TIMESTAMP)
          AND ST_DWithin(grid.centroid_4326::geography, de.geometry::geography, 1000.0)
    ) edge ON TRUE
    LEFT JOIN LATERAL (
        SELECT
            CASE
                WHEN SUM(1.0 / POWER(GREATEST(1.0, ST_Distance(grid.centroid_4326::geography, de.geometry::geography)), 2)) > 0.0
                THEN
                    SUM(de.slope_deg / POWER(GREATEST(1.0, ST_Distance(grid.centroid_4326::geography, de.geometry::geography)), 2))
                    / SUM(1.0 / POWER(GREATEST(1.0, ST_Distance(grid.centroid_4326::geography, de.geometry::geography)), 2))
                ELSE NULL
            END AS idw_slope_deg
        FROM degradation_events de
        WHERE de.status NOT IN ('FALSE_POSITIVE', 'DISMISSED')
          AND de.slope_deg IS NOT NULL
          AND ST_DWithin(grid.centroid_4326::geography, de.geometry::geography, 3000.0)
    ) slp ON TRUE
    WHERE (
        CAST(:municipality AS TEXT) IS NULL
        OR UPPER(m.municipality::text) = UPPER(CAST(:municipality AS TEXT))
    )
)
SELECT
    cell_id,
    municipality,
    geojson,
    centroid_lat,
    centroid_lon,
    distance_to_road_m,
    has_road_layer,
    road_proximity_score,
    distance_to_clearing_m,
    clearing_proximity_score,
    slope_deg,
    has_idw_slope,
    slope_accessibility_score,
    edge_thinning_score,
    LEAST(
        1.0,
        GREATEST(
            0.0,
            0.30 * road_proximity_score
            + 0.30 * clearing_proximity_score
            + 0.20 * slope_accessibility_score
            + 0.20 * edge_thinning_score
            + 0.10 * SQRT(GREATEST(0.0, road_proximity_score * edge_thinning_score))
        )
    ) AS threat_score
FROM scored
ORDER BY threat_score DESC, cell_id ASC
"""


@dataclass(slots=True)
class _EvaluatedCell:
    cell_id: str
    municipality: str | None
    geometry_geojson: dict[str, Any]
    centroid_lat: float
    centroid_lon: float
    distance_to_road_m: float | None
    distance_to_clearing_m: float | None
    slope_deg: float
    road_proximity_score: float
    clearing_proximity_score: float
    slope_accessibility_score: float
    edge_thinning_score: float
    threat_score: float
    threat_score_100: float
    threat_tier: ThreatTier
    dominant_driver: str


@dataclass(slots=True)
class _EvaluatedGrid:
    cells: list[_EvaluatedCell]
    road_layer_source: str
    slope_source: str
    bbox: list[float]
    generated_at: datetime


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def compute_road_proximity_score(
    distance_m: float,
    access_weight: float = 1.0,
    *,
    lambda_m: float = ROAD_DECAY_LAMBDA_M,
) -> float:
    """Exponential hauling decay factor F_road in [0.0, 1.0]."""
    return clamp(float(access_weight) * math.exp(-max(0.0, float(distance_m)) / lambda_m), 0.0, 1.0)


def compute_clearing_impulse(
    distance_m: float,
    age_days: float,
    hectares_lost: float,
    confidence_score: float,
) -> float:
    """Single-clearing spatial-temporal contagion impulse I_{i,e} in [0.0, 0.95]."""
    area_factor = clamp(0.5 + 0.5 * min(1.0, max(0.0, float(hectares_lost)) / 5.0), 0.5, 1.0)
    conf_factor = clamp(float(confidence_score), 0.4, 1.0)
    severity_weight = area_factor * conf_factor
    raw = (
        severity_weight
        * math.exp(-max(0.0, float(distance_m)) / CLEARING_SPATIAL_LAMBDA_M)
        * math.exp(-max(0.0, float(age_days)) / CLEARING_TEMPORAL_LAMBDA_DAYS)
    )
    return min(0.95, raw)


def compute_clearing_contagion_score(impulses: Sequence[float]) -> float:
    """Saturating Noisy-OR aggregation F_clear in [0.0, 1.0]."""
    if not impulses:
        return 0.0
    surviving = 1.0
    for impulse in impulses:
        surviving *= max(0.05, 1.0 - min(0.95, max(0.0, float(impulse))))
    return clamp(1.0 - surviving, 0.0, 1.0)


def compute_slope_accessibility_score(slope_deg: float) -> float:
    """Logistic slope hauling accessibility factor F_slope in [0.0, 1.0]."""
    exponent = SLOPE_STEEPNESS_K * (float(slope_deg) - SLOPE_MIDPOINT_DEG)
    if exponent > 60.0:
        return 0.0
    if exponent < -60.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(exponent))


def compute_edge_thinning_intensity(
    ndvi_delta: float,
    delta_ndmi: float | None = None,
    delta_bsi: float | None = None,
) -> float:
    """Compute per-event canopy-edge thinning intensity in [0.0, 1.0]."""
    base = abs(min(0.0, float(ndvi_delta))) / 0.45
    moisture_or_bare = (
        (delta_ndmi is not None and float(delta_ndmi) < -0.05)
        or (delta_bsi is not None and float(delta_bsi) > 0.05)
    )
    bonus = 0.15 if moisture_or_bare else 0.0
    return clamp(base + bonus, 0.0, 1.0)


def classify_threat_tier(threat_score: float) -> ThreatTier:
    if threat_score >= 0.75:
        return ThreatTier.IMMINENT
    if threat_score >= 0.55:
        return ThreatTier.HIGH
    if threat_score >= 0.35:
        return ThreatTier.MODERATE
    return ThreatTier.LOW


def compute_composite_vulnerability(
    f_road: float,
    f_clear: float,
    f_slope: float,
    f_edge: float,
) -> tuple[float, float, ThreatTier, str]:
    """Compute composite vulnerability V(i), score_100, ThreatTier, and dominant_driver."""
    r = clamp(f_road, 0.0, 1.0)
    c = clamp(f_clear, 0.0, 1.0)
    s = clamp(f_slope, 0.0, 1.0)
    e = clamp(f_edge, 0.0, 1.0)

    raw_v = 0.30 * r + 0.30 * c + 0.20 * s + 0.20 * e + 0.10 * math.sqrt(max(0.0, r * e))
    v = clamp(raw_v, 0.0, 1.0)
    score_100 = round(100.0 * v, 2)
    tier = classify_threat_tier(v)

    contributions = {
        "road_proximity": 0.30 * r,
        "clearing_contagion": 0.30 * c,
        "slope_accessibility": 0.20 * s,
        "edge_canopy_thinning": 0.20 * e,
    }
    dominant_driver = max(contributions, key=lambda k: contributions[k])
    return v, score_100, tier, dominant_driver


def _metric_xy_to_lonlat(x: float, y: float) -> tuple[float, float]:
    return (
        ANGAT_REF_LON + (x / M_PER_DEG_LON),
        ANGAT_REF_LAT + (y / M_PER_DEG_LAT),
    )


def _cell_polygon_geojson(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    precision: int = 5,
) -> dict[str, Any]:
    corners = [
        _metric_xy_to_lonlat(x0, y0),
        _metric_xy_to_lonlat(x1, y0),
        _metric_xy_to_lonlat(x1, y1),
        _metric_xy_to_lonlat(x0, y1),
        _metric_xy_to_lonlat(x0, y0),
    ]
    rounded = [[round(lon, precision), round(lat, precision)] for lon, lat in corners]
    return {"type": "Polygon", "coordinates": [rounded]}


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _enum_str(value: Any) -> str | None:
    if value is None:
        return None
    return value.value if hasattr(value, "value") else str(value).lower()


def _find_dem_path(db: Session) -> Path | None:
    candidates: list[Path] = [raster_storage.get_raster_storage_root() / "angat_copernicus_dem.tif"]
    latest_scene = (
        db.query(NdviScene)
        .order_by(NdviScene.capture_date.desc(), NdviScene.id.desc())
        .first()
    )
    if latest_scene is not None and latest_scene.raster_ref and "://" not in latest_scene.raster_ref:
        candidates.append(Path(latest_scene.raster_ref).parent / "angat_copernicus_dem.tif")
    for path in candidates:
        if path.is_file():
            return path
    return None


def _load_dem_slope_sampler(dem_path: Path | None) -> Callable[[float, float], float | None] | None:
    if dem_path is None:
        return None
    try:
        import numpy as np
        import rasterio
        from rasterio.warp import transform as warp_transform
    except ImportError:
        return None

    try:
        with rasterio.open(dem_path) as src:
            if src.count < 2:
                return None
            band2 = src.read(2).astype(np.float32)
            nodata = src.nodata
            src_crs = src.crs
            src_transform = src.transform
            height, width = band2.shape
    except Exception as exc:
        logger.warning("Failed to read Copernicus DEM %s: %s", dem_path, exc)
        return None

    def _sample(lon: float, lat: float) -> float | None:
        try:
            x_val, y_val = lon, lat
            if src_crs is not None and str(src_crs).upper() != "EPSG:4326":
                xs, ys = warp_transform("EPSG:4326", src_crs, [lon], [lat])
                x_val, y_val = xs[0], ys[0]
            col_f, row_f = (~src_transform) @ (x_val, y_val)
            row = int(math.floor(row_f))
            col = int(math.floor(col_f))
            if not (0 <= row < height and 0 <= col < width):
                return None
            val = float(band2[row, col])
            if not math.isfinite(val):
                return None
            if nodata is not None and math.isclose(val, float(nodata), rel_tol=1e-5, abs_tol=1e-5):
                return None
            return clamp(val, 0.0, 75.0)
        except Exception:
            return None

    return _sample


def _find_latest_change_map_path(db: Session) -> Path | None:
    latest_scene = (
        db.query(NdviScene)
        .order_by(NdviScene.capture_date.desc(), NdviScene.id.desc())
        .first()
    )
    if latest_scene is None or not latest_scene.raster_ref or "://" in latest_scene.raster_ref:
        return None
    raw_ref = str(latest_scene.raster_ref).strip()
    candidates = [Path(f"{raw_ref}.change-map.tif")]
    if not Path(raw_ref).is_absolute():
        candidates.append(raster_storage.get_raster_storage_root() / f"{raw_ref}.change-map.tif")
    for path in candidates:
        if path.is_file():
            return path
    return None


def _load_change_map_sampler(
    change_map_path: Path | None,
) -> Callable[[dict[str, Any]], float] | None:
    if change_map_path is None:
        return None
    try:
        import numpy as np
        import rasterio
        from rasterio.warp import transform_bounds
        from rasterio.windows import from_bounds
    except ImportError:
        return None

    try:
        with rasterio.open(change_map_path) as src:
            band1 = src.read(1).astype(np.float32)
            nodata = src.nodata
            src_crs = src.crs
            src_transform = src.transform
            height, width = band1.shape
    except Exception as exc:
        logger.warning("Failed to read change-map raster %s: %s", change_map_path, exc)
        return None

    def _sample_cell(geom_geojson: dict[str, Any]) -> float:
        coords = geom_geojson.get("coordinates") or []
        if not coords or not coords[0]:
            return 0.0
        ring = coords[0]
        lons = [pt[0] for pt in ring]
        lats = [pt[1] for pt in ring]
        min_lon, max_lon = min(lons), max(lons)
        min_lat, max_lat = min(lats), max(lats)
        try:
            left, bottom, right, top = min_lon, min_lat, max_lon, max_lat
            if src_crs is not None and str(src_crs).upper() != "EPSG:4326":
                left, bottom, right, top = transform_bounds(
                    "EPSG:4326", src_crs, min_lon, min_lat, max_lon, max_lat
                )
            win = from_bounds(left, bottom, right, top, transform=src_transform)
            r0 = max(0, int(math.floor(win.row_off)))
            r1 = min(height, int(math.ceil(win.row_off + win.height)))
            c0 = max(0, int(math.floor(win.col_off)))
            c1 = min(width, int(math.ceil(win.col_off + win.width)))
            if r1 <= r0 or c1 <= c0:
                return 0.0
            patch = band1[r0:r1, c0:c1]
            mask = np.isfinite(patch)
            if nodata is not None and math.isfinite(float(nodata)):
                mask &= patch != float(nodata)
            sub_threshold = patch[mask & (patch >= -0.25) & (patch <= -0.05)]
            if sub_threshold.size == 0:
                return 0.0
            mean_delta = float(np.mean(sub_threshold))
            return clamp(abs(min(0.0, mean_delta)) / 0.25, 0.0, 1.0)
        except Exception:
            return 0.0

    return _sample_cell


def _compute_bbox_from_cells(cells: Sequence[_EvaluatedCell], fallback_geom: Any = None) -> list[float]:
    if cells:
        min_lon = float("inf")
        min_lat = float("inf")
        max_lon = float("-inf")
        max_lat = float("-inf")
        for cell in cells:
            for ring in cell.geometry_geojson.get("coordinates", []):
                for lon, lat in ring:
                    min_lon = min(min_lon, float(lon))
                    min_lat = min(min_lat, float(lat))
                    max_lon = max(max_lon, float(lon))
                    max_lat = max(max_lat, float(lat))
        if math.isfinite(min_lon):
            return [
                round(min_lon, 5),
                round(min_lat, 5),
                round(max_lon, 5),
                round(max_lat, 5),
            ]
    if fallback_geom is not None:
        minx, miny, maxx, maxy = fallback_geom.bounds
        return [round(minx, 5), round(miny, 5), round(maxx, 5), round(maxy, 5)]
    return [0.0, 0.0, 0.0, 0.0]


def _apply_optional_rasters_and_finalize(
    cells: list[_EvaluatedCell],
    *,
    dem_sampler: Callable[[float, float], float | None] | None,
    change_sampler: Callable[[dict[str, Any]], float] | None,
    used_idw_slope: bool,
) -> tuple[list[_EvaluatedCell], str]:
    used_dem = False
    updated: list[_EvaluatedCell] = []
    for cell in cells:
        slope_deg = cell.slope_deg
        f_slope = cell.slope_accessibility_score
        if dem_sampler is not None:
            dem_val = dem_sampler(cell.centroid_lon, cell.centroid_lat)
            if dem_val is not None:
                used_dem = True
                slope_deg = round(dem_val, 2)
                f_slope = compute_slope_accessibility_score(slope_deg)

        f_edge = cell.edge_thinning_score
        if change_sampler is not None:
            f_edge_raster = change_sampler(cell.geometry_geojson)
            if f_edge_raster > f_edge:
                f_edge = f_edge_raster

        v, score_100, tier, driver = compute_composite_vulnerability(
            cell.road_proximity_score,
            cell.clearing_proximity_score,
            f_slope,
            f_edge,
        )
        updated.append(
            _EvaluatedCell(
                cell_id=cell.cell_id,
                municipality=cell.municipality,
                geometry_geojson=cell.geometry_geojson,
                centroid_lat=cell.centroid_lat,
                centroid_lon=cell.centroid_lon,
                distance_to_road_m=cell.distance_to_road_m,
                distance_to_clearing_m=cell.distance_to_clearing_m,
                slope_deg=round(slope_deg, 2),
                road_proximity_score=round(cell.road_proximity_score, 4),
                clearing_proximity_score=round(cell.clearing_proximity_score, 4),
                slope_accessibility_score=round(f_slope, 4),
                edge_thinning_score=round(f_edge, 4),
                threat_score=round(v, 4),
                threat_score_100=score_100,
                threat_tier=tier,
                dominant_driver=driver,
            )
        )

    updated.sort(key=lambda c: (-c.threat_score, c.cell_id))

    if used_dem and used_idw_slope:
        slope_source = "copernicus_dem_with_idw_fallback"
    elif used_dem:
        slope_source = "copernicus_dem"
    elif used_idw_slope:
        slope_source = "events_idw_and_topographic_prior"
    else:
        slope_source = "angat_topographic_prior"

    return updated, slope_source


def _evaluate_threat_grid_postgis(
    db: Session,
    *,
    municipality: Municipality | None,
    cell_size_m: int,
    lookback_days: int,
    reference_now: datetime,
    dem_sampler: Callable[[float, float], float | None] | None,
    change_sampler: Callable[[dict[str, Any]], float] | None,
) -> _EvaluatedGrid:
    cutoff_date = reference_now - timedelta(days=lookback_days)
    params = {
        "cell_size_m": int(cell_size_m),
        "ref_now": reference_now,
        "cutoff_date": cutoff_date,
        "municipality": municipality.name if municipality is not None else None,
    }
    rows = db.execute(text(POSTGIS_THREAT_MATRIX_SQL), params).mappings().all()

    raw_cells: list[_EvaluatedCell] = []
    has_road_layer = False
    used_idw_slope = False

    for row in rows:
        has_road_layer = has_road_layer or bool(row["has_road_layer"])
        used_idw_slope = used_idw_slope or bool(row["has_idw_slope"])
        geom_geojson = json.loads(row["geojson"])
        f_road = float(row["road_proximity_score"] or 0.0)
        f_clear = float(row["clearing_proximity_score"] or 0.0)
        f_slope = float(row["slope_accessibility_score"] or 0.0)
        f_edge = float(row["edge_thinning_score"] or 0.0)
        v, score_100, tier, driver = compute_composite_vulnerability(
            f_road, f_clear, f_slope, f_edge
        )
        raw_cells.append(
            _EvaluatedCell(
                cell_id=str(row["cell_id"]),
                municipality=str(row["municipality"]).lower() if row["municipality"] else None,
                geometry_geojson=geom_geojson,
                centroid_lat=round(float(row["centroid_lat"]), 5),
                centroid_lon=round(float(row["centroid_lon"]), 5),
                distance_to_road_m=(
                    round(float(row["distance_to_road_m"]), 1)
                    if row["distance_to_road_m"] is not None
                    else None
                ),
                distance_to_clearing_m=(
                    round(float(row["distance_to_clearing_m"]), 1)
                    if row["distance_to_clearing_m"] is not None
                    else None
                ),
                slope_deg=round(float(row["slope_deg"]), 2),
                road_proximity_score=round(f_road, 4),
                clearing_proximity_score=round(f_clear, 4),
                slope_accessibility_score=round(f_slope, 4),
                edge_thinning_score=round(f_edge, 4),
                threat_score=round(v, 4),
                threat_score_100=score_100,
                threat_tier=tier,
                dominant_driver=driver,
            )
        )

    if not raw_cells:
        has_road_layer = db.query(AccessCorridor.id).first() is not None

    cells, slope_source = _apply_optional_rasters_and_finalize(
        raw_cells,
        dem_sampler=dem_sampler,
        change_sampler=change_sampler,
        used_idw_slope=used_idw_slope,
    )
    road_layer_source = "access_corridors" if has_road_layer else "watershed_perimeter_proxy"
    bbox = _compute_bbox_from_cells(cells)
    return _EvaluatedGrid(
        cells=cells,
        road_layer_source=road_layer_source,
        slope_source=slope_source,
        bbox=bbox,
        generated_at=reference_now,
    )


def _evaluate_threat_grid_sqlite(
    db: Session,
    *,
    watershed: WatershedBoundary,
    municipality: Municipality | None,
    cell_size_m: int,
    lookback_days: int,
    reference_now: datetime,
    dem_sampler: Callable[[float, float], float | None] | None,
    change_sampler: Callable[[dict[str, Any]], float] | None,
) -> _EvaluatedGrid:
    wb_geom_4326 = to_shape(watershed.geometry)
    if not wb_geom_4326.is_valid:
        wb_geom_4326 = wb_geom_4326.buffer(0)
    wb_metric = transform(to_metric_xy, wb_geom_4326)
    wb_prep = prep(wb_metric)
    wb_ring_metric = LineString(wb_metric.exterior.coords)

    # Municipality polygons in metric coordinates
    mun_rows = db.query(MunicipalityBoundary).all()
    mun_geoms: list[tuple[str, Any]] = []
    for mrow in mun_rows:
        m_shp = to_shape(mrow.geometry)
        if not m_shp.is_valid:
            m_shp = m_shp.buffer(0)
        m_metric = transform(to_metric_xy, m_shp)
        mun_geoms.append((_enum_str(mrow.municipality) or "", prep(m_metric)))

    # Road access corridors in metric coordinates
    corridors = db.query(AccessCorridor).all()
    corridor_geoms: list[tuple[float, Any]] = []
    for corr in corridors:
        c_shp = to_shape(corr.geometry)
        c_metric = transform(to_metric_xy, c_shp)
        corridor_geoms.append((float(corr.access_weight), c_metric))

    has_road_layer = len(corridor_geoms) > 0
    road_layer_source = "access_corridors" if has_road_layer else "watershed_perimeter_proxy"

    # Active degradation events joined with NdviScene
    cutoff_date = reference_now - timedelta(days=lookback_days)
    event_rows = (
        db.query(DegradationEvent, NdviScene.capture_date)
        .join(NdviScene, NdviScene.id == DegradationEvent.scene_id)
        .filter(
            DegradationEvent.status.notin_(
                [EventStatus.FALSE_POSITIVE, EventStatus.DISMISSED]
            )
        )
        .all()
    )

    prepared_events: list[dict[str, Any]] = []
    for ev, capture_date in event_rows:
        ev_shp = to_shape(ev.geometry)
        if not ev_shp.is_valid:
            ev_shp = ev_shp.buffer(0)
        ev_metric = transform(to_metric_xy, ev_shp)
        ev_bounds = ev_metric.bounds
        snap = ev.feature_snapshot if isinstance(ev.feature_snapshot, dict) else {}
        delta_ndmi = _safe_float(snap.get("delta_ndmi"))
        delta_bsi = _safe_float(snap.get("delta_bsi"))
        cap_dt = capture_date
        if cap_dt.tzinfo is not None:
            cap_dt = cap_dt.astimezone(timezone.utc).replace(tzinfo=None)
        age_days = max(0.0, (reference_now - cap_dt).total_seconds() / 86400.0)
        is_recent = cap_dt >= cutoff_date
        thin_intensity = compute_edge_thinning_intensity(
            ev.ndvi_delta, delta_ndmi=delta_ndmi, delta_bsi=delta_bsi
        )
        prepared_events.append(
            {
                "geom": ev_metric,
                "bounds": ev_bounds,
                "age_days": age_days,
                "is_recent": is_recent,
                "hectares_lost": float(ev.hectares_lost),
                "confidence_score": float(ev.confidence_score),
                "slope_deg": _safe_float(ev.slope_deg),
                "thin_intensity": thin_intensity,
            }
        )

    minx, miny, maxx, maxy = wb_metric.bounds
    step = float(cell_size_m)
    ix_min = int(math.floor(minx / step))
    ix_max = int(math.ceil(maxx / step))
    iy_min = int(math.floor(miny / step))
    iy_max = int(math.ceil(maxy / step))

    target_mun = municipality.value if municipality is not None else None
    raw_cells: list[_EvaluatedCell] = []
    used_idw_slope = False

    for ix in range(ix_min, ix_max):
        x0 = ix * step
        x1 = x0 + step
        cx = 0.5 * (x0 + x1)
        for iy in range(iy_min, iy_max):
            y0 = iy * step
            y1 = y0 + step
            cell_box = box(x0, y0, x1, y1)
            if not wb_prep.intersects(cell_box):
                continue

            cy = 0.5 * (y0 + y1)
            centroid_m = Point(cx, cy)
            c_lon, c_lat = _metric_xy_to_lonlat(cx, cy)

            cell_mun: str | None = None
            for mun_name, mun_prep in mun_geoms:
                if mun_prep.intersects(centroid_m):
                    cell_mun = mun_name
                    break

            if target_mun is not None and cell_mun != target_mun:
                continue

            # 1. Distance to roads (or perimeter proxy)
            if has_road_layer:
                min_road_m: float | None = None
                f_road = 0.0
                for weight, line_m in corridor_geoms:
                    dist_m = float(centroid_m.distance(line_m))
                    if dist_m <= ROAD_MAX_SEARCH_M:
                        if min_road_m is None or dist_m < min_road_m:
                            min_road_m = dist_m
                        score = compute_road_proximity_score(dist_m, weight)
                        if score > f_road:
                            f_road = score
            else:
                perim_dist = float(centroid_m.distance(wb_ring_metric))
                min_road_m = perim_dist
                f_road = compute_road_proximity_score(
                    perim_dist,
                    PERIMETER_PROXY_WEIGHT,
                    lambda_m=PERIMETER_PROXY_LAMBDA_M,
                )

            # 2. Clearing contagion, 3. IDW slope, 4. Edge thinning
            impulses: list[float] = []
            min_clearing_m: float | None = None
            f_edge = 0.0
            idw_num = 0.0
            idw_den = 0.0

            for ev_data in prepared_events:
                bx0, by0, bx1, by1 = ev_data["bounds"]
                if (
                    cx < bx0 - CLEARING_MAX_DIST_M
                    or cx > bx1 + CLEARING_MAX_DIST_M
                    or cy < by0 - CLEARING_MAX_DIST_M
                    or cy > by1 + CLEARING_MAX_DIST_M
                ):
                    continue
                dist_m = float(centroid_m.distance(ev_data["geom"]))
                if dist_m <= CLEARING_MAX_DIST_M:
                    if min_clearing_m is None or dist_m < min_clearing_m:
                        min_clearing_m = dist_m
                    impulses.append(
                        compute_clearing_impulse(
                            dist_m,
                            ev_data["age_days"],
                            ev_data["hectares_lost"],
                            ev_data["confidence_score"],
                        )
                    )
                if ev_data["is_recent"] and dist_m <= EDGE_MAX_DIST_M:
                    edge_val = ev_data["thin_intensity"] * math.exp(
                        -dist_m / EDGE_SPATIAL_LAMBDA_M
                    )
                    if edge_val > f_edge:
                        f_edge = edge_val
                if ev_data["slope_deg"] is not None and dist_m <= SLOPE_IDW_RADIUS_M:
                    w_idw = 1.0 / (max(1.0, dist_m) ** 2)
                    idw_num += ev_data["slope_deg"] * w_idw
                    idw_den += w_idw

            f_clear = compute_clearing_contagion_score(impulses)

            if idw_den > 0.0:
                slope_deg = idw_num / idw_den
                used_idw_slope = True
            else:
                slope_deg = estimate_angat_slope_deg(c_lon, c_lat)

            f_slope = compute_slope_accessibility_score(slope_deg)
            v, score_100, tier, driver = compute_composite_vulnerability(
                f_road, f_clear, f_slope, f_edge
            )

            raw_cells.append(
                _EvaluatedCell(
                    cell_id=f"angat_{cell_size_m}m_{ix}_{iy}",
                    municipality=cell_mun,
                    geometry_geojson=_cell_polygon_geojson(x0, y0, x1, y1),
                    centroid_lat=round(c_lat, 5),
                    centroid_lon=round(c_lon, 5),
                    distance_to_road_m=(
                        round(min_road_m, 1) if min_road_m is not None else None
                    ),
                    distance_to_clearing_m=(
                        round(min_clearing_m, 1) if min_clearing_m is not None else None
                    ),
                    slope_deg=round(slope_deg, 2),
                    road_proximity_score=round(f_road, 4),
                    clearing_proximity_score=round(f_clear, 4),
                    slope_accessibility_score=round(f_slope, 4),
                    edge_thinning_score=round(f_edge, 4),
                    threat_score=round(v, 4),
                    threat_score_100=score_100,
                    threat_tier=tier,
                    dominant_driver=driver,
                )
            )

    cells, slope_source = _apply_optional_rasters_and_finalize(
        raw_cells,
        dem_sampler=dem_sampler,
        change_sampler=change_sampler,
        used_idw_slope=used_idw_slope,
    )
    bbox = _compute_bbox_from_cells(cells, fallback_geom=wb_geom_4326)
    return _EvaluatedGrid(
        cells=cells,
        road_layer_source=road_layer_source,
        slope_source=slope_source,
        bbox=bbox,
        generated_at=reference_now,
    )


def evaluate_threat_grid(
    db: Session,
    *,
    municipality: Municipality | None = None,
    cell_size_m: int = 500,
    lookback_days: int = 90,
    reference_now: datetime | None = None,
) -> _EvaluatedGrid:
    """Evaluate the predictive threat grid using PostGIS or SQLite/Shapely parity."""
    watershed = db.query(WatershedBoundary).first()
    if watershed is None:
        raise HTTPException(status_code=404, detail="Watershed boundary not seeded yet")

    ref_now = reference_now or datetime.now(timezone.utc).replace(tzinfo=None)
    dem_sampler = _load_dem_slope_sampler(_find_dem_path(db))
    change_sampler = _load_change_map_sampler(_find_latest_change_map_path(db))

    if is_postgis(db):
        return _evaluate_threat_grid_postgis(
            db,
            municipality=municipality,
            cell_size_m=cell_size_m,
            lookback_days=lookback_days,
            reference_now=ref_now,
            dem_sampler=dem_sampler,
            change_sampler=change_sampler,
        )

    return _evaluate_threat_grid_sqlite(
        db,
        watershed=watershed,
        municipality=municipality,
        cell_size_m=cell_size_m,
        lookback_days=lookback_days,
        reference_now=ref_now,
        dem_sampler=dem_sampler,
        change_sampler=change_sampler,
    )


def _cell_to_properties(cell: _EvaluatedCell) -> ThreatCellProperties:
    return ThreatCellProperties(
        cell_id=cell.cell_id,
        municipality=cell.municipality,
        threat_score=cell.threat_score,
        threat_score_100=cell.threat_score_100,
        threat_tier=cell.threat_tier,
        is_imminent=(cell.threat_tier == ThreatTier.IMMINENT),
        dominant_driver=cell.dominant_driver,
        factors=ThreatFactors(
            road_proximity=cell.road_proximity_score,
            clearing_proximity=cell.clearing_proximity_score,
            slope_accessibility=cell.slope_accessibility_score,
            edge_thinning=cell.edge_thinning_score,
        ),
        metrics=ThreatMetrics(
            distance_to_road_m=cell.distance_to_road_m,
            distance_to_clearing_m=cell.distance_to_clearing_m,
            slope_deg=cell.slope_deg,
        ),
        centroid=ThreatCentroid(lat=cell.centroid_lat, lng=cell.centroid_lon),
    )


def get_threat_heatmap(
    db: Session,
    *,
    municipality: Municipality | None = None,
    min_tier: ThreatTier | None = ThreatTier.MODERATE,
    min_score: float | None = None,
    cell_size_m: int = 500,
    lookback_days: int = 90,
    limit: int = 400,
    reference_now: datetime | None = None,
) -> ThreatHeatmapFeatureCollection:
    """Return filtered GeoJSON FeatureCollection for the Predictive Threat Matrix."""
    grid = evaluate_threat_grid(
        db,
        municipality=municipality,
        cell_size_m=cell_size_m,
        lookback_days=lookback_days,
        reference_now=reference_now,
    )

    tier_floor = TIER_MIN_SCORES[min_tier] if min_tier is not None else 0.0
    threshold = max(tier_floor, float(min_score)) if min_score is not None else tier_floor

    filtered = [c for c in grid.cells if c.threat_score >= threshold][:limit]
    features = [
        ThreatFeature(
            id=cell.cell_id,
            geometry=cell.geometry_geojson,
            properties=_cell_to_properties(cell),
        )
        for cell in filtered
    ]

    imminent_count = sum(1 for c in grid.cells if c.threat_tier == ThreatTier.IMMINENT)
    high_count = sum(1 for c in grid.cells if c.threat_tier == ThreatTier.HIGH)

    return ThreatHeatmapFeatureCollection(
        features=features,
        metadata=ThreatHeatmapMetadata(
            generated_at=grid.generated_at,
            model_version=MODEL_VERSION,
            cell_size_m=cell_size_m,
            lookback_days=lookback_days,
            total_cells_evaluated=len(grid.cells),
            returned_cells=len(features),
            imminent_zone_count=imminent_count,
            high_zone_count=high_count,
            road_layer_source=grid.road_layer_source,
            slope_source=grid.slope_source,
            bbox=grid.bbox,
            disclaimer=THREAT_MODEL_DISCLAIMER,
        ),
    )


def get_threat_summary(
    db: Session,
    *,
    municipality: Municipality | None = None,
    cell_size_m: int = 500,
    lookback_days: int = 90,
    reference_now: datetime | None = None,
) -> ThreatSummaryOut:
    """Aggregate threat tier counts, municipality breakdown, and top 5 hotspots."""
    grid = evaluate_threat_grid(
        db,
        municipality=municipality,
        cell_size_m=cell_size_m,
        lookback_days=lookback_days,
        reference_now=reference_now,
    )
    cells = grid.cells
    total_cells = len(cells)

    imminent_count = sum(1 for c in cells if c.threat_tier == ThreatTier.IMMINENT)
    high_count = sum(1 for c in cells if c.threat_tier == ThreatTier.HIGH)
    moderate_count = sum(1 for c in cells if c.threat_tier == ThreatTier.MODERATE)
    low_count = sum(1 for c in cells if c.threat_tier == ThreatTier.LOW)
    max_score = round(max((c.threat_score for c in cells), default=0.0), 4)
    mean_score = round(
        (sum(c.threat_score for c in cells) / total_cells) if total_cells > 0 else 0.0,
        4,
    )

    by_mun_buckets: dict[str, list[_EvaluatedCell]] = {}
    for cell in cells:
        if cell.municipality is not None:
            by_mun_buckets.setdefault(cell.municipality, []).append(cell)

    by_municipality = [
        ThreatMunicipalitySummary(
            municipality=mun_key,
            total_cells=len(bucket),
            imminent_count=sum(1 for c in bucket if c.threat_tier == ThreatTier.IMMINENT),
            high_count=sum(1 for c in bucket if c.threat_tier == ThreatTier.HIGH),
            moderate_count=sum(1 for c in bucket if c.threat_tier == ThreatTier.MODERATE),
            low_count=sum(1 for c in bucket if c.threat_tier == ThreatTier.LOW),
            max_threat_score=round(max(c.threat_score for c in bucket), 4),
            mean_threat_score=round(sum(c.threat_score for c in bucket) / len(bucket), 4),
        )
        for mun_key, bucket in sorted(by_mun_buckets.items())
    ]

    top_hotspots = [_cell_to_properties(c) for c in cells[:5]]

    return ThreatSummaryOut(
        generated_at=grid.generated_at,
        model_version=MODEL_VERSION,
        cell_size_m=cell_size_m,
        lookback_days=lookback_days,
        total_cells=total_cells,
        imminent_count=imminent_count,
        high_count=high_count,
        moderate_count=moderate_count,
        low_count=low_count,
        max_threat_score=max_score,
        mean_threat_score=mean_score,
        road_layer_source=grid.road_layer_source,
        slope_source=grid.slope_source,
        by_municipality=by_municipality,
        top_hotspots=top_hotspots,
        disclaimer=THREAT_MODEL_DISCLAIMER,
    )


def recompute_threat_zones(
    db: Session,
    *,
    municipality: Municipality | None = None,
    cell_size_m: int = 500,
    lookback_days: int = 90,
    reference_now: datetime | None = None,
) -> ThreatRecomputeOut:
    """Recompute the threat matrix and persist snapshot rows into `threat_zones`."""
    grid = evaluate_threat_grid(
        db,
        municipality=municipality,
        cell_size_m=cell_size_m,
        lookback_days=lookback_days,
        reference_now=reference_now,
    )
    computed_at = grid.generated_at

    delete_q = db.query(ThreatZone).filter(ThreatZone.cell_size_m == cell_size_m)
    if municipality is not None:
        cell_ids = [c.cell_id for c in grid.cells]
        if cell_ids:
            delete_q.filter(
                (ThreatZone.municipality == municipality) | (ThreatZone.cell_id.in_(cell_ids))
            ).delete(synchronize_session=False)
        else:
            delete_q.filter(ThreatZone.municipality == municipality).delete(
                synchronize_session=False
            )
    else:
        delete_q.delete(synchronize_session=False)

    new_rows: list[ThreatZone] = []
    for cell in grid.cells:
        ring = cell.geometry_geojson["coordinates"][0]
        poly = Polygon(ring)
        new_rows.append(
            ThreatZone(
                cell_id=cell.cell_id,
                cell_size_m=cell_size_m,
                municipality=Municipality(cell.municipality) if cell.municipality else None,
                geometry=from_shape(poly, srid=4326),
                centroid_lat=cell.centroid_lat,
                centroid_lon=cell.centroid_lon,
                threat_score=cell.threat_score,
                threat_tier=cell.threat_tier,
                road_proximity_score=cell.road_proximity_score,
                clearing_proximity_score=cell.clearing_proximity_score,
                slope_accessibility_score=cell.slope_accessibility_score,
                edge_thinning_score=cell.edge_thinning_score,
                distance_to_road_m=cell.distance_to_road_m,
                distance_to_clearing_m=cell.distance_to_clearing_m,
                slope_deg=cell.slope_deg,
                dominant_driver=cell.dominant_driver,
                model_version=MODEL_VERSION,
                computed_at=computed_at,
            )
        )

    if new_rows:
        db.add_all(new_rows)
    db.commit()

    return ThreatRecomputeOut(
        status="ok",
        model_version=MODEL_VERSION,
        cell_size_m=cell_size_m,
        lookback_days=lookback_days,
        persisted_cells=len(new_rows),
        imminent_zone_count=sum(1 for c in grid.cells if c.threat_tier == ThreatTier.IMMINENT),
        high_zone_count=sum(1 for c in grid.cells if c.threat_tier == ThreatTier.HIGH),
        moderate_zone_count=sum(1 for c in grid.cells if c.threat_tier == ThreatTier.MODERATE),
        low_zone_count=sum(1 for c in grid.cells if c.threat_tier == ThreatTier.LOW),
        road_layer_source=grid.road_layer_source,
        slope_source=grid.slope_source,
        computed_at=computed_at,
        disclaimer=THREAT_MODEL_DISCLAIMER,
    )


def list_access_corridors_geojson(
    db: Session,
    *,
    municipality: Municipality | None = None,
) -> CorridorFeatureCollection:
    """Return access corridors as a GeoJSON FeatureCollection for Leaflet overlay."""
    query = db.query(AccessCorridor).order_by(AccessCorridor.id.asc())
    if municipality is not None:
        query = query.filter(AccessCorridor.municipality == municipality)

    rows = query.all()
    features = [
        CorridorFeature(
            id=row.id,
            geometry=geometry_to_geojson(row.geometry),
            properties=CorridorProperties(
                id=row.id,
                name=row.name,
                corridor_type=_enum_str(row.corridor_type) or "",
                municipality=_enum_str(row.municipality),
                access_weight=float(row.access_weight),
                source=row.source,
            ),
        )
        for row in rows
    ]
    return CorridorFeatureCollection(features=features, count=len(features))
