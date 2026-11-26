"""Shared geospatial, projection, RBAC scoping, and corridor utilities for Stage 5."""
from __future__ import annotations

import json
from typing import Any

from fastapi import HTTPException
from geoalchemy2.shape import from_shape, to_shape
from shapely import wkt
from shapely.geometry import LineString, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform
from sqlalchemy.orm import Session

from app.core.enums import CorridorType, Municipality
from app.models.models import AccessCorridor, User

# Local tangent plane metric conversion centered on Angat Watershed (14.95N, 121.10E)
ANGAT_REF_LAT = 14.95
ANGAT_REF_LON = 121.10
M_PER_DEG_LAT = 110648.0
M_PER_DEG_LON = 107551.0

# Major downstream dam receptor coordinates (name, lon, lat)
ANGAT_DAM: tuple[str, float, float] = ("Angat Dam", 121.158, 14.918)
IPO_DAM: tuple[str, float, float] = ("Ipo Dam", 121.148, 14.872)
BUSTOS_DAM: tuple[str, float, float] = ("Bustos Dam", 120.935, 14.957)
DAM_RECEPTORS: tuple[tuple[str, float, float], ...] = (
    ANGAT_DAM,
    IPO_DAM,
    BUSTOS_DAM,
)

DEFAULT_ACCESS_CORRIDOR_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "Norzagaray-Angat Dam Access Highway",
        "corridor_type": CorridorType.HIGHWAY,
        "municipality": Municipality.NORZAGARAY,
        "access_weight": 1.0,
        "source": "namria_osm_reference",
        "coordinates": [
            (121.015, 14.900),
            (121.060, 14.912),
            (121.110, 14.915),
            (121.158, 14.918),
        ],
    },
    {
        "name": "DRT-Camachin Timber Haul Trail",
        "corridor_type": CorridorType.LOGGING_TRAIL,
        "municipality": Municipality.DRT,
        "access_weight": 0.90,
        "source": "namria_osm_reference",
        "coordinates": [
            (121.080, 15.005),
            (121.125, 15.018),
            (121.165, 15.035),
            (121.205, 15.055),
        ],
    },
    {
        "name": "Hilltop-Bigte Provincial Perimeter Road",
        "corridor_type": CorridorType.PROVINCIAL_ROAD,
        "municipality": Municipality.NORZAGARAY,
        "access_weight": 0.85,
        "source": "namria_osm_reference",
        "coordinates": [
            (121.020, 14.885),
            (121.045, 14.925),
            (121.075, 14.960),
            (121.105, 14.985),
        ],
    },
    {
        "name": "SJDM-Ipo Ridge Access Road",
        "corridor_type": CorridorType.PROVINCIAL_ROAD,
        "municipality": Municipality.SAN_JOSE_DEL_MONTE,
        "access_weight": 0.80,
        "source": "namria_osm_reference",
        "coordinates": [
            (120.995, 14.835),
            (121.025, 14.855),
            (121.065, 14.868),
            (121.125, 14.872),
        ],
    },
    {
        "name": "Upper Angat River Timber Float Corridor",
        "corridor_type": CorridorType.RIVER_ACCESS,
        "municipality": Municipality.DRT,
        "access_weight": 0.75,
        "source": "namria_osm_reference",
        "coordinates": [
            (121.158, 14.920),
            (121.175, 14.965),
            (121.195, 15.010),
            (121.215, 15.060),
        ],
    },
)


def is_postgis(db: Session) -> bool:
    """Return True when the active SQLAlchemy session targets PostgreSQL/PostGIS."""
    bind = db.bind if db.bind is not None else db.get_bind()
    return bind is not None and bind.dialect.name == "postgresql"


def resolve_municipality_scope(
    current_user: User,
    requested: str | Municipality | None,
) -> Municipality | None:
    """Enforce municipal DRRMO server-side scoping and validate optional filter."""
    if current_user.municipality is not None:
        if isinstance(current_user.municipality, Municipality):
            return current_user.municipality
        return Municipality(str(current_user.municipality).strip().lower())

    if requested is None:
        return None
    if isinstance(requested, Municipality):
        return requested

    cleaned = str(requested).strip().lower()
    if not cleaned:
        return None

    try:
        return Municipality(cleaned)
    except ValueError as exc:
        valid = ", ".join(m.value for m in Municipality)
        raise HTTPException(
            status_code=422,
            detail=f"Invalid municipality '{requested}'. Valid options: {valid}",
        ) from exc


def _coerce_shapely(geom: Any) -> BaseGeometry:
    if isinstance(geom, BaseGeometry):
        return geom
    if isinstance(geom, dict):
        return shape(geom)
    if isinstance(geom, str):
        text_val = geom.strip()
        if text_val.startswith("{"):
            return shape(json.loads(text_val))
        if text_val.startswith("SRID="):
            text_val = text_val.split(";", 1)[1]
        return wkt.loads(text_val)
    return to_shape(geom)


def _round_coords(coords: Any, precision: int) -> Any:
    if isinstance(coords, (list, tuple)):
        if coords and isinstance(coords[0], (int, float)):
            return [round(float(v), precision) for v in coords]
        return [_round_coords(item, precision) for item in coords]
    return coords


def geometry_to_geojson(geom: Any, precision: int = 5) -> dict[str, Any]:
    """Convert WKBElement, WKT, GeoJSON dict, or Shapely geometry to rounded GeoJSON."""
    shp = _coerce_shapely(geom)
    geojson = dict(mapping(shp))
    if "coordinates" in geojson:
        geojson["coordinates"] = _round_coords(geojson["coordinates"], precision)
    elif "geometries" in geojson:
        geojson["geometries"] = [
            {
                **g,
                "coordinates": _round_coords(g["coordinates"], precision),
            }
            if "coordinates" in g
            else g
            for g in geojson["geometries"]
        ]
    return geojson


def to_metric_xy(
    lon: float,
    lat: float,
    z: float | None = None,
) -> tuple[float, float] | tuple[float, float, float]:
    """Project WGS84 (lon, lat) onto a local Angat tangent-plane metric grid (meters)."""
    x = (lon - ANGAT_REF_LON) * M_PER_DEG_LON
    y = (lat - ANGAT_REF_LAT) * M_PER_DEG_LAT
    if z is not None:
        return (x, y, z)
    return (x, y)


def metric_distance_m(geom_a: Any, geom_b: Any) -> float:
    """Compute planar metric distance (meters) between two geometries in EPSG:4326."""
    shp_a = transform(to_metric_xy, _coerce_shapely(geom_a))
    shp_b = transform(to_metric_xy, _coerce_shapely(geom_b))
    return float(shp_a.distance(shp_b))


def metric_area_ha(geom: Any) -> float:
    """Compute planar metric area (hectares) for a geometry in EPSG:4326."""
    shp_m = transform(to_metric_xy, _coerce_shapely(geom))
    return float(shp_m.area) / 10000.0


def estimate_angat_slope_deg(lon: float, lat: float) -> float:
    """Deterministic Sierra Madre topographic slope prior (degrees) for Angat."""
    raw = 6.0 + 115.0 * max(0.0, float(lon) - 120.99) + 18.0 * max(0.0, float(lat) - 14.92)
    return round(max(3.0, min(45.0, raw)), 2)


def upsert_access_corridors(db: Session) -> list[AccessCorridor]:
    """Idempotently seed or update Angat perimeter road and logging access corridors."""
    persisted: list[AccessCorridor] = []
    for spec in DEFAULT_ACCESS_CORRIDOR_SPECS:
        line = LineString(spec["coordinates"])
        geom = from_shape(line, srid=4326)
        existing = (
            db.query(AccessCorridor)
            .filter(AccessCorridor.name == spec["name"])
            .first()
        )
        if existing is None:
            row = AccessCorridor(
                name=spec["name"],
                corridor_type=spec["corridor_type"],
                municipality=spec["municipality"],
                access_weight=float(spec["access_weight"]),
                geometry=geom,
                source=spec["source"],
            )
            db.add(row)
            persisted.append(row)
        else:
            existing.corridor_type = spec["corridor_type"]
            existing.municipality = spec["municipality"]
            existing.access_weight = float(spec["access_weight"])
            existing.geometry = geom
            existing.source = spec["source"]
            persisted.append(existing)

    db.commit()
    for row in persisted:
        db.refresh(row)
    return persisted
