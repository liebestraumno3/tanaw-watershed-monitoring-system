"""Automated Micro-Climate (Landsat Thermal LST) & Erosion/Landslide Risk Alert Engine.

Sub-Engine 3A:
    Evaluates steep-slope (>30 deg) canopy-loss events using Landslide Susceptibility
    Index (LSI) and RUSLE annual soil loss (t/ha/yr), writing idempotently into
    ``environmental_risk_alerts`` and monotonically escalating linked primary ``Alert``
    severity without creating duplicate rows in ``alerts``.

Sub-Engine 3B:
    Performs dual-dialect spatial-temporal wide-patch clustering (native PostGIS
    ``ST_ClusterDBSCAN`` + ``ST_Union`` on PostgreSQL, Union-Find + ``unary_union``
    on SQLite) and computes Landsat 8/9 thermal band radiometric Land Surface
    Temperature (``ST_B10`` Collection 2 L2, ``B10`` TOA radiance, or documented
    tropical canopy energy-balance fallback).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any

from geoalchemy2.shape import from_shape, to_shape
from shapely import wkt
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.enums import (
    AlertSeverity,
    AlertStatus,
    EnvironmentalAlertType,
    EventStatus,
    Municipality,
)
from app.models.models import (
    Alert,
    DegradationEvent,
    EnvironmentalRiskAlert,
    MicroclimateReport,
    MunicipalityBoundary,
    NdviScene,
)
from app.schemas.microclimate import (
    CentroidOut,
    EnvironmentalAlertsSummaryOut,
    ErosionAlertCollectionMetadata,
    ErosionAlertFeature,
    ErosionAlertFeatureCollection,
    ErosionAlertItemOut,
    ErosionAlertProperties,
    MicroclimateCollectionMetadata,
    MicroclimateReportFeature,
    MicroclimateReportFeatureCollection,
    MicroclimateReportProperties,
    MunicipalityEnvironmentalSummary,
)
from app.services.hydrology import estimate_angat_slope_deg
from app.services.spatial_utils import geometry_to_geojson, is_postgis, metric_distance_m

logger = logging.getLogger(__name__)

ENVIRONMENTAL_MODEL_NOTE = (
    "Physics-based GIS and radiometric estimates (LSI/RUSLE soil loss and Landsat "
    "thermal LST / tropical canopy energy-balance model) intended for watershed hazard "
    "triage; outputs represent modeled susceptibility and thermal anomalies rather than "
    "field-surveyed causal proof."
)

SLOPE_TRIGGER_THRESHOLD_DEG = 30.0
RUSLE_MAX_SLOPE_LENGTH_M = 45.0
RUSLE_SEDIMENT_DELIVERY_RATIO = 0.55
NDVI_SOIL_REF = 0.15
NDVI_FOREST_REF = 0.80
DEFAULT_PRE_NDVI = 0.78
DEFAULT_ELEVATION_M = 250.0

# Radiometric constants for Landsat 8/9 TIRS Band 10
THERMAL_LAMBDA_UM = 10.895
THERMAL_RHO_UM_K = 14388.0
LANDSAT_C2_L2_ST_SCALE = 0.00341802
LANDSAT_C2_L2_ST_OFFSET_K = 149.0

LANDSAT_THERMAL_COEFFS: dict[str, dict[str, float]] = {
    "landsat-8": {
        "ml": 3.3420e-4,
        "al": 0.1,
        "k1": 774.8853,
        "k2": 1321.0789,
    },
    "landsat-9": {
        "ml": 3.3420e-4,
        "al": 0.1,
        "k1": 799.0284,
        "k2": 1329.2405,
    },
}

_SEVERITY_RANK: dict[AlertSeverity, int] = {
    AlertSeverity.NORMAL: 0,
    AlertSeverity.WATCH: 1,
    AlertSeverity.ELEVATED: 2,
}

_MUNICIPALITY_LABELS: dict[Municipality, str] = {
    Municipality.NORZAGARAY: "Norzagaray",
    Municipality.DRT: "DRT",
    Municipality.SAN_JOSE_DEL_MONTE: "San Jose del Monte",
}

POSTGIS_SUSTAINED_CLUSTERS_SQL = """
WITH clustered AS (
    SELECT de.id,
           de.hectares_lost,
           de.ndvi_delta,
           de.elevation_m,
           de.thermal_hotspot_detected,
           de.feature_snapshot,
           de.geometry,
           ns.capture_date,
           ns.raster_ref,
           ns.source,
           ST_ClusterDBSCAN(
               ST_Transform(de.geometry, 32651),
               eps := :cluster_eps_m,
               minpoints := 1
           ) OVER () AS cid
    FROM degradation_events de
    JOIN ndvi_scenes ns ON ns.id = de.scene_id
    WHERE de.status NOT IN ('FALSE_POSITIVE', 'DISMISSED')
      AND de.ndvi_delta <= -0.15
)
SELECT cid,
       ARRAY_AGG(id ORDER BY id) AS event_ids,
       COUNT(*) AS event_count,
       SUM(hectares_lost) AS total_hectares_lost,
       MIN(capture_date) AS first_detected_at,
       MAX(capture_date) AS last_detected_at,
       EXTRACT(EPOCH FROM (MAX(capture_date) - MIN(capture_date))) / 86400.0 AS persistence_days,
       AVG(ndvi_delta) AS mean_ndvi_delta,
       AVG(elevation_m) AS mean_elevation_m,
       BOOL_OR(COALESCE(thermal_hotspot_detected, FALSE)) AS fire_co_occurrence,
       ST_AsGeoJSON(ST_Union(geometry), 5) AS union_geojson,
       ST_AsEWKT(ST_Union(geometry)) AS union_ewkt
FROM clustered
GROUP BY cid
"""


def _naive_utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _enum_str(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _municipality_label(municipality: Municipality) -> str:
    return _MUNICIPALITY_LABELS.get(municipality, municipality.value)


def _coerce_municipality(municipality: Municipality | str) -> Municipality:
    if isinstance(municipality, Municipality):
        return municipality
    return Municipality(str(municipality).strip().lower())


def _geometry_centroid(geom: Any) -> CentroidOut:
    if isinstance(geom, BaseGeometry):
        shp = geom
    elif isinstance(geom, dict):
        shp = shape(geom)
    elif isinstance(geom, str):
        text_val = geom.strip()
        if text_val.startswith("{"):
            shp = shape(json.loads(text_val))
        else:
            if text_val.startswith("SRID="):
                text_val = text_val.split(";", 1)[1]
            shp = wkt.loads(text_val)
    else:
        shp = to_shape(geom)
    centroid = shp.centroid
    return CentroidOut(lat=round(float(centroid.y), 5), lng=round(float(centroid.x), 5))


def _to_shapely(geom: Any) -> BaseGeometry:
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


def resolve_event_municipality_for_microclimate(
    db: Session,
    event: DegradationEvent,
    municipality: Municipality | str | None = None,
    primary_alert: Alert | None = None,
) -> Municipality:
    """Resolve Municipality from explicit arg, linked Alert, or MunicipalityBoundary."""
    if municipality is not None:
        return _coerce_municipality(municipality)
    if primary_alert is not None and primary_alert.municipality is not None:
        return _coerce_municipality(primary_alert.municipality)

    existing_alert = (
        db.query(Alert).filter(Alert.event_id == event.id).order_by(Alert.id.asc()).first()
    )
    if existing_alert is not None and existing_alert.municipality is not None:
        return _coerce_municipality(existing_alert.municipality)

    event_geom = _to_shapely(event.geometry)
    boundaries = db.query(MunicipalityBoundary).all()
    best_mun: Municipality | None = None
    best_area = 0.0
    for boundary in boundaries:
        b_geom = _to_shapely(boundary.geometry)
        if not b_geom.intersects(event_geom):
            continue
        inter_area = float(b_geom.intersection(event_geom).area)
        if inter_area >= best_area:
            best_area = inter_area
            best_mun = _coerce_municipality(boundary.municipality)

    if best_mun is not None:
        return best_mun

    # Nearest municipality centroid fallback if outside boundary polygons
    if boundaries:
        nearest = min(
            boundaries,
            key=lambda b: _to_shapely(b.geometry).centroid.distance(event_geom.centroid),
        )
        return _coerce_municipality(nearest.municipality)

    return Municipality.NORZAGARAY


# ---------------------------------------------------------------------------
# Sub-Engine 3A: Erosion & Landslide Risk Alert Engine
# ---------------------------------------------------------------------------


def _resolve_ndvi_pair(event: DegradationEvent) -> tuple[float, float]:
    snapshot = event.feature_snapshot if isinstance(event.feature_snapshot, dict) else {}
    ndvi_delta = _finite_float(event.ndvi_delta) or 0.0
    pre_ndvi = _finite_float(snapshot.get("pre_ndvi"))
    post_ndvi = _finite_float(snapshot.get("ndvi"))

    if pre_ndvi is None and post_ndvi is None:
        pre_ndvi = DEFAULT_PRE_NDVI
        post_ndvi = _clamp(pre_ndvi + ndvi_delta, 0.05, 0.90)
    elif pre_ndvi is None:
        post_ndvi = _clamp(post_ndvi, 0.05, 0.95)
        pre_ndvi = _clamp(post_ndvi - ndvi_delta, 0.05, 0.95)
    elif post_ndvi is None:
        pre_ndvi = _clamp(pre_ndvi, 0.05, 0.95)
        post_ndvi = _clamp(pre_ndvi + ndvi_delta, 0.05, 0.95)
    else:
        pre_ndvi = _clamp(pre_ndvi, 0.05, 0.95)
        post_ndvi = _clamp(post_ndvi, 0.05, 0.95)

    return pre_ndvi, post_ndvi


def _recommended_actions_for_erosion(risk_level: str) -> list[str]:
    if risk_level == "critical":
        return [
            "Issue immediate MDRRMO landslide & debris-flow watch for downslope barangays and access roads.",
            "Deploy rapid DENR/engineering slope inspection and install temporary silt fences/fascines.",
            "Enforce pre-emptive evacuation readiness when 24-hour PAGASA rainfall exceeds 50 mm.",
        ]
    if risk_level == "high":
        return [
            "Schedule priority DENR-CENRO and MDRRMO geotechnical verification within 48 hours.",
            "Inspect downslope drainage channels and check for active tension cracks or road-cut instability.",
            "Prioritize bio-engineering stabilization (vetiver/bamboo hedgerows) once clearing halts.",
        ]
    return [
        "Monitor slope stability and subsequent Sentinel-2 scenes for gully expansion or clearing growth.",
        "Conduct routine barangay DRRMO site verification and initiate vegetative cover restoration.",
    ]


def compute_erosion_metrics(
    *,
    slope_deg: float,
    ndvi_delta: float,
    hectares_lost: float,
    ndvi_post: float,
    rainfall_7d_mm: float | None = None,
    rainfall_30d_mm: float | None = None,
) -> dict[str, Any]:
    """Compute LSI, RUSLE annual soil loss (t/ha/yr), risk_level, and AlertSeverity."""
    theta = float(slope_deg)
    hectares = max(0.0, float(hectares_lost))
    rain_7d = _finite_float(rainfall_7d_mm)
    rain_30d = _finite_float(rainfall_30d_mm)

    f_theta = _clamp((theta - 30.0) / 20.0, 0.0, 1.0)
    f_root = _clamp(abs(min(0.0, float(ndvi_delta))) / 0.50, 0.0, 1.0)
    f_area = _clamp(hectares / 10.0, 0.0, 1.0)
    f_rain = _clamp((rain_7d or 0.0) / 180.0, 0.0, 1.0)
    lsi = round(_clamp(0.45 + 0.25 * f_theta + 0.12 * f_root + 0.08 * f_area + 0.10 * f_rain, 0.0, 1.0), 4)

    # RUSLE: A = R * K * LS * C * P * SDR (effective plot slope length capped at 45 m)
    r_factor = 6500.0 if (rain_30d or 0.0) > 300.0 else 4500.0
    k_factor = 0.032
    l_p = _clamp(math.sqrt(hectares * 10000.0), 22.13, RUSLE_MAX_SLOPE_LENGTH_M)
    sin_theta = math.sin(math.radians(min(theta, 89.0)))
    ls_factor = max(0.01, ((l_p / 22.13) ** 0.5) * (16.8 * sin_theta - 0.50))
    c_post = _clamp((ndvi_post - NDVI_SOIL_REF) / (NDVI_FOREST_REF - NDVI_SOIL_REF), 0.0, 1.0) ** 2
    c_rusle = 0.005 + 0.445 * (1.0 - c_post)
    p_factor = 1.0
    soil_loss = round(
        r_factor * k_factor * ls_factor * c_rusle * p_factor * RUSLE_SEDIMENT_DELIVERY_RATIO,
        2,
    )

    if theta > 40.0 or lsi >= 0.78 or (theta > 35.0 and (rain_7d or 0.0) >= 100.0):
        risk_level = "critical"
        severity = AlertSeverity.ELEVATED
    elif theta > 35.0 or lsi >= 0.62:
        risk_level = "high"
        severity = AlertSeverity.ELEVATED
    else:
        risk_level = "watch"
        severity = AlertSeverity.WATCH

    return {
        "lsi": lsi,
        "soil_loss_t_ha_yr": soil_loss,
        "risk_level": risk_level,
        "severity": severity,
    }


def evaluate_erosion_landslide_risk(
    db: Session,
    event: DegradationEvent,
    municipality: Municipality | str | None,
    *,
    primary_alert: Alert | None = None,
    commit: bool = True,
) -> EnvironmentalRiskAlert | None:
    """Evaluate steep-slope (>30 deg) canopy-loss event and upsert Erosion/Landslide alert.

    When ``event.slope_deg`` is missing, falls back to ``estimate_angat_slope_deg``
    using the event geometry centroid. Returns ``None`` when resolved slope is
    missing/<= 30.0 or ``ndvi_delta >= 0.0``.
    Links ``alert_id`` to the primary ``Alert`` and monotonically escalates
    ``primary_alert.severity`` without ever inserting duplicate rows into ``alerts``.
    """
    slope_val = _finite_float(event.slope_deg)
    slope_estimated = False
    if slope_val is None and event.geometry is not None:
        centroid = _geometry_centroid(event.geometry)
        slope_val = _finite_float(estimate_angat_slope_deg(centroid.lng, centroid.lat))
        slope_estimated = slope_val is not None

    ndvi_delta_val = _finite_float(event.ndvi_delta)
    if slope_val is None or slope_val <= SLOPE_TRIGGER_THRESHOLD_DEG:
        return None
    if ndvi_delta_val is None or ndvi_delta_val >= 0.0:
        return None

    resolved_mun = resolve_event_municipality_for_microclimate(
        db, event, municipality=municipality, primary_alert=primary_alert
    )

    if primary_alert is None:
        primary_alert = (
            db.query(Alert)
            .filter(Alert.event_id == event.id)
            .order_by(Alert.id.asc())
            .first()
        )

    _, ndvi_post = _resolve_ndvi_pair(event)
    hectares = max(0.0, _finite_float(event.hectares_lost) or 0.0)
    rain_7d = _finite_float(event.rainfall_7d_mm)
    rain_30d = _finite_float(event.rainfall_30d_mm)

    metrics = compute_erosion_metrics(
        slope_deg=slope_val,
        ndvi_delta=ndvi_delta_val,
        hectares_lost=hectares,
        ndvi_post=ndvi_post,
        rainfall_7d_mm=rain_7d,
        rainfall_30d_mm=rain_30d,
    )
    target_severity: AlertSeverity = metrics["severity"]
    risk_level: str = metrics["risk_level"]
    lsi: float = metrics["lsi"]
    soil_loss: float = metrics["soil_loss_t_ha_yr"]

    # Monotonically escalate primary Alert severity without duplicating rows in alerts
    if primary_alert is not None:
        if _SEVERITY_RANK[target_severity] > _SEVERITY_RANK[primary_alert.severity]:
            primary_alert.severity = target_severity

    mun_label = _municipality_label(resolved_mun)
    title = f"Erosion & Landslide Risk Alert — {mun_label} ({slope_val:.1f}° Slope)"
    rain_clause = (
        f", 7-day rainfall {rain_7d:.1f} mm" if rain_7d is not None else ""
    )
    slope_note = " (estimated from Angat topographic prior)" if slope_estimated else ""
    summary = (
        f"Steep-slope canopy loss detected in {mun_label} across {hectares:.2f} ha on "
        f"{slope_val:.1f}° terrain{slope_note} (NDVI delta {ndvi_delta_val:.3f}{rain_clause}). "
        f"Modeled Landslide Susceptibility Index is {lsi:.2f} ({risk_level.upper()}) with "
        f"estimated RUSLE soil erosion of {soil_loss:.1f} t/ha/yr. Physics/GIS risk estimate."
    )
    actions = _recommended_actions_for_erosion(risk_level)

    existing = (
        db.query(EnvironmentalRiskAlert)
        .filter(
            EnvironmentalRiskAlert.event_id == event.id,
            EnvironmentalRiskAlert.alert_type == EnvironmentalAlertType.EROSION_LANDSLIDE,
        )
        .first()
    )

    if existing is None:
        record = EnvironmentalRiskAlert(
            event_id=event.id,
            alert_id=primary_alert.id if primary_alert is not None else None,
            alert_type=EnvironmentalAlertType.EROSION_LANDSLIDE,
            municipality=resolved_mun,
            severity=target_severity,
            risk_level=risk_level,
            status=AlertStatus.PENDING,
            slope_deg=round(slope_val, 2),
            hectares_lost=round(hectares, 4),
            ndvi_delta=round(ndvi_delta_val, 4),
            rainfall_7d_mm=round(rain_7d, 2) if rain_7d is not None else None,
            landslide_susceptibility_index=lsi,
            soil_loss_t_ha_yr=soil_loss,
            title=title,
            summary=summary,
            recommended_actions=actions,
            geometry=event.geometry,
            generated_at=_naive_utc_now(),
        )
        db.add(record)
    else:
        record = existing
        if primary_alert is not None:
            record.alert_id = primary_alert.id
        record.municipality = resolved_mun
        record.severity = target_severity
        record.risk_level = risk_level
        record.slope_deg = round(slope_val, 2)
        record.hectares_lost = round(hectares, 4)
        record.ndvi_delta = round(ndvi_delta_val, 4)
        record.rainfall_7d_mm = round(rain_7d, 2) if rain_7d is not None else None
        record.landslide_susceptibility_index = lsi
        record.soil_loss_t_ha_yr = soil_loss
        record.title = title
        record.summary = summary
        record.recommended_actions = actions
        record.geometry = event.geometry

    if commit:
        db.commit()
        db.refresh(record)
    else:
        db.flush()

    return record


# ---------------------------------------------------------------------------
# Sub-Engine 3B: Landsat 8/9 Radiometric LST & Wide-Patch Micro-Climate Reports
# ---------------------------------------------------------------------------


def _normalize_landsat_sensor(sensor: str | None) -> str:
    cleaned = (sensor or "landsat-8").strip().lower().replace("_", "-")
    if cleaned in {"landsat-9", "landsat9", "l9"}:
        return "landsat-9"
    return "landsat-8"


def compute_fractional_vegetation_cover(ndvi: float) -> float:
    """Sobrino et al. (2004) fractional vegetation cover P_v from NDVI."""
    scaled = _clamp(
        (float(ndvi) - NDVI_SOIL_REF) / (NDVI_FOREST_REF - NDVI_SOIL_REF),
        0.0,
        1.0,
    )
    return scaled * scaled


def compute_surface_emissivity(ndvi: float) -> float:
    """Sobrino NDVI-based thermal surface emissivity eps = 0.004 * P_v + 0.986."""
    pv = compute_fractional_vegetation_cover(ndvi)
    return 0.004 * pv + 0.986


def brightness_temp_to_lst_c(brightness_temp_k: float, emissivity: float) -> float:
    """Convert at-sensor brightness temperature T_B (K) to emissivity-corrected LST (°C)."""
    tb_k = float(brightness_temp_k)
    eps = _clamp(float(emissivity), 0.90, 1.0)
    denom = 1.0 + ((THERMAL_LAMBDA_UM * tb_k) / THERMAL_RHO_UM_K) * math.log(eps)
    return (tb_k / denom) - 273.15


def landsat_st_b10_dn_to_brightness_temp_k(dn: float) -> float:
    """Convert Landsat Collection 2 Level-2 ST_B10 DN (or Kelvin) to T_B (K)."""
    val = float(dn)
    if val <= 0.0 or not math.isfinite(val):
        raise ValueError(f"Invalid ST_B10 value: {dn}")
    if val > 1000.0:
        return LANDSAT_C2_L2_ST_SCALE * val + LANDSAT_C2_L2_ST_OFFSET_K
    return val


def landsat_b10_toa_dn_to_brightness_temp_k(
    dn: float,
    *,
    sensor: str = "landsat-8",
) -> float:
    """Convert Landsat Collection 2 Level-1 Band 10 DN to TOA brightness temperature (K)."""
    val = float(dn)
    if val <= 0.0 or not math.isfinite(val):
        raise ValueError(f"Invalid Band 10 DN value: {dn}")
    coeffs = LANDSAT_THERMAL_COEFFS[_normalize_landsat_sensor(sensor)]
    l_lambda = coeffs["ml"] * val + coeffs["al"]
    if l_lambda <= 0.0:
        raise ValueError(f"Non-positive TOA radiance ({l_lambda}) for DN={dn}")
    return coeffs["k2"] / math.log((coeffs["k1"] / l_lambda) + 1.0)


def compute_landsat_st_b10_lst_c(dn: float, ndvi: float) -> tuple[float, float, float]:
    """Return (T_B_K, emissivity, LST_C) from Landsat C2 L2 ST_B10 DN and NDVI."""
    tb_k = landsat_st_b10_dn_to_brightness_temp_k(dn)
    emissivity = compute_surface_emissivity(ndvi)
    lst_c = brightness_temp_to_lst_c(tb_k, emissivity)
    return tb_k, emissivity, lst_c


def compute_landsat_b10_toa_lst_c(
    dn: float,
    ndvi: float,
    *,
    sensor: str = "landsat-8",
) -> tuple[float, float, float]:
    """Return (T_B_K, emissivity, LST_C) from Landsat C2 L1 B10 DN and NDVI."""
    tb_k = landsat_b10_toa_dn_to_brightness_temp_k(dn, sensor=sensor)
    emissivity = compute_surface_emissivity(ndvi)
    lst_c = brightness_temp_to_lst_c(tb_k, emissivity)
    return tb_k, emissivity, lst_c


def compute_energy_balance_fallback_lst(
    *,
    mean_ndvi_before: float,
    mean_ndvi_after: float,
    mean_ndvi_delta: float,
    total_hectares_lost: float,
    mean_elevation_m: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Documented tropical canopy energy-balance fallback when thermal pixels are absent.

    Returns ``(emissivity_before, emissivity_after, baseline_lst_c, observed_lst_c, lst_increase_c)``.
    """
    elev = _finite_float(mean_elevation_m)
    if elev is None:
        elev = DEFAULT_ELEVATION_M

    eps_before = compute_surface_emissivity(mean_ndvi_before)
    eps_after = compute_surface_emissivity(mean_ndvi_after)

    lst_base = 26.5 - 0.0065 * max(0.0, elev - 100.0)
    f_patch = _clamp(0.70 + 0.30 * min(1.0, max(0.0, total_hectares_lost) / 25.0), 0.70, 1.0)
    raw_delta = (
        8.2 * abs(min(0.0, mean_ndvi_delta)) * f_patch
        + 0.35 * (1.0 - eps_after / eps_before) * 100.0
    )
    delta_lst = _clamp(raw_delta, 0.0, 12.0)
    lst_obs = lst_base + delta_lst
    return eps_before, eps_after, lst_base, lst_obs, delta_lst


def _sample_landsat_geotiff_thermal(
    cluster_geom: BaseGeometry,
    raster_refs: list[str],
) -> dict[str, float]:
    """Optional lazy rasterio inspection of local Landsat ST_B10 / B10 GeoTIFFs."""
    try:
        import numpy as np
        import rasterio
        from rasterio.features import geometry_mask
        from rasterio.warp import transform_geom
        from shapely.geometry import mapping
    except ImportError:
        return {}

    for ref in raster_refs:
        if not ref or "://" in ref:
            continue
        base_path = Path(ref)
        candidates = [
            base_path.with_name(f"{base_path.stem}.st-b10.tif"),
            base_path,
        ]
        for path in candidates:
            if not path.is_file():
                continue
            try:
                with rasterio.open(path) as src:
                    if src.count == 1 and ".st-b10" in path.name.lower():
                        band_idx = 1
                        key_obs = "landsat_st_b10_dn"
                        key_ref = "reference_st_b10_dn"
                    elif src.count >= 8:
                        band_idx = 8
                        key_obs = "landsat_st_b10_dn"
                        key_ref = "reference_st_b10_dn"
                    else:
                        continue

                    geom_geojson = mapping(cluster_geom)
                    if src.crs is not None:
                        geom_geojson = transform_geom("EPSG:4326", src.crs, geom_geojson)
                    ring_geom = cluster_geom.buffer(0.0045).difference(cluster_geom)
                    ring_geojson = mapping(ring_geom)
                    if src.crs is not None:
                        ring_geojson = transform_geom("EPSG:4326", src.crs, ring_geojson)

                    band = src.read(band_idx).astype(np.float64)
                    nodata = src.nodata
                    valid = np.isfinite(band) & (band > 0)
                    if nodata is not None:
                        valid &= band != float(nodata)

                    inside_mask = ~geometry_mask(
                        [geom_geojson],
                        out_shape=band.shape,
                        transform=src.transform,
                        all_touched=True,
                    )
                    obs_vals = band[inside_mask & valid]
                    if obs_vals.size == 0:
                        continue

                    result: dict[str, float] = {key_obs: float(np.mean(obs_vals))}
                    ring_mask = ~geometry_mask(
                        [ring_geojson],
                        out_shape=band.shape,
                        transform=src.transform,
                        all_touched=True,
                    )
                    ref_vals = band[ring_mask & valid]
                    if ref_vals.size > 0:
                        result[key_ref] = float(np.mean(ref_vals))
                    return result
            except Exception as exc:
                logger.debug("Skipping local Landsat raster %s: %s", path, exc)
                continue
    return {}


@dataclass
class _ClusterCandidate:
    events: list[DegradationEvent]
    event_ids: list[int]
    union_geom: BaseGeometry
    total_hectares_lost: float
    first_detected_at: datetime
    last_detected_at: datetime
    span_days: float
    age_days: float
    persistence_days: float
    qualification_basis: str
    mean_ndvi_delta: float
    mean_elevation_m: float | None
    fire_co_occurrence: bool
    raster_refs: list[str]


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _qualify_cluster(
    *,
    event_count: int,
    total_hectares_lost: float,
    span_days: float,
    age_days: float,
    mean_ndvi_delta: float,
    min_patch_hectares: float,
    min_persistence_days: float,
) -> tuple[str | None, float]:
    """Return (qualification_basis, persistence_days) or (None, 0.0) if unqualified."""
    if total_hectares_lost >= min_patch_hectares and span_days >= min_persistence_days and (
        event_count >= 2 or min_persistence_days == 0.0
    ):
        return "multi_scene_sustained", round(span_days, 2)

    if (
        total_hectares_lost >= 2.0 * min_patch_hectares
        and mean_ndvi_delta <= -0.35
        and age_days >= min_persistence_days
    ):
        return "persistent_large_clearing", round(max(span_days, age_days), 2)

    return None, 0.0


def _cluster_events_postgis(
    db: Session,
    *,
    cluster_eps_m: float,
    min_patch_hectares: float,
    min_persistence_days: float,
    reference_now: datetime,
) -> list[_ClusterCandidate]:
    rows = db.execute(
        text(POSTGIS_SUSTAINED_CLUSTERS_SQL),
        {"cluster_eps_m": float(cluster_eps_m)},
    ).mappings().all()

    if not rows:
        return []

    all_ids: set[int] = set()
    for row in rows:
        for eid in row["event_ids"] or []:
            all_ids.add(int(eid))

    events_by_id: dict[int, DegradationEvent] = {}
    scenes_by_id: dict[int, NdviScene] = {}
    if all_ids:
        events = (
            db.query(DegradationEvent)
            .filter(DegradationEvent.id.in_(sorted(all_ids)))
            .all()
        )
        events_by_id = {e.id: e for e in events}
        scene_ids = {e.scene_id for e in events}
        if scene_ids:
            scenes = db.query(NdviScene).filter(NdviScene.id.in_(scene_ids)).all()
            scenes_by_id = {s.id: s for s in scenes}

    qualified: list[_ClusterCandidate] = []
    for row in rows:
        event_ids = sorted(int(eid) for eid in (row["event_ids"] or []))
        cluster_events = [events_by_id[eid] for eid in event_ids if eid in events_by_id]
        if not cluster_events:
            continue

        first_dt: datetime = row["first_detected_at"]
        last_dt: datetime = row["last_detected_at"]
        span_days = max(0.0, float(row["persistence_days"] or 0.0))
        age_days = max(0.0, (reference_now - first_dt).total_seconds() / 86400.0)
        total_ha = float(row["total_hectares_lost"] or 0.0)
        mean_ndvi_delta = float(row["mean_ndvi_delta"] or 0.0)

        basis, persistence_days = _qualify_cluster(
            event_count=len(cluster_events),
            total_hectares_lost=total_ha,
            span_days=span_days,
            age_days=age_days,
            mean_ndvi_delta=mean_ndvi_delta,
            min_patch_hectares=min_patch_hectares,
            min_persistence_days=min_persistence_days,
        )
        if basis is None:
            continue

        union_geom = shape(json.loads(row["union_geojson"]))
        raster_refs = [
            scenes_by_id[e.scene_id].raster_ref
            for e in cluster_events
            if e.scene_id in scenes_by_id and scenes_by_id[e.scene_id].raster_ref
        ]
        qualified.append(
            _ClusterCandidate(
                events=cluster_events,
                event_ids=event_ids,
                union_geom=union_geom,
                total_hectares_lost=total_ha,
                first_detected_at=first_dt,
                last_detected_at=last_dt,
                span_days=span_days,
                age_days=age_days,
                persistence_days=persistence_days,
                qualification_basis=basis,
                mean_ndvi_delta=mean_ndvi_delta,
                mean_elevation_m=_finite_float(row["mean_elevation_m"]),
                fire_co_occurrence=bool(row["fire_co_occurrence"]),
                raster_refs=raster_refs,
            )
        )
    return qualified


def _cluster_events_sqlite(
    db: Session,
    *,
    cluster_eps_m: float,
    min_patch_hectares: float,
    min_persistence_days: float,
    reference_now: datetime,
) -> list[_ClusterCandidate]:
    rows = (
        db.query(DegradationEvent, NdviScene)
        .join(NdviScene, NdviScene.id == DegradationEvent.scene_id)
        .filter(
            DegradationEvent.status.notin_(
                [EventStatus.FALSE_POSITIVE, EventStatus.DISMISSED]
            ),
            DegradationEvent.ndvi_delta <= -0.15,
        )
        .order_by(DegradationEvent.id.asc())
        .all()
    )
    if not rows:
        return []

    items = [(event, scene, _to_shapely(event.geometry)) for event, scene in rows]
    uf = _UnionFind(len(items))
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if metric_distance_m(items[i][2], items[j][2]) <= float(cluster_eps_m):
                uf.union(i, j)

    groups: dict[int, list[tuple[DegradationEvent, NdviScene, BaseGeometry]]] = {}
    for idx, item in enumerate(items):
        groups.setdefault(uf.find(idx), []).append(item)

    qualified: list[_ClusterCandidate] = []
    for members in groups.values():
        members_sorted = sorted(members, key=lambda m: m[0].id)
        cluster_events = [m[0] for m in members_sorted]
        cluster_scenes = [m[1] for m in members_sorted]
        cluster_geoms = [m[2] for m in members_sorted]

        event_ids = [int(e.id) for e in cluster_events]
        total_ha = sum(max(0.0, float(e.hectares_lost or 0.0)) for e in cluster_events)
        capture_dates = [s.capture_date for s in cluster_scenes]
        first_dt = min(capture_dates)
        last_dt = max(capture_dates)
        span_days = max(0.0, (last_dt - first_dt).total_seconds() / 86400.0)
        age_days = max(0.0, (reference_now - first_dt).total_seconds() / 86400.0)
        mean_ndvi_delta = sum(float(e.ndvi_delta) for e in cluster_events) / len(cluster_events)

        basis, persistence_days = _qualify_cluster(
            event_count=len(cluster_events),
            total_hectares_lost=total_ha,
            span_days=span_days,
            age_days=age_days,
            mean_ndvi_delta=mean_ndvi_delta,
            min_patch_hectares=min_patch_hectares,
            min_persistence_days=min_persistence_days,
        )
        if basis is None:
            continue

        elev_vals = [
            v for v in (_finite_float(e.elevation_m) for e in cluster_events) if v is not None
        ]
        mean_elev = sum(elev_vals) / len(elev_vals) if elev_vals else None
        fire_flag = any(bool(e.thermal_hotspot_detected) for e in cluster_events)
        union_geom = unary_union(cluster_geoms)
        raster_refs = [s.raster_ref for s in cluster_scenes if s.raster_ref]

        qualified.append(
            _ClusterCandidate(
                events=cluster_events,
                event_ids=event_ids,
                union_geom=union_geom,
                total_hectares_lost=total_ha,
                first_detected_at=first_dt,
                last_detected_at=last_dt,
                span_days=span_days,
                age_days=age_days,
                persistence_days=persistence_days,
                qualification_basis=basis,
                mean_ndvi_delta=mean_ndvi_delta,
                mean_elevation_m=mean_elev,
                fire_co_occurrence=fire_flag,
                raster_refs=raster_refs,
            )
        )

    return qualified


def _extract_snapshot_thermal_inputs(cluster: _ClusterCandidate) -> dict[str, float]:
    """Read optional Landsat thermal DN values stored in event feature_snapshots."""
    keys = (
        "landsat_st_b10_dn",
        "reference_st_b10_dn",
        "landsat_b10_dn",
        "reference_b10_dn",
    )
    collected: dict[str, list[float]] = {k: [] for k in keys}
    for event in cluster.events:
        snap = event.feature_snapshot if isinstance(event.feature_snapshot, dict) else {}
        for k in keys:
            val = _finite_float(snap.get(k))
            if val is not None and val > 0.0:
                collected[k].append(val)
    return {k: sum(vals) / len(vals) for k, vals in collected.items() if vals}


def _resolve_cluster_municipality(
    db: Session,
    cluster: _ClusterCandidate,
) -> Municipality:
    event_ids = cluster.event_ids
    alerts = db.query(Alert).filter(Alert.event_id.in_(event_ids)).all()
    if alerts:
        counts: dict[Municipality, float] = {}
        area_by_event = {e.id: max(0.01, float(e.hectares_lost or 0.0)) for e in cluster.events}
        for alert in alerts:
            if alert.municipality is not None:
                mun = _coerce_municipality(alert.municipality)
                counts[mun] = counts.get(mun, 0.0) + area_by_event.get(alert.event_id, 1.0)
        if counts:
            return max(counts.items(), key=lambda item: item[1])[0]

    boundaries = db.query(MunicipalityBoundary).all()
    best_mun: Municipality | None = None
    best_area = 0.0
    for boundary in boundaries:
        b_geom = _to_shapely(boundary.geometry)
        if not b_geom.intersects(cluster.union_geom):
            continue
        inter_area = float(b_geom.intersection(cluster.union_geom).area)
        if inter_area >= best_area:
            best_area = inter_area
            best_mun = _coerce_municipality(boundary.municipality)
    if best_mun is not None:
        return best_mun

    return resolve_event_municipality_for_microclimate(db, cluster.events[0])


def _compute_cluster_lst_and_severity(
    cluster: _ClusterCandidate,
    *,
    landsat_st_b10_dn: float | None,
    reference_st_b10_dn: float | None,
    landsat_b10_dn: float | None,
    reference_b10_dn: float | None,
    sensor: str,
) -> dict[str, Any]:
    ndvi_pairs = [_resolve_ndvi_pair(e) for e in cluster.events]
    mean_ndvi_before = sum(p[0] for p in ndvi_pairs) / len(ndvi_pairs)
    mean_ndvi_after = sum(p[1] for p in ndvi_pairs) / len(ndvi_pairs)
    mean_ndvi_delta = cluster.mean_ndvi_delta

    snap_inputs = _extract_snapshot_thermal_inputs(cluster)
    raster_inputs: dict[str, float] = {}
    if (
        landsat_st_b10_dn is None
        and landsat_b10_dn is None
        and "landsat_st_b10_dn" not in snap_inputs
        and "landsat_b10_dn" not in snap_inputs
    ):
        raster_inputs = _sample_landsat_geotiff_thermal(cluster.union_geom, cluster.raster_refs)

    st_dn = _finite_float(landsat_st_b10_dn) or snap_inputs.get("landsat_st_b10_dn") or raster_inputs.get("landsat_st_b10_dn")
    ref_st_dn = _finite_float(reference_st_b10_dn) or snap_inputs.get("reference_st_b10_dn") or raster_inputs.get("reference_st_b10_dn")
    toa_dn = _finite_float(landsat_b10_dn) or snap_inputs.get("landsat_b10_dn")
    ref_toa_dn = _finite_float(reference_b10_dn) or snap_inputs.get("reference_b10_dn")

    elev = cluster.mean_elevation_m if cluster.mean_elevation_m is not None else DEFAULT_ELEVATION_M
    norm_sensor = _normalize_landsat_sensor(sensor)
    tb_obs_k: float | None = None
    tb_base_k: float | None = None

    if st_dn is not None:
        thermal_source = "landsat_st_b10"
        tb_obs_k, eps_after, obs_lst_c = compute_landsat_st_b10_lst_c(st_dn, mean_ndvi_after)
        if ref_st_dn is not None:
            tb_base_k, eps_before, base_lst_c = compute_landsat_st_b10_lst_c(
                ref_st_dn, mean_ndvi_before
            )
        else:
            eps_before = compute_surface_emissivity(mean_ndvi_before)
            base_lst_c = 26.5 - 0.0065 * max(0.0, elev - 100.0)
        delta_lst_c = obs_lst_c - base_lst_c
    elif toa_dn is not None:
        thermal_source = "landsat_b10_toa"
        tb_obs_k, eps_after, obs_lst_c = compute_landsat_b10_toa_lst_c(
            toa_dn, mean_ndvi_after, sensor=norm_sensor
        )
        if ref_toa_dn is not None:
            tb_base_k, eps_before, base_lst_c = compute_landsat_b10_toa_lst_c(
                ref_toa_dn, mean_ndvi_before, sensor=norm_sensor
            )
        else:
            eps_before = compute_surface_emissivity(mean_ndvi_before)
            base_lst_c = 26.5 - 0.0065 * max(0.0, elev - 100.0)
        delta_lst_c = obs_lst_c - base_lst_c
    else:
        thermal_source = "ndvi_energy_balance_fallback"
        eps_before, eps_after, base_lst_c, obs_lst_c, delta_lst_c = (
            compute_energy_balance_fallback_lst(
                mean_ndvi_before=mean_ndvi_before,
                mean_ndvi_after=mean_ndvi_after,
                mean_ndvi_delta=mean_ndvi_delta,
                total_hectares_lost=cluster.total_hectares_lost,
                mean_elevation_m=elev,
            )
        )

    if delta_lst_c >= 4.0 or (cluster.total_hectares_lost >= 20.0 and delta_lst_c >= 2.5):
        degradation_tier = "severe"
        severity = AlertSeverity.ELEVATED
    elif delta_lst_c >= 2.0:
        degradation_tier = "moderate"
        severity = AlertSeverity.WATCH
    else:
        degradation_tier = "mild"
        severity = AlertSeverity.NORMAL

    return {
        "mean_ndvi_before": round(mean_ndvi_before, 4),
        "mean_ndvi_after": round(mean_ndvi_after, 4),
        "mean_ndvi_delta": round(mean_ndvi_delta, 4),
        "emissivity_before": round(eps_before, 6),
        "emissivity_after": round(eps_after, 6),
        "baseline_lst_c": round(base_lst_c, 3),
        "observed_lst_c": round(obs_lst_c, 3),
        "lst_increase_c": round(delta_lst_c, 3),
        "thermal_source": thermal_source,
        "degradation_tier": degradation_tier,
        "severity": severity,
        "sensor": norm_sensor,
        "brightness_temp_observed_k": round(tb_obs_k, 3) if tb_obs_k is not None else None,
        "brightness_temp_baseline_k": round(tb_base_k, 3) if tb_base_k is not None else None,
        "mean_elevation_m": round(elev, 2),
    }


def _cluster_hash(event_ids: list[int], cluster_eps_m: float) -> str:
    payload = f"{sorted(event_ids)}:{round(float(cluster_eps_m), 2)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def analyze_microclimate_degradation(
    db: Session,
    *,
    municipality: Municipality | None = None,
    min_patch_hectares: float = 5.0,
    min_persistence_days: float = 30.0,
    cluster_eps_m: float = 500.0,
    landsat_st_b10_dn: float | None = None,
    reference_st_b10_dn: float | None = None,
    landsat_b10_dn: float | None = None,
    reference_b10_dn: float | None = None,
    sensor: str = "landsat-8",
    persist: bool = True,
    reference_now: datetime | None = None,
) -> list[MicroclimateReportFeature]:
    """Identify sustained wide-patch degradation clusters, estimate LST warming, and optionally persist."""
    ref_now = reference_now or _naive_utc_now()
    if is_postgis(db):
        clusters = _cluster_events_postgis(
            db,
            cluster_eps_m=cluster_eps_m,
            min_patch_hectares=min_patch_hectares,
            min_persistence_days=min_persistence_days,
            reference_now=ref_now,
        )
    else:
        clusters = _cluster_events_sqlite(
            db,
            cluster_eps_m=cluster_eps_m,
            min_patch_hectares=min_patch_hectares,
            min_persistence_days=min_persistence_days,
            reference_now=ref_now,
        )

    features: list[MicroclimateReportFeature] = []
    for cluster in clusters:
        resolved_mun = _resolve_cluster_municipality(db, cluster)
        if municipality is not None and resolved_mun != municipality:
            continue

        thermal = _compute_cluster_lst_and_severity(
            cluster,
            landsat_st_b10_dn=landsat_st_b10_dn,
            reference_st_b10_dn=reference_st_b10_dn,
            landsat_b10_dn=landsat_b10_dn,
            reference_b10_dn=reference_b10_dn,
            sensor=sensor,
        )
        c_hash = _cluster_hash(cluster.event_ids, cluster_eps_m)
        mun_label = _municipality_label(resolved_mun)
        lst_inc = thermal["lst_increase_c"]
        title = f"Sustained Micro-Climate Degradation — {mun_label} (+{lst_inc:.1f}°C LST)"
        fire_note = (
            " Active thermal/fire co-occurrence flagged."
            if cluster.fire_co_occurrence
            else ""
        )
        summary = (
            f"Cluster of {len(cluster.event_ids)} degradation event(s) in {mun_label} totaling "
            f"{cluster.total_hectares_lost:.2f} ha over {cluster.persistence_days:.1f} days "
            f"({cluster.qualification_basis}). Estimated LST rose from "
            f"{thermal['baseline_lst_c']:.2f}°C to {thermal['observed_lst_c']:.2f}°C "
            f"(+{lst_inc:.2f}°C) via {thermal['thermal_source']}.{fire_note} "
            f"Physics/GIS thermal estimate."
        )
        metrics_payload = {
            "cluster_eps_m": float(cluster_eps_m),
            "min_patch_hectares": float(min_patch_hectares),
            "min_persistence_days": float(min_persistence_days),
            "sensor": thermal["sensor"],
            "mean_elevation_m": thermal["mean_elevation_m"],
            "brightness_temp_observed_k": thermal["brightness_temp_observed_k"],
            "brightness_temp_baseline_k": thermal["brightness_temp_baseline_k"],
            "model_note": ENVIRONMENTAL_MODEL_NOTE,
        }

        now_ts = _naive_utc_now()
        report_id: int | None = None
        if persist:
            existing = (
                db.query(MicroclimateReport)
                .filter(MicroclimateReport.cluster_hash == c_hash)
                .first()
            )
            geom_wkb = from_shape(cluster.union_geom, srid=4326)
            if existing is None:
                row = MicroclimateReport(
                    cluster_hash=c_hash,
                    municipality=resolved_mun,
                    geometry=geom_wkb,
                    event_ids=cluster.event_ids,
                    event_count=len(cluster.event_ids),
                    total_hectares_lost=round(cluster.total_hectares_lost, 4),
                    persistence_days=round(cluster.persistence_days, 2),
                    qualification_basis=cluster.qualification_basis,
                    first_detected_at=cluster.first_detected_at,
                    last_detected_at=cluster.last_detected_at,
                    mean_ndvi_before=thermal["mean_ndvi_before"],
                    mean_ndvi_after=thermal["mean_ndvi_after"],
                    mean_ndvi_delta=thermal["mean_ndvi_delta"],
                    emissivity_before=thermal["emissivity_before"],
                    emissivity_after=thermal["emissivity_after"],
                    baseline_lst_c=thermal["baseline_lst_c"],
                    observed_lst_c=thermal["observed_lst_c"],
                    lst_increase_c=lst_inc,
                    thermal_source=thermal["thermal_source"],
                    fire_thermal_co_occurrence=cluster.fire_co_occurrence,
                    severity=thermal["severity"],
                    degradation_tier=thermal["degradation_tier"],
                    title=title,
                    summary=summary,
                    metrics_json=metrics_payload,
                    generated_at=now_ts,
                )
                db.add(row)
                db.flush()
                report_id = row.id
                now_ts = row.generated_at
            else:
                existing.municipality = resolved_mun
                existing.geometry = geom_wkb
                existing.event_ids = cluster.event_ids
                existing.event_count = len(cluster.event_ids)
                existing.total_hectares_lost = round(cluster.total_hectares_lost, 4)
                existing.persistence_days = round(cluster.persistence_days, 2)
                existing.qualification_basis = cluster.qualification_basis
                existing.first_detected_at = cluster.first_detected_at
                existing.last_detected_at = cluster.last_detected_at
                existing.mean_ndvi_before = thermal["mean_ndvi_before"]
                existing.mean_ndvi_after = thermal["mean_ndvi_after"]
                existing.mean_ndvi_delta = thermal["mean_ndvi_delta"]
                existing.emissivity_before = thermal["emissivity_before"]
                existing.emissivity_after = thermal["emissivity_after"]
                existing.baseline_lst_c = thermal["baseline_lst_c"]
                existing.observed_lst_c = thermal["observed_lst_c"]
                existing.lst_increase_c = lst_inc
                existing.thermal_source = thermal["thermal_source"]
                existing.fire_thermal_co_occurrence = cluster.fire_co_occurrence
                existing.severity = thermal["severity"]
                existing.degradation_tier = thermal["degradation_tier"]
                existing.title = title
                existing.summary = summary
                existing.metrics_json = metrics_payload
                existing.generated_at = now_ts
                db.flush()
                report_id = existing.id

        geojson = geometry_to_geojson(cluster.union_geom, precision=5)
        centroid = _geometry_centroid(cluster.union_geom)
        features.append(
            MicroclimateReportFeature(
                id=report_id if report_id is not None else c_hash,
                geometry=geojson,
                properties=MicroclimateReportProperties(
                    id=report_id,
                    cluster_hash=c_hash,
                    municipality=resolved_mun.value,
                    event_ids=cluster.event_ids,
                    event_count=len(cluster.event_ids),
                    total_hectares_lost=round(cluster.total_hectares_lost, 4),
                    persistence_days=round(cluster.persistence_days, 2),
                    qualification_basis=cluster.qualification_basis,
                    first_detected_at=cluster.first_detected_at,
                    last_detected_at=cluster.last_detected_at,
                    mean_ndvi_before=thermal["mean_ndvi_before"],
                    mean_ndvi_after=thermal["mean_ndvi_after"],
                    mean_ndvi_delta=thermal["mean_ndvi_delta"],
                    emissivity_before=thermal["emissivity_before"],
                    emissivity_after=thermal["emissivity_after"],
                    baseline_lst_c=thermal["baseline_lst_c"],
                    observed_lst_c=thermal["observed_lst_c"],
                    lst_increase_c=lst_inc,
                    thermal_source=thermal["thermal_source"],
                    fire_thermal_co_occurrence=cluster.fire_co_occurrence,
                    severity=thermal["severity"].value,
                    degradation_tier=thermal["degradation_tier"],
                    title=title,
                    summary=summary,
                    metrics=metrics_payload,
                    generated_at=now_ts,
                    centroid=centroid,
                ),
            )
        )

    if persist:
        db.commit()

    features.sort(key=lambda f: f.properties.lst_increase_c, reverse=True)
    return features


# ---------------------------------------------------------------------------
# Serialization & Query Builders for Routers
# ---------------------------------------------------------------------------


def _parse_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


def _parse_json_dict(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def erosion_alert_to_item(row: EnvironmentalRiskAlert) -> ErosionAlertItemOut:
    geojson = geometry_to_geojson(row.geometry, precision=5)
    centroid = _geometry_centroid(row.geometry)
    actions = [str(a) for a in _parse_json_list(row.recommended_actions)]
    return ErosionAlertItemOut(
        id=row.id,
        event_id=row.event_id,
        alert_id=row.alert_id,
        alert_type=_enum_str(row.alert_type),
        municipality=_enum_str(row.municipality),
        severity=_enum_str(row.severity),
        risk_level=row.risk_level,
        status=_enum_str(row.status),
        slope_deg=float(row.slope_deg),
        hectares_lost=float(row.hectares_lost),
        ndvi_delta=float(row.ndvi_delta),
        rainfall_7d_mm=float(row.rainfall_7d_mm) if row.rainfall_7d_mm is not None else None,
        landslide_susceptibility_index=float(row.landslide_susceptibility_index),
        soil_loss_t_ha_yr=float(row.soil_loss_t_ha_yr),
        title=row.title,
        summary=row.summary,
        recommended_actions=actions,
        generated_at=row.generated_at,
        acknowledged_at=row.acknowledged_at,
        centroid=centroid,
        geometry=geojson,
        model_note=ENVIRONMENTAL_MODEL_NOTE,
        disclaimer=ENVIRONMENTAL_MODEL_NOTE,
    )


def erosion_alert_to_feature(row: EnvironmentalRiskAlert) -> ErosionAlertFeature:
    geojson = geometry_to_geojson(row.geometry, precision=5)
    centroid = _geometry_centroid(row.geometry)
    actions = [str(a) for a in _parse_json_list(row.recommended_actions)]
    return ErosionAlertFeature(
        id=row.id,
        geometry=geojson,
        properties=ErosionAlertProperties(
            id=row.id,
            event_id=row.event_id,
            alert_id=row.alert_id,
            alert_type=_enum_str(row.alert_type),
            municipality=_enum_str(row.municipality),
            severity=_enum_str(row.severity),
            risk_level=row.risk_level,
            status=_enum_str(row.status),
            slope_deg=float(row.slope_deg),
            hectares_lost=float(row.hectares_lost),
            ndvi_delta=float(row.ndvi_delta),
            rainfall_7d_mm=float(row.rainfall_7d_mm) if row.rainfall_7d_mm is not None else None,
            landslide_susceptibility_index=float(row.landslide_susceptibility_index),
            soil_loss_t_ha_yr=float(row.soil_loss_t_ha_yr),
            title=row.title,
            summary=row.summary,
            recommended_actions=actions,
            generated_at=row.generated_at,
            acknowledged_at=row.acknowledged_at,
            centroid=centroid,
        ),
    )


def microclimate_report_to_feature(row: MicroclimateReport) -> MicroclimateReportFeature:
    geojson = geometry_to_geojson(row.geometry, precision=5)
    centroid = _geometry_centroid(row.geometry)
    event_ids = [int(eid) for eid in _parse_json_list(row.event_ids)]
    metrics = _parse_json_dict(row.metrics_json)
    return MicroclimateReportFeature(
        id=row.id,
        geometry=geojson,
        properties=MicroclimateReportProperties(
            id=row.id,
            cluster_hash=row.cluster_hash,
            municipality=_enum_str(row.municipality),
            event_ids=event_ids,
            event_count=int(row.event_count),
            total_hectares_lost=float(row.total_hectares_lost),
            persistence_days=float(row.persistence_days),
            qualification_basis=row.qualification_basis,
            first_detected_at=row.first_detected_at,
            last_detected_at=row.last_detected_at,
            mean_ndvi_before=float(row.mean_ndvi_before),
            mean_ndvi_after=float(row.mean_ndvi_after),
            mean_ndvi_delta=float(row.mean_ndvi_delta),
            emissivity_before=float(row.emissivity_before),
            emissivity_after=float(row.emissivity_after),
            baseline_lst_c=float(row.baseline_lst_c),
            observed_lst_c=float(row.observed_lst_c),
            lst_increase_c=float(row.lst_increase_c),
            thermal_source=row.thermal_source,
            fire_thermal_co_occurrence=bool(row.fire_thermal_co_occurrence),
            severity=_enum_str(row.severity),
            degradation_tier=row.degradation_tier,
            title=row.title,
            summary=row.summary,
            metrics=metrics,
            generated_at=row.generated_at,
            centroid=centroid,
        ),
    )


def build_erosion_feature_collection(
    rows: list[EnvironmentalRiskAlert],
    *,
    total_count: int,
    municipality_scope: Municipality | None,
) -> ErosionAlertFeatureCollection:
    features = [erosion_alert_to_feature(row) for row in rows]
    return ErosionAlertFeatureCollection(
        features=features,
        metadata=ErosionAlertCollectionMetadata(
            generated_at=_naive_utc_now(),
            total_count=total_count,
            returned_count=len(features),
            critical_count=sum(1 for f in features if f.properties.risk_level == "critical"),
            high_count=sum(1 for f in features if f.properties.risk_level == "high"),
            watch_count=sum(1 for f in features if f.properties.risk_level == "watch"),
            municipality_scope=municipality_scope.value if municipality_scope else None,
            model_note=ENVIRONMENTAL_MODEL_NOTE,
            disclaimer=ENVIRONMENTAL_MODEL_NOTE,
        ),
    )


def build_microclimate_feature_collection(
    features: list[MicroclimateReportFeature],
    *,
    total_count: int,
    municipality_scope: Municipality | None,
    persisted: bool | None = None,
) -> MicroclimateReportFeatureCollection:
    return MicroclimateReportFeatureCollection(
        features=features,
        metadata=MicroclimateCollectionMetadata(
            generated_at=_naive_utc_now(),
            total_count=total_count,
            returned_count=len(features),
            severe_count=sum(1 for f in features if f.properties.degradation_tier == "severe"),
            moderate_count=sum(1 for f in features if f.properties.degradation_tier == "moderate"),
            mild_count=sum(1 for f in features if f.properties.degradation_tier == "mild"),
            persisted=persisted,
            municipality_scope=municipality_scope.value if municipality_scope else None,
            model_note=ENVIRONMENTAL_MODEL_NOTE,
            disclaimer=ENVIRONMENTAL_MODEL_NOTE,
        ),
    )


def build_environmental_alerts_summary(
    db: Session,
    *,
    municipality_scope: Municipality | None,
) -> EnvironmentalAlertsSummaryOut:
    erosion_q = db.query(EnvironmentalRiskAlert).filter(
        EnvironmentalRiskAlert.alert_type == EnvironmentalAlertType.EROSION_LANDSLIDE
    )
    report_q = db.query(MicroclimateReport)

    if municipality_scope is not None:
        erosion_q = erosion_q.filter(EnvironmentalRiskAlert.municipality == municipality_scope)
        report_q = report_q.filter(MicroclimateReport.municipality == municipality_scope)

    erosion_rows = erosion_q.all()
    report_rows = report_q.all()

    active_erosion = [r for r in erosion_rows if r.status != AlertStatus.ACKNOWLEDGED]
    max_slope = max((float(r.slope_deg) for r in erosion_rows), default=None)
    max_lsi = max(
        (float(r.landslide_susceptibility_index) for r in erosion_rows),
        default=None,
    )
    max_soil_loss = max((float(r.soil_loss_t_ha_yr) for r in erosion_rows), default=None)

    peak_lst = max((float(r.lst_increase_c) for r in report_rows), default=None)
    total_degraded_ha = round(
        sum(float(r.total_hectares_lost) for r in report_rows),
        4,
    )

    muns = (
        [municipality_scope]
        if municipality_scope is not None
        else [Municipality.NORZAGARAY, Municipality.DRT, Municipality.SAN_JOSE_DEL_MONTE]
    )
    by_municipality: list[MunicipalityEnvironmentalSummary] = []
    for mun in muns:
        mun_erosion = [r for r in active_erosion if r.municipality == mun]
        mun_reports = [r for r in report_rows if r.municipality == mun]
        by_municipality.append(
            MunicipalityEnvironmentalSummary(
                municipality=mun.value,
                active_erosion_count=len(mun_erosion),
                critical_erosion_count=sum(1 for r in mun_erosion if r.risk_level == "critical"),
                high_erosion_count=sum(1 for r in mun_erosion if r.risk_level == "high"),
                watch_erosion_count=sum(1 for r in mun_erosion if r.risk_level == "watch"),
                microclimate_report_count=len(mun_reports),
                severe_microclimate_count=sum(
                    1 for r in mun_reports if r.degradation_tier == "severe"
                ),
                peak_lst_increase_c=max(
                    (float(r.lst_increase_c) for r in mun_reports),
                    default=None,
                ),
                total_degraded_hectares=round(
                    sum(float(r.total_hectares_lost) for r in mun_reports),
                    4,
                ),
            )
        )

    return EnvironmentalAlertsSummaryOut(
        active_erosion_count=len(active_erosion),
        total_erosion_count=len(erosion_rows),
        critical_erosion_count=sum(1 for r in active_erosion if r.risk_level == "critical"),
        high_erosion_count=sum(1 for r in active_erosion if r.risk_level == "high"),
        watch_erosion_count=sum(1 for r in active_erosion if r.risk_level == "watch"),
        max_slope_deg=round(max_slope, 2) if max_slope is not None else None,
        max_landslide_susceptibility_index=round(max_lsi, 4) if max_lsi is not None else None,
        max_soil_loss_t_ha_yr=round(max_soil_loss, 2) if max_soil_loss is not None else None,
        microclimate_report_count=len(report_rows),
        severe_microclimate_count=sum(
            1 for r in report_rows if r.degradation_tier == "severe"
        ),
        moderate_microclimate_count=sum(
            1 for r in report_rows if r.degradation_tier == "moderate"
        ),
        mild_microclimate_count=sum(
            1 for r in report_rows if r.degradation_tier == "mild"
        ),
        peak_lst_increase_c=round(peak_lst, 3) if peak_lst is not None else None,
        total_degraded_hectares=total_degraded_ha,
        by_municipality=by_municipality,
        model_note=ENVIRONMENTAL_MODEL_NOTE,
        disclaimer=ENVIRONMENTAL_MODEL_NOTE,
    )
