"""Dynamic Hydrological Runoff Simulator service (Manning's n + SCS-CN + PostGIS routing)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from typing import Any

from geoalchemy2.shape import from_shape, to_shape
from shapely.geometry import LineString, Point, box, shape
from shapely.geometry.base import BaseGeometry
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.enums import DetectorLayer, Municipality, RunoffRiskTier
from app.models.models import (
    DegradationEvent,
    FloodReport,
    MunicipalityBoundary,
    RunoffSimulation,
)
from app.schemas.hydrology import (
    HydrographPoint,
    HydrologyCentroid,
    HydrologyEventDossierOut,
    HydrologyFeature,
    HydrologyFeatureCollection,
    HydrologyFeatureCollectionMetadata,
    HydrologyHydraulicsOut,
    HydrologyMunicipalityBreakdown,
    HydrologySimulationProperties,
    HydrologySimulationResultOut,
    HydrologySummaryOut,
    RunoffSimulateRequest,
)
from app.services.spatial_utils import (
    DAM_RECEPTORS,
    estimate_angat_slope_deg,
    geometry_to_geojson,
    is_postgis,
    metric_area_ha,
    metric_distance_m,
)

HYDROLOGY_DISCLAIMER = (
    "Physics-based watershed runoff estimates (Manning's n overland roughness, "
    "kinematic-wave time of concentration, and SCS-CN monsoon modeling with "
    "Huang et al. steep-slope correction) for DRRMO decision support; "
    "complement with PAGASA/NWRB real-time gauge telemetry."
)

NDVI_SOIL = 0.15
NDVI_FOREST = 0.80
DEFAULT_PRE_NDVI = 0.78
MANNINGS_N_BARE = 0.035
MANNINGS_N_FOREST = 0.40
HYDROGRAPH_POINTS = 15

MONSOON_PRESETS: dict[str, dict[str, Any]] = {
    "moderate_monsoon": {
        "label": "Moderate Monsoon (100mm / 6h)",
        "rainfall_mm": 100.0,
        "duration_hours": 6.0,
    },
    "habagat_heavy": {
        "label": "Habagat Heavy / PAGASA Red Warning (200mm / 6h)",
        "rainfall_mm": 200.0,
        "duration_hours": 6.0,
    },
    "extreme_typhoon": {
        "label": "Extreme Typhoon / Ondoy-Ulysses Class (350mm / 6h)",
        "rainfall_mm": 350.0,
        "duration_hours": 6.0,
    },
}

LIGHT_RAIN_24H_SCENARIO: dict[str, Any] = {
    "scenario_name": "light_rain_24h",
    "label": "Light Rain / Live Forecast Reference (10mm / 24h)",
    "rainfall_mm": 10.0,
    "duration_hours": 24.0,
}

_MUNICIPALITY_CENTERS: dict[Municipality, tuple[float, float]] = {
    Municipality.NORZAGARAY: (121.055, 14.920),
    Municipality.DRT: (121.150, 15.025),
    Municipality.SAN_JOSE_DEL_MONTE: (121.015, 14.855),
}

POSTGIS_DOWNSTREAM_ROUTING_SQL = """
WITH evt AS (
    SELECT id, geometry, ST_Centroid(geometry) AS centroid_geom
    FROM degradation_events
    WHERE id = :event_id
),
dam_receptors(dam_name, dam_lon, dam_lat) AS (
    VALUES
        ('Angat Dam', 121.158, 14.918),
        ('Ipo Dam', 121.148, 14.872),
        ('Bustos Dam', 120.935, 14.957)
),
nearest_dam AS (
    SELECT
        d.dam_name,
        ST_Distance(
            evt.centroid_geom::geography,
            ST_SetSRID(ST_MakePoint(d.dam_lon, d.dam_lat), 4326)::geography
        ) / 1000.0 AS distance_to_dam_km,
        ST_AsGeoJSON(
            ST_MakeLine(
                evt.centroid_geom,
                ST_SetSRID(ST_MakePoint(d.dam_lon, d.dam_lat), 4326)
            ),
            5
        ) AS flow_path_geojson
    FROM evt
    CROSS JOIN dam_receptors d
    ORDER BY distance_to_dam_km ASC
    LIMIT 1
),
resolved_mun AS (
    SELECT mb.municipality
    FROM evt
    JOIN municipality_boundaries mb ON ST_Intersects(mb.geometry, evt.geometry)
    ORDER BY ST_Area(ST_Intersection(mb.geometry, evt.geometry)) DESC
    LIMIT 1
)
SELECT
    ST_Y(evt.centroid_geom) AS centroid_lat,
    ST_X(evt.centroid_geom) AS centroid_lon,
    nd.dam_name AS downstream_dam,
    nd.distance_to_dam_km,
    nd.flow_path_geojson,
    rm.municipality AS resolved_municipality
FROM evt
LEFT JOIN nearest_dam nd ON TRUE
LEFT JOIN resolved_mun rm ON TRUE
""".strip()

POSTGIS_DOWNSTREAM_ROUTING_WKT_SQL = """
WITH evt AS (
    SELECT
        ST_GeomFromText(:geometry_wkt, 4326) AS geometry,
        ST_Centroid(ST_GeomFromText(:geometry_wkt, 4326)) AS centroid_geom
),
dam_receptors(dam_name, dam_lon, dam_lat) AS (
    VALUES
        ('Angat Dam', 121.158, 14.918),
        ('Ipo Dam', 121.148, 14.872),
        ('Bustos Dam', 120.935, 14.957)
),
nearest_dam AS (
    SELECT
        d.dam_name,
        ST_Distance(
            evt.centroid_geom::geography,
            ST_SetSRID(ST_MakePoint(d.dam_lon, d.dam_lat), 4326)::geography
        ) / 1000.0 AS distance_to_dam_km,
        ST_AsGeoJSON(
            ST_MakeLine(
                evt.centroid_geom,
                ST_SetSRID(ST_MakePoint(d.dam_lon, d.dam_lat), 4326)
            ),
            5
        ) AS flow_path_geojson
    FROM evt
    CROSS JOIN dam_receptors d
    ORDER BY distance_to_dam_km ASC
    LIMIT 1
),
resolved_mun AS (
    SELECT mb.municipality
    FROM evt
    JOIN municipality_boundaries mb ON ST_Intersects(mb.geometry, evt.geometry)
    ORDER BY ST_Area(ST_Intersection(mb.geometry, evt.geometry)) DESC
    LIMIT 1
)
SELECT
    ST_Y(evt.centroid_geom) AS centroid_lat,
    ST_X(evt.centroid_geom) AS centroid_lon,
    nd.dam_name AS downstream_dam,
    nd.distance_to_dam_km,
    nd.flow_path_geojson,
    rm.municipality AS resolved_municipality
FROM evt
LEFT JOIN nearest_dam nd ON TRUE
LEFT JOIN resolved_mun rm ON TRUE
""".strip()


@dataclass(frozen=True)
class HydraulicsComputation:
    """Intermediate physics outputs for a single runoff simulation."""

    scenario_name: str
    scenario_label: str
    rainfall_mm: float
    duration_hours: float
    antecedent_rain_7d_mm: float | None
    amc_condition: str
    slope_deg: float
    slope_estimated: bool
    hectares_affected: float
    ndvi_pre: float
    ndvi_post: float
    canopy_cover_pre: float
    canopy_cover_post: float
    mannings_n_pre: float
    mannings_n_post: float
    mannings_n_reduction_pct: float
    curve_number_pre: float
    curve_number_post: float
    runoff_depth_pre_mm: float
    runoff_depth_post_mm: float
    velocity_pre_ms: float
    velocity_post_ms: float
    time_of_concentration_pre_min: float
    time_of_concentration_post_min: float
    time_to_peak_pre_hr: float
    time_to_peak_post_hr: float
    runoff_volume_pre_m3: float
    runoff_volume_post_m3: float
    flood_volume_delta_m3: float
    peak_discharge_pre_m3s: float
    peak_discharge_post_m3s: float
    peak_discharge_delta_m3s: float
    risk_tier: RunoffRiskTier


@dataclass(frozen=True)
class DownstreamRoutingResult:
    """Resolved downstream dam receptor, distance, flow line, municipality, and barangays."""

    centroid_lon: float
    centroid_lat: float
    downstream_dam: str
    distance_to_dam_km: float
    flow_path_geojson: dict[str, Any]
    municipality: Municipality
    downstream_barangays: list[str]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _mun_str(value: Municipality | str | None) -> str:
    if value is None:
        return Municipality.NORZAGARAY.value
    if isinstance(value, Municipality):
        return value.value
    return str(value).strip().lower()


def _mun_enum(value: Municipality | str | None) -> Municipality:
    if isinstance(value, Municipality):
        return value
    if value is None:
        return Municipality.NORZAGARAY
    return Municipality(str(value).strip().lower())


def canopy_cover_from_ndvi(ndvi: float) -> float:
    """Compute fractional canopy cover C(NDVI) in [0, 1] from spectral NDVI."""
    scaled = _clamp((float(ndvi) - NDVI_SOIL) / (NDVI_FOREST - NDVI_SOIL), 0.0, 1.0)
    return scaled * scaled


def mannings_n_from_canopy(canopy_cover: float) -> float:
    """Compute Engman/TR-55 overland Manning's roughness n(C) from canopy cover."""
    c = _clamp(float(canopy_cover), 0.0, 1.0)
    return MANNINGS_N_BARE + (MANNINGS_N_FOREST - MANNINGS_N_BARE) * (c ** 1.35)


def resolve_event_ndvi_pair(
    feature_snapshot: Any,
    ndvi_delta: float,
    *,
    ndvi_pre_override: float | None = None,
) -> tuple[float, float]:
    """Resolve (ndvi_pre, ndvi_post) from feature_snapshot or fallback to defaults."""
    snap = feature_snapshot if isinstance(feature_snapshot, dict) else {}
    raw_pre = snap.get("pre_ndvi")
    raw_post = snap.get("ndvi")

    if ndvi_pre_override is not None and _is_finite_number(ndvi_pre_override):
        ndvi_pre = _clamp(float(ndvi_pre_override), -1.0, 1.0)
    elif _is_finite_number(raw_pre):
        ndvi_pre = _clamp(float(raw_pre), -1.0, 1.0)
    else:
        ndvi_pre = DEFAULT_PRE_NDVI

    if ndvi_pre_override is None and _is_finite_number(raw_post):
        ndvi_post = _clamp(float(raw_post), -1.0, 1.0)
    else:
        ndvi_post = _clamp(ndvi_pre + float(ndvi_delta), 0.05, 0.90)

    return round(ndvi_pre, 4), round(ndvi_post, 4)


def amc_adjusted_curve_number(
    base_cn_ii: float,
    antecedent_rain_7d_mm: float | None,
) -> tuple[float, str]:
    """Apply NRCS Antecedent Moisture Condition (AMC-I/II/III) adjustment to CN_II."""
    if antecedent_rain_7d_mm is not None and float(antecedent_rain_7d_mm) >= 100.0:
        cn_eff = (23.0 * base_cn_ii) / (10.0 + 0.13 * base_cn_ii)
        return cn_eff, "wet_amc3"
    if antecedent_rain_7d_mm is not None and float(antecedent_rain_7d_mm) < 25.0:
        cn_eff = (4.2 * base_cn_ii) / (10.0 - 0.058 * base_cn_ii)
        return cn_eff, "dry_amc1"
    return base_cn_ii, "normal_amc2"


def huang_slope_adjusted_cn(cn_eff: float, slope_tangent: float) -> float:
    """Apply Huang et al. (2006) steep-slope correction and clamp to [35.0, 98.0]."""
    adjusted = cn_eff * (322.79 + 15.63 * slope_tangent) / (slope_tangent + 323.52)
    return _clamp(adjusted, 35.0, 98.0)


def scs_runoff_depth_mm(rainfall_mm: float, curve_number_adj: float) -> float:
    """Compute direct SCS-CN storm runoff depth Q (mm)."""
    s_ret = (25400.0 / curve_number_adj) - 254.0
    i_a = 0.2 * s_ret
    if rainfall_mm <= i_a:
        return 0.0
    excess = rainfall_mm - i_a
    return (excess * excess) / (excess + s_ret)


def _resolve_scenario_label(scenario_name: str, rainfall_mm: float, duration_hours: float) -> str:
    preset_info = MONSOON_PRESETS.get(scenario_name)
    if preset_info is not None:
        return str(preset_info["label"])
    if scenario_name == LIGHT_RAIN_24H_SCENARIO["scenario_name"]:
        return str(LIGHT_RAIN_24H_SCENARIO["label"])
    return f"Custom Storm ({rainfall_mm:.0f}mm / {duration_hours:.1f}h)"


def classify_runoff_risk_tier(
    *,
    flood_volume_delta_m3: float,
    runoff_volume_pre_m3: float = 0.0,
    peak_discharge_pre_m3s: float = 0.0,
    peak_discharge_delta_m3s: float,
    slope_deg: float,
) -> RunoffRiskTier:
    """Classify hydrological flash-flood escalation into RunoffRiskTier.

    Uses absolute physical thresholds on runoff volume delta, peak discharge
    delta, and steep-slope terrain hazard so risk tiers escalate monotonically
    with rainfall intensity.
    """
    _ = (runoff_volume_pre_m3, peak_discharge_pre_m3s)
    vol_delta = max(0.0, float(flood_volume_delta_m3))
    qp_delta = max(0.0, float(peak_discharge_delta_m3s))
    slope = float(slope_deg)

    if (
        vol_delta >= 5000.0
        or qp_delta >= 0.45
        or (slope >= 30.0 and (vol_delta >= 2500.0 or qp_delta >= 0.22))
    ):
        return RunoffRiskTier.CRITICAL
    if (
        vol_delta >= 1500.0
        or qp_delta >= 0.16
        or (slope >= 25.0 and (vol_delta >= 1200.0 or qp_delta >= 0.12))
    ):
        return RunoffRiskTier.HIGH
    if (
        vol_delta >= 300.0
        or qp_delta >= 0.08
        or (slope >= 20.0 and vol_delta >= 200.0)
    ):
        return RunoffRiskTier.MODERATE
    return RunoffRiskTier.LOW


def compute_runoff_hydraulics(
    *,
    hectares_affected: float,
    slope_deg: float,
    slope_estimated: bool,
    ndvi_pre: float,
    ndvi_post: float,
    rainfall_mm: float,
    duration_hours: float,
    antecedent_rain_7d_mm: float | None = None,
    scenario_name: str = "habagat_heavy",
) -> HydraulicsComputation:
    """Run the full Manning's n, kinematic-wave, SCS-CN, and NRCS peak model."""
    ha = max(0.01, float(hectares_affected))
    area_m2 = ha * 10000.0
    theta_deg = _clamp(float(slope_deg), 1.0, 60.0)
    slope_tan = math.tan(math.radians(theta_deg))

    p_mm = max(1.0, float(rainfall_mm))
    dur_hr = max(0.1, float(duration_hours))
    intensity_mm_hr = p_mm / dur_hr

    canopy_pre = canopy_cover_from_ndvi(ndvi_pre)
    canopy_post = canopy_cover_from_ndvi(ndvi_post)

    n_pre = mannings_n_from_canopy(canopy_pre)
    n_post = mannings_n_from_canopy(canopy_post)
    n_reduction_pct = ((n_pre - n_post) / n_pre * 100.0) if n_pre > 0 else 0.0

    r_h = _clamp(0.012 * ((intensity_mm_hr / 50.0) ** 0.4), 0.005, 0.045)
    flow_length_m = max(30.0, math.sqrt(area_m2))

    r_h_2_3 = r_h ** (2.0 / 3.0)
    slope_half = math.sqrt(slope_tan)
    v_pre = (1.0 / n_pre) * r_h_2_3 * slope_half
    v_post = (1.0 / n_post) * r_h_2_3 * slope_half

    denom_tc = (intensity_mm_hr ** 0.4) * (slope_tan ** 0.3)
    tc_pre_min = (6.94 * ((flow_length_m * n_pre) ** 0.6)) / denom_tc
    tc_post_min = (6.94 * ((flow_length_m * n_post) ** 0.6)) / denom_tc

    cn_ii_pre = 91.0 - 21.0 * canopy_pre
    cn_ii_post = 91.0 - 21.0 * canopy_post

    cn_eff_pre, amc_condition = amc_adjusted_curve_number(cn_ii_pre, antecedent_rain_7d_mm)
    cn_eff_post, _ = amc_adjusted_curve_number(cn_ii_post, antecedent_rain_7d_mm)

    cn_adj_pre = huang_slope_adjusted_cn(cn_eff_pre, slope_tan)
    cn_adj_post = huang_slope_adjusted_cn(cn_eff_post, slope_tan)

    q_pre_mm = scs_runoff_depth_mm(p_mm, cn_adj_pre)
    q_post_mm = scs_runoff_depth_mm(p_mm, cn_adj_post)

    vol_pre_m3 = (q_pre_mm / 1000.0) * area_m2
    vol_post_m3 = (q_post_mm / 1000.0) * area_m2
    vol_delta_m3 = max(0.0, vol_post_m3 - vol_pre_m3)

    tp_pre_hr = (dur_hr / 2.0) + 0.6 * (tc_pre_min / 60.0)
    tp_post_hr = (dur_hr / 2.0) + 0.6 * (tc_post_min / 60.0)

    area_km2 = ha / 100.0
    qp_pre_m3s = (0.208 * area_km2 * q_pre_mm) / tp_pre_hr
    qp_post_m3s = (0.208 * area_km2 * q_post_mm) / tp_post_hr
    qp_delta_m3s = max(0.0, qp_post_m3s - qp_pre_m3s)

    risk_tier = classify_runoff_risk_tier(
        flood_volume_delta_m3=vol_delta_m3,
        runoff_volume_pre_m3=vol_pre_m3,
        peak_discharge_pre_m3s=qp_pre_m3s,
        peak_discharge_delta_m3s=qp_delta_m3s,
        slope_deg=theta_deg,
    )

    scenario_label = _resolve_scenario_label(scenario_name, p_mm, dur_hr)

    return HydraulicsComputation(
        scenario_name=scenario_name,
        scenario_label=scenario_label,
        rainfall_mm=round(p_mm, 2),
        duration_hours=round(dur_hr, 2),
        antecedent_rain_7d_mm=(
            round(float(antecedent_rain_7d_mm), 2)
            if antecedent_rain_7d_mm is not None
            else None
        ),
        amc_condition=amc_condition,
        slope_deg=round(theta_deg, 2),
        slope_estimated=bool(slope_estimated),
        hectares_affected=round(ha, 4),
        ndvi_pre=round(float(ndvi_pre), 4),
        ndvi_post=round(float(ndvi_post), 4),
        canopy_cover_pre=round(canopy_pre, 4),
        canopy_cover_post=round(canopy_post, 4),
        mannings_n_pre=round(n_pre, 4),
        mannings_n_post=round(n_post, 4),
        mannings_n_reduction_pct=round(n_reduction_pct, 2),
        curve_number_pre=round(cn_adj_pre, 2),
        curve_number_post=round(cn_adj_post, 2),
        runoff_depth_pre_mm=round(q_pre_mm, 2),
        runoff_depth_post_mm=round(q_post_mm, 2),
        velocity_pre_ms=round(v_pre, 4),
        velocity_post_ms=round(v_post, 4),
        time_of_concentration_pre_min=round(tc_pre_min, 2),
        time_of_concentration_post_min=round(tc_post_min, 2),
        time_to_peak_pre_hr=round(tp_pre_hr, 4),
        time_to_peak_post_hr=round(tp_post_hr, 4),
        runoff_volume_pre_m3=round(vol_pre_m3, 2),
        runoff_volume_post_m3=round(vol_post_m3, 2),
        flood_volume_delta_m3=round(vol_delta_m3, 2),
        peak_discharge_pre_m3s=round(qp_pre_m3s, 4),
        peak_discharge_post_m3s=round(qp_post_m3s, 4),
        peak_discharge_delta_m3s=round(qp_delta_m3s, 4),
        risk_tier=risk_tier,
    )


def compute_light_rain_reference(
    *,
    hectares_affected: float,
    slope_deg: float,
    slope_estimated: bool = False,
    ndvi_pre: float = DEFAULT_PRE_NDVI,
    ndvi_post: float = 0.35,
    antecedent_rain_7d_mm: float | None = None,
) -> HydraulicsComputation:
    """Compute the optional 24h light-rain (10 mm / 24h) live-forecast reference scenario."""
    return compute_runoff_hydraulics(
        hectares_affected=hectares_affected,
        slope_deg=slope_deg,
        slope_estimated=slope_estimated,
        ndvi_pre=ndvi_pre,
        ndvi_post=ndvi_post,
        rainfall_mm=float(LIGHT_RAIN_24H_SCENARIO["rainfall_mm"]),
        duration_hours=float(LIGHT_RAIN_24H_SCENARIO["duration_hours"]),
        antecedent_rain_7d_mm=antecedent_rain_7d_mm,
        scenario_name=str(LIGHT_RAIN_24H_SCENARIO["scenario_name"]),
    )


def _triangular_ordinance(t_hr: float, t_peak_hr: float, q_peak_m3s: float) -> float:
    """Evaluate NRCS triangular unit hydrograph discharge at time t_hr."""
    if t_hr <= 0.0 or t_peak_hr <= 0.0 or q_peak_m3s <= 0.0:
        return 0.0
    t_base_hr = 2.67 * t_peak_hr
    if t_hr >= t_base_hr:
        return 0.0
    if t_hr <= t_peak_hr:
        return q_peak_m3s * (t_hr / t_peak_hr)
    recession_hr = t_base_hr - t_peak_hr
    return q_peak_m3s * max(0.0, (t_base_hr - t_hr) / recession_hr)


def build_triangular_hydrograph(
    *,
    time_to_peak_pre_hr: float,
    time_to_peak_post_hr: float,
    peak_discharge_pre_m3s: float,
    peak_discharge_post_m3s: float,
    num_points: int = HYDROGRAPH_POINTS,
) -> list[HydrographPoint]:
    """Generate a 15-point synthetic pre/post NRCS triangular hydrograph series."""
    count = max(2, int(num_points))
    t_max_hr = 2.67 * max(float(time_to_peak_pre_hr), float(time_to_peak_post_hr), 0.1)
    points: list[HydrographPoint] = []
    for idx in range(count):
        t_hr = t_max_hr * (idx / float(count - 1))
        q_pre = _triangular_ordinance(t_hr, time_to_peak_pre_hr, peak_discharge_pre_m3s)
        q_post = _triangular_ordinance(t_hr, time_to_peak_post_hr, peak_discharge_post_m3s)
        points.append(
            HydrographPoint(
                time_hr=round(t_hr, 4),
                time_min=round(t_hr * 60.0, 2),
                discharge_pre_m3s=round(q_pre, 4),
                discharge_post_m3s=round(q_post, 4),
                discharge_delta_m3s=round(max(0.0, q_post - q_pre), 4),
            )
        )
    return points


def _resolve_municipality_shapely(
    db: Session,
    geom_shapely: BaseGeometry,
) -> Municipality:
    """Resolve municipality polygon with largest spatial intersection via Shapely."""
    boundaries = db.query(MunicipalityBoundary).all()
    if not boundaries:
        return Municipality.NORZAGARAY

    best_mun: Municipality | None = None
    best_area = -1.0
    best_dist = float("inf")
    centroid = geom_shapely.centroid

    for mb in boundaries:
        poly = to_shape(mb.geometry)
        if poly is None or poly.is_empty:
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        mun_val = _mun_enum(mb.municipality)
        if geom_shapely.intersects(poly):
            area = float(geom_shapely.intersection(poly).area)
            if area > best_area:
                best_area = area
                best_mun = mun_val
        dist = float(centroid.distance(poly))
        if best_area < 0.0 and dist < best_dist:
            best_dist = dist
            best_mun = mun_val

    return best_mun or Municipality.NORZAGARAY


def _fetch_downstream_barangays(
    db: Session,
    municipality: Municipality,
    *,
    limit: int = 5,
) -> list[str]:
    """Return distinct downstream flood-prone barangays from FloodReport."""
    rows = (
        db.query(FloodReport.barangay)
        .filter(FloodReport.municipality == municipality)
        .order_by(FloodReport.report_date.desc(), FloodReport.id.desc())
        .all()
    )
    barangays: list[str] = []
    seen: set[str] = set()
    for (barangay_name,) in rows:
        if not barangay_name:
            continue
        cleaned = str(barangay_name).strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            barangays.append(cleaned)
            if len(barangays) >= limit:
                break
    return barangays


def resolve_downstream_routing(
    db: Session,
    *,
    geom_shapely: BaseGeometry,
    event_id: int | None = None,
    municipality_override: Municipality | None = None,
) -> DownstreamRoutingResult:
    """Route patch centroid to nearest dam receptor via PostGIS 3.5 or Shapely parity."""
    if is_postgis(db):
        row = None
        if event_id is not None:
            row = (
                db.execute(text(POSTGIS_DOWNSTREAM_ROUTING_SQL), {"event_id": int(event_id)})
                .mappings()
                .first()
            )
        else:
            row = (
                db.execute(
                    text(POSTGIS_DOWNSTREAM_ROUTING_WKT_SQL),
                    {"geometry_wkt": geom_shapely.wkt},
                )
                .mappings()
                .first()
            )
        if row is not None and row.get("downstream_dam"):
            resolved_mun = municipality_override or (
                _mun_enum(row["resolved_municipality"])
                if row.get("resolved_municipality")
                else Municipality.NORZAGARAY
            )
            raw_flow = row.get("flow_path_geojson")
            flow_json = (
                json.loads(raw_flow)
                if isinstance(raw_flow, str)
                else (raw_flow if isinstance(raw_flow, dict) else {})
            )
            barangays = _fetch_downstream_barangays(db, resolved_mun)
            return DownstreamRoutingResult(
                centroid_lon=round(float(row["centroid_lon"]), 5),
                centroid_lat=round(float(row["centroid_lat"]), 5),
                downstream_dam=str(row["downstream_dam"]),
                distance_to_dam_km=round(float(row["distance_to_dam_km"]), 3),
                flow_path_geojson=flow_json,
                municipality=resolved_mun,
                downstream_barangays=barangays,
            )

    # SQLite / Shapely metric parity branch
    centroid = geom_shapely.centroid
    best_dam_name = DAM_RECEPTORS[0][0]
    best_dam_lon = DAM_RECEPTORS[0][1]
    best_dam_lat = DAM_RECEPTORS[0][2]
    best_dist_km = float("inf")

    for dam_name, dam_lon, dam_lat in DAM_RECEPTORS:
        dist_km = metric_distance_m(centroid, Point(dam_lon, dam_lat)) / 1000.0
        if dist_km < best_dist_km:
            best_dist_km = dist_km
            best_dam_name = dam_name
            best_dam_lon = dam_lon
            best_dam_lat = dam_lat

    flow_line = LineString([(centroid.x, centroid.y), (best_dam_lon, best_dam_lat)])
    flow_geojson = geometry_to_geojson(flow_line, precision=5)
    resolved_mun = municipality_override or _resolve_municipality_shapely(db, geom_shapely)
    barangays = _fetch_downstream_barangays(db, resolved_mun)

    return DownstreamRoutingResult(
        centroid_lon=round(float(centroid.x), 5),
        centroid_lat=round(float(centroid.y), 5),
        downstream_dam=best_dam_name,
        distance_to_dam_km=round(best_dist_km, 3),
        flow_path_geojson=flow_geojson,
        municipality=resolved_mun,
        downstream_barangays=barangays,
    )


def _hydraulics_to_schema(
    comp: HydraulicsComputation,
    routing: DownstreamRoutingResult,
) -> HydrologyHydraulicsOut:
    return HydrologyHydraulicsOut(
        scenario_name=comp.scenario_name,
        scenario_label=comp.scenario_label,
        rainfall_mm=comp.rainfall_mm,
        duration_hours=comp.duration_hours,
        antecedent_rain_7d_mm=comp.antecedent_rain_7d_mm,
        amc_condition=comp.amc_condition,
        slope_deg=comp.slope_deg,
        slope_estimated=comp.slope_estimated,
        hectares_affected=comp.hectares_affected,
        ndvi_pre=comp.ndvi_pre,
        ndvi_post=comp.ndvi_post,
        canopy_cover_pre=comp.canopy_cover_pre,
        canopy_cover_post=comp.canopy_cover_post,
        mannings_n_pre=comp.mannings_n_pre,
        mannings_n_post=comp.mannings_n_post,
        mannings_n_reduction_pct=comp.mannings_n_reduction_pct,
        curve_number_pre=comp.curve_number_pre,
        curve_number_post=comp.curve_number_post,
        runoff_depth_pre_mm=comp.runoff_depth_pre_mm,
        runoff_depth_post_mm=comp.runoff_depth_post_mm,
        velocity_pre_ms=comp.velocity_pre_ms,
        velocity_post_ms=comp.velocity_post_ms,
        time_of_concentration_pre_min=comp.time_of_concentration_pre_min,
        time_of_concentration_post_min=comp.time_of_concentration_post_min,
        time_to_peak_pre_hr=comp.time_to_peak_pre_hr,
        time_to_peak_post_hr=comp.time_to_peak_post_hr,
        runoff_volume_pre_m3=comp.runoff_volume_pre_m3,
        runoff_volume_post_m3=comp.runoff_volume_post_m3,
        flood_volume_delta_m3=comp.flood_volume_delta_m3,
        peak_discharge_pre_m3s=comp.peak_discharge_pre_m3s,
        peak_discharge_post_m3s=comp.peak_discharge_post_m3s,
        peak_discharge_delta_m3s=comp.peak_discharge_delta_m3s,
        risk_tier=comp.risk_tier.value,
        downstream_dam=routing.downstream_dam,
        distance_to_dam_km=routing.distance_to_dam_km,
        downstream_barangays=list(routing.downstream_barangays),
        downstream_flow_line=routing.flow_path_geojson,
        centroid=HydrologyCentroid(lat=routing.centroid_lat, lng=routing.centroid_lon),
    )


def _row_to_feature(sim: RunoffSimulation) -> HydrologyFeature:
    geom_geojson = geometry_to_geojson(sim.geometry, precision=5)
    shp = to_shape(sim.geometry)
    centroid = shp.centroid
    n_pre = float(sim.mannings_n_pre)
    n_post = float(sim.mannings_n_post)
    n_red_pct = ((n_pre - n_post) / n_pre * 100.0) if n_pre > 0 else 0.0

    _, amc_condition = amc_adjusted_curve_number(75.0, sim.antecedent_rain_7d_mm)
    scenario_label = _resolve_scenario_label(
        sim.scenario_name,
        float(sim.rainfall_mm),
        float(sim.duration_hours),
    )

    barangays = sim.downstream_barangays
    if isinstance(barangays, str):
        try:
            barangays = json.loads(barangays)
        except Exception:
            barangays = []
    flow_line = sim.flow_path_geojson
    if isinstance(flow_line, str):
        try:
            flow_line = json.loads(flow_line)
        except Exception:
            flow_line = None

    risk_val = sim.risk_tier.value if hasattr(sim.risk_tier, "value") else str(sim.risk_tier)
    props = HydrologySimulationProperties(
        simulation_id=sim.id,
        event_id=sim.event_id,
        municipality=_mun_str(sim.municipality),
        scenario_name=sim.scenario_name,
        scenario_label=scenario_label,
        rainfall_mm=round(float(sim.rainfall_mm), 2),
        duration_hours=round(float(sim.duration_hours), 2),
        antecedent_rain_7d_mm=(
            round(float(sim.antecedent_rain_7d_mm), 2)
            if sim.antecedent_rain_7d_mm is not None
            else None
        ),
        amc_condition=amc_condition,
        slope_deg=round(float(sim.slope_deg), 2),
        slope_estimated=bool(sim.slope_estimated),
        hectares_affected=round(float(sim.hectares_affected), 4),
        canopy_cover_pre=round(float(sim.canopy_cover_pre), 4),
        canopy_cover_post=round(float(sim.canopy_cover_post), 4),
        mannings_n_pre=round(n_pre, 4),
        mannings_n_post=round(n_post, 4),
        mannings_n_reduction_pct=round(n_red_pct, 2),
        curve_number_pre=round(float(sim.curve_number_pre), 2),
        curve_number_post=round(float(sim.curve_number_post), 2),
        velocity_pre_ms=round(float(sim.velocity_pre_ms), 4),
        velocity_post_ms=round(float(sim.velocity_post_ms), 4),
        time_of_concentration_pre_min=round(float(sim.time_of_concentration_pre_min), 2),
        time_of_concentration_post_min=round(float(sim.time_of_concentration_post_min), 2),
        runoff_volume_pre_m3=round(float(sim.runoff_volume_pre_m3), 2),
        runoff_volume_post_m3=round(float(sim.runoff_volume_post_m3), 2),
        flood_volume_delta_m3=round(float(sim.flood_volume_delta_m3), 2),
        peak_discharge_pre_m3s=round(float(sim.peak_discharge_pre_m3s), 4),
        peak_discharge_post_m3s=round(float(sim.peak_discharge_post_m3s), 4),
        peak_discharge_delta_m3s=round(float(sim.peak_discharge_delta_m3s), 4),
        risk_tier=risk_val,
        downstream_dam=sim.downstream_dam,
        distance_to_dam_km=round(float(sim.distance_to_dam_km), 3),
        downstream_barangays=list(barangays or []),
        downstream_flow_line=flow_line if isinstance(flow_line, dict) else None,
        centroid=HydrologyCentroid(lat=round(float(centroid.y), 5), lng=round(float(centroid.x), 5)),
        triggered_by=sim.triggered_by,
        computed_at=sim.computed_at,
    )
    return HydrologyFeature(
        type="Feature",
        id=sim.id,
        geometry=geom_geojson,
        properties=props,
    )


def _upsert_runoff_simulation(
    db: Session,
    *,
    event: DegradationEvent,
    geom_shapely: BaseGeometry,
    municipality: Municipality,
    comp: HydraulicsComputation,
    routing: DownstreamRoutingResult,
    triggered_by: str,
    commit: bool,
) -> RunoffSimulation:
    """Idempotently insert or update a RunoffSimulation keyed on (event_id, scenario_name)."""
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    existing = (
        db.query(RunoffSimulation)
        .filter(
            RunoffSimulation.event_id == event.id,
            RunoffSimulation.scenario_name == comp.scenario_name,
        )
        .first()
    )

    if existing is None:
        sim = RunoffSimulation(
            event_id=event.id,
            municipality=municipality,
            scenario_name=comp.scenario_name,
            rainfall_mm=comp.rainfall_mm,
            duration_hours=comp.duration_hours,
            antecedent_rain_7d_mm=comp.antecedent_rain_7d_mm,
            slope_deg=comp.slope_deg,
            slope_estimated=comp.slope_estimated,
            hectares_affected=comp.hectares_affected,
            canopy_cover_pre=comp.canopy_cover_pre,
            canopy_cover_post=comp.canopy_cover_post,
            mannings_n_pre=comp.mannings_n_pre,
            mannings_n_post=comp.mannings_n_post,
            curve_number_pre=comp.curve_number_pre,
            curve_number_post=comp.curve_number_post,
            velocity_pre_ms=comp.velocity_pre_ms,
            velocity_post_ms=comp.velocity_post_ms,
            time_of_concentration_pre_min=comp.time_of_concentration_pre_min,
            time_of_concentration_post_min=comp.time_of_concentration_post_min,
            runoff_volume_pre_m3=comp.runoff_volume_pre_m3,
            runoff_volume_post_m3=comp.runoff_volume_post_m3,
            flood_volume_delta_m3=comp.flood_volume_delta_m3,
            peak_discharge_pre_m3s=comp.peak_discharge_pre_m3s,
            peak_discharge_post_m3s=comp.peak_discharge_post_m3s,
            peak_discharge_delta_m3s=comp.peak_discharge_delta_m3s,
            risk_tier=comp.risk_tier,
            downstream_dam=routing.downstream_dam,
            distance_to_dam_km=routing.distance_to_dam_km,
            downstream_barangays=list(routing.downstream_barangays),
            geometry=from_shape(geom_shapely, srid=4326),
            flow_path_geojson=routing.flow_path_geojson,
            triggered_by=triggered_by,
            computed_at=now_utc,
        )
        db.add(sim)
    else:
        sim = existing
        sim.municipality = municipality
        sim.rainfall_mm = comp.rainfall_mm
        sim.duration_hours = comp.duration_hours
        sim.antecedent_rain_7d_mm = comp.antecedent_rain_7d_mm
        sim.slope_deg = comp.slope_deg
        sim.slope_estimated = comp.slope_estimated
        sim.hectares_affected = comp.hectares_affected
        sim.canopy_cover_pre = comp.canopy_cover_pre
        sim.canopy_cover_post = comp.canopy_cover_post
        sim.mannings_n_pre = comp.mannings_n_pre
        sim.mannings_n_post = comp.mannings_n_post
        sim.curve_number_pre = comp.curve_number_pre
        sim.curve_number_post = comp.curve_number_post
        sim.velocity_pre_ms = comp.velocity_pre_ms
        sim.velocity_post_ms = comp.velocity_post_ms
        sim.time_of_concentration_pre_min = comp.time_of_concentration_pre_min
        sim.time_of_concentration_post_min = comp.time_of_concentration_post_min
        sim.runoff_volume_pre_m3 = comp.runoff_volume_pre_m3
        sim.runoff_volume_post_m3 = comp.runoff_volume_post_m3
        sim.flood_volume_delta_m3 = comp.flood_volume_delta_m3
        sim.peak_discharge_pre_m3s = comp.peak_discharge_pre_m3s
        sim.peak_discharge_post_m3s = comp.peak_discharge_post_m3s
        sim.peak_discharge_delta_m3s = comp.peak_discharge_delta_m3s
        sim.risk_tier = comp.risk_tier
        sim.downstream_dam = routing.downstream_dam
        sim.distance_to_dam_km = routing.distance_to_dam_km
        sim.downstream_barangays = list(routing.downstream_barangays)
        sim.geometry = from_shape(geom_shapely, srid=4326)
        sim.flow_path_geojson = routing.flow_path_geojson
        sim.triggered_by = triggered_by
        sim.computed_at = now_utc

    if commit:
        db.commit()
        db.refresh(sim)
    else:
        db.flush()
    return sim


def trigger_rf_runoff_simulation(
    db: Session,
    event: DegradationEvent,
    municipality: Municipality | None,
    *,
    scenario_name: str = "habagat_heavy",
    commit: bool = True,
) -> RunoffSimulation | None:
    """Automatically run and idempotently persist monsoon runoff simulation for RF events."""
    layer_val = (
        event.detector_layer.value
        if hasattr(event.detector_layer, "value")
        else str(event.detector_layer).lower()
    )
    if layer_val not in {DetectorLayer.RANDOM_FOREST.value, DetectorLayer.BOTH.value}:
        return None
    if event.geometry is None:
        return None

    preset = MONSOON_PRESETS.get(scenario_name, MONSOON_PRESETS["habagat_heavy"])
    resolved_scenario = scenario_name if scenario_name in MONSOON_PRESETS else "habagat_heavy"

    geom_shapely = to_shape(event.geometry)
    if not geom_shapely.is_valid:
        geom_shapely = geom_shapely.buffer(0)

    mun_override = municipality
    if mun_override is None and getattr(event, "alerts", None):
        mun_override = event.alerts[0].municipality

    routing = resolve_downstream_routing(
        db,
        geom_shapely=geom_shapely,
        event_id=event.id,
        municipality_override=mun_override,
    )

    if event.slope_deg is not None and _is_finite_number(event.slope_deg):
        slope_deg = float(event.slope_deg)
        slope_estimated = False
    else:
        slope_deg = estimate_angat_slope_deg(routing.centroid_lon, routing.centroid_lat)
        slope_estimated = True

    ndvi_pre, ndvi_post = resolve_event_ndvi_pair(
        event.feature_snapshot,
        float(event.ndvi_delta),
    )

    comp = compute_runoff_hydraulics(
        hectares_affected=float(event.hectares_lost),
        slope_deg=slope_deg,
        slope_estimated=slope_estimated,
        ndvi_pre=ndvi_pre,
        ndvi_post=ndvi_post,
        rainfall_mm=float(preset["rainfall_mm"]),
        duration_hours=float(preset["duration_hours"]),
        antecedent_rain_7d_mm=(
            float(event.rainfall_7d_mm) if event.rainfall_7d_mm is not None else None
        ),
        scenario_name=resolved_scenario,
    )

    return _upsert_runoff_simulation(
        db,
        event=event,
        geom_shapely=geom_shapely,
        municipality=routing.municipality,
        comp=comp,
        routing=routing,
        triggered_by="rf_auto",
        commit=commit,
    )


def list_runoff_simulations(
    db: Session,
    *,
    municipality: Municipality | None = None,
    scenario_name: str | None = None,
    risk_tier: RunoffRiskTier | None = None,
    event_id: int | None = None,
    limit: int = 200,
) -> HydrologyFeatureCollection:
    """Query persisted runoff simulations as a GeoJSON FeatureCollection."""
    base_query = db.query(RunoffSimulation)
    if municipality is not None:
        base_query = base_query.filter(RunoffSimulation.municipality == municipality)
    if scenario_name:
        base_query = base_query.filter(RunoffSimulation.scenario_name == scenario_name)
    if risk_tier is not None:
        base_query = base_query.filter(RunoffSimulation.risk_tier == risk_tier)
    if event_id is not None:
        base_query = base_query.filter(RunoffSimulation.event_id == event_id)

    total_count = base_query.count()
    rows = (
        base_query.order_by(
            RunoffSimulation.flood_volume_delta_m3.desc(),
            RunoffSimulation.id.desc(),
        )
        .limit(limit)
        .all()
    )
    features = [_row_to_feature(row) for row in rows]

    return HydrologyFeatureCollection(
        type="FeatureCollection",
        features=features,
        metadata=HydrologyFeatureCollectionMetadata(
            generated_at=datetime.now(timezone.utc).replace(tzinfo=None),
            total_simulations=total_count,
            returned_simulations=len(features),
            municipality_filter=municipality.value if municipality is not None else None,
            scenario_filter=scenario_name,
            risk_tier_filter=risk_tier.value if risk_tier is not None else None,
            disclaimer=HYDROLOGY_DISCLAIMER,
        ),
    )


def get_event_hydrology_dossier(
    db: Session,
    event: DegradationEvent,
    *,
    scenario_name: str = "habagat_heavy",
) -> HydrologyEventDossierOut:
    """Build full hydrological dossier for an event including all 3 monsoon presets."""
    geom_shapely = to_shape(event.geometry)
    if not geom_shapely.is_valid:
        geom_shapely = geom_shapely.buffer(0)

    mun_override = event.alerts[0].municipality if getattr(event, "alerts", None) else None
    routing = resolve_downstream_routing(
        db,
        geom_shapely=geom_shapely,
        event_id=event.id,
        municipality_override=mun_override,
    )

    if event.slope_deg is not None and _is_finite_number(event.slope_deg):
        slope_deg = float(event.slope_deg)
        slope_estimated = False
    else:
        slope_deg = estimate_angat_slope_deg(routing.centroid_lon, routing.centroid_lat)
        slope_estimated = True

    ndvi_pre, ndvi_post = resolve_event_ndvi_pair(
        event.feature_snapshot,
        float(event.ndvi_delta),
    )
    rain_7d = float(event.rainfall_7d_mm) if event.rainfall_7d_mm is not None else None

    presets_out: dict[str, HydrologyHydraulicsOut] = {}
    preset_hydrographs: dict[str, list[HydrographPoint]] = {}
    preset_computations: dict[str, HydraulicsComputation] = {}

    for preset_key, preset_cfg in MONSOON_PRESETS.items():
        comp = compute_runoff_hydraulics(
            hectares_affected=float(event.hectares_lost),
            slope_deg=slope_deg,
            slope_estimated=slope_estimated,
            ndvi_pre=ndvi_pre,
            ndvi_post=ndvi_post,
            rainfall_mm=float(preset_cfg["rainfall_mm"]),
            duration_hours=float(preset_cfg["duration_hours"]),
            antecedent_rain_7d_mm=rain_7d,
            scenario_name=preset_key,
        )
        preset_computations[preset_key] = comp
        presets_out[preset_key] = _hydraulics_to_schema(comp, routing)
        preset_hydrographs[preset_key] = build_triangular_hydrograph(
            time_to_peak_pre_hr=comp.time_to_peak_pre_hr,
            time_to_peak_post_hr=comp.time_to_peak_post_hr,
            peak_discharge_pre_m3s=comp.peak_discharge_pre_m3s,
            peak_discharge_post_m3s=comp.peak_discharge_post_m3s,
        )

    persisted_row = (
        db.query(RunoffSimulation)
        .filter(
            RunoffSimulation.event_id == event.id,
            RunoffSimulation.scenario_name == scenario_name,
        )
        .first()
    )
    if persisted_row is None:
        persisted_row = (
            db.query(RunoffSimulation)
            .filter(RunoffSimulation.event_id == event.id)
            .order_by(RunoffSimulation.computed_at.desc(), RunoffSimulation.id.desc())
            .first()
        )

    if persisted_row is not None:
        active_scenario = (
            persisted_row.scenario_name
            if persisted_row.scenario_name in preset_computations
            else "habagat_heavy"
        )
        active_comp = preset_computations.get(active_scenario) or compute_runoff_hydraulics(
            hectares_affected=float(persisted_row.hectares_affected),
            slope_deg=float(persisted_row.slope_deg),
            slope_estimated=bool(persisted_row.slope_estimated),
            ndvi_pre=ndvi_pre,
            ndvi_post=ndvi_post,
            rainfall_mm=float(persisted_row.rainfall_mm),
            duration_hours=float(persisted_row.duration_hours),
            antecedent_rain_7d_mm=(
                float(persisted_row.antecedent_rain_7d_mm)
                if persisted_row.antecedent_rain_7d_mm is not None
                else None
            ),
            scenario_name=persisted_row.scenario_name,
        )
        feature = _row_to_feature(persisted_row)
        hydraulics_out = _hydraulics_to_schema(active_comp, routing)
        hydrograph = build_triangular_hydrograph(
            time_to_peak_pre_hr=active_comp.time_to_peak_pre_hr,
            time_to_peak_post_hr=active_comp.time_to_peak_post_hr,
            peak_discharge_pre_m3s=active_comp.peak_discharge_pre_m3s,
            peak_discharge_post_m3s=active_comp.peak_discharge_post_m3s,
        )
        persisted = True
        mun_str = _mun_str(persisted_row.municipality)
    else:
        active_key = scenario_name if scenario_name in preset_computations else "habagat_heavy"
        active_comp = preset_computations[active_key]
        hydraulics_out = presets_out[active_key]
        hydrograph = preset_hydrographs[active_key]
        feature = HydrologyFeature(
            type="Feature",
            id=f"event-{event.id}-{active_key}",
            geometry=geometry_to_geojson(geom_shapely, precision=5),
            properties=HydrologySimulationProperties(
                simulation_id=None,
                event_id=event.id,
                municipality=routing.municipality.value,
                scenario_name=active_comp.scenario_name,
                scenario_label=active_comp.scenario_label,
                rainfall_mm=active_comp.rainfall_mm,
                duration_hours=active_comp.duration_hours,
                antecedent_rain_7d_mm=active_comp.antecedent_rain_7d_mm,
                amc_condition=active_comp.amc_condition,
                slope_deg=active_comp.slope_deg,
                slope_estimated=active_comp.slope_estimated,
                hectares_affected=active_comp.hectares_affected,
                canopy_cover_pre=active_comp.canopy_cover_pre,
                canopy_cover_post=active_comp.canopy_cover_post,
                mannings_n_pre=active_comp.mannings_n_pre,
                mannings_n_post=active_comp.mannings_n_post,
                mannings_n_reduction_pct=active_comp.mannings_n_reduction_pct,
                curve_number_pre=active_comp.curve_number_pre,
                curve_number_post=active_comp.curve_number_post,
                velocity_pre_ms=active_comp.velocity_pre_ms,
                velocity_post_ms=active_comp.velocity_post_ms,
                time_of_concentration_pre_min=active_comp.time_of_concentration_pre_min,
                time_of_concentration_post_min=active_comp.time_of_concentration_post_min,
                runoff_volume_pre_m3=active_comp.runoff_volume_pre_m3,
                runoff_volume_post_m3=active_comp.runoff_volume_post_m3,
                flood_volume_delta_m3=active_comp.flood_volume_delta_m3,
                peak_discharge_pre_m3s=active_comp.peak_discharge_pre_m3s,
                peak_discharge_post_m3s=active_comp.peak_discharge_post_m3s,
                peak_discharge_delta_m3s=active_comp.peak_discharge_delta_m3s,
                risk_tier=active_comp.risk_tier.value,
                downstream_dam=routing.downstream_dam,
                distance_to_dam_km=routing.distance_to_dam_km,
                downstream_barangays=list(routing.downstream_barangays),
                downstream_flow_line=routing.flow_path_geojson,
                centroid=HydrologyCentroid(lat=routing.centroid_lat, lng=routing.centroid_lon),
                triggered_by="on_demand",
                computed_at=None,
            ),
        )
        persisted = False
        mun_str = routing.municipality.value

    return HydrologyEventDossierOut(
        event_id=event.id,
        municipality=mun_str,
        persisted=persisted,
        simulation=feature,
        hydraulics=hydraulics_out,
        presets=presets_out,
        hydrograph=hydrograph,
        preset_hydrographs=preset_hydrographs,
        disclaimer=HYDROLOGY_DISCLAIMER,
    )


def execute_interactive_simulation(
    db: Session,
    payload: RunoffSimulateRequest,
    *,
    event: DegradationEvent | None = None,
    municipality_scope: Municipality | None = None,
) -> HydrologySimulationResultOut:
    """Run an interactive or event-backed runoff simulation and optionally persist it."""
    preset = MONSOON_PRESETS.get(payload.scenario_name)
    if preset is None and payload.scenario_name == LIGHT_RAIN_24H_SCENARIO["scenario_name"]:
        preset = LIGHT_RAIN_24H_SCENARIO
    fields_set = payload.model_fields_set

    rainfall_mm = (
        float(payload.rainfall_mm)
        if "rainfall_mm" in fields_set or preset is None
        else float(preset["rainfall_mm"])
    )
    duration_hours = (
        float(payload.duration_hours)
        if "duration_hours" in fields_set or preset is None
        else float(preset["duration_hours"])
    )

    if event is not None:
        geom_shapely = to_shape(event.geometry)
        if not geom_shapely.is_valid:
            geom_shapely = geom_shapely.buffer(0)
        mun_override = (
            municipality_scope
            or (event.alerts[0].municipality if getattr(event, "alerts", None) else None)
        )
        routing = resolve_downstream_routing(
            db,
            geom_shapely=geom_shapely,
            event_id=event.id,
            municipality_override=mun_override,
        )
        hectares_affected = (
            float(payload.hectares_lost)
            if payload.hectares_lost is not None
            else float(event.hectares_lost)
        )
        if payload.slope_deg is not None:
            slope_deg = float(payload.slope_deg)
            slope_estimated = False
        elif event.slope_deg is not None and _is_finite_number(event.slope_deg):
            slope_deg = float(event.slope_deg)
            slope_estimated = False
        else:
            slope_deg = estimate_angat_slope_deg(routing.centroid_lon, routing.centroid_lat)
            slope_estimated = True

        ndvi_delta = (
            float(payload.ndvi_delta)
            if payload.ndvi_delta is not None
            else float(event.ndvi_delta)
        )
        ndvi_pre, ndvi_post = resolve_event_ndvi_pair(
            event.feature_snapshot if payload.ndvi_delta is None else None,
            ndvi_delta,
            ndvi_pre_override=payload.ndvi_pre,
        )
        rain_7d = (
            float(payload.antecedent_rain_7d_mm)
            if payload.antecedent_rain_7d_mm is not None
            else (float(event.rainfall_7d_mm) if event.rainfall_7d_mm is not None else None)
        )
    else:
        if payload.geometry is not None:
            geom_shapely = shape(payload.geometry)
            if not geom_shapely.is_valid:
                geom_shapely = geom_shapely.buffer(0)
            hectares_affected = (
                float(payload.hectares_lost)
                if payload.hectares_lost is not None
                else max(0.1, metric_area_ha(geom_shapely))
            )
        else:
            center_mun = municipality_scope or Municipality.NORZAGARAY
            lon, lat = _MUNICIPALITY_CENTERS.get(center_mun, (121.055, 14.920))
            hectares_affected = float(payload.hectares_lost or 1.0)
            side_deg = math.sqrt(hectares_affected * 10000.0) / 110000.0
            half = max(0.0005, side_deg / 2.0)
            geom_shapely = box(lon - half, lat - half, lon + half, lat + half)

        routing = resolve_downstream_routing(
            db,
            geom_shapely=geom_shapely,
            event_id=None,
            municipality_override=municipality_scope,
        )
        if payload.slope_deg is not None:
            slope_deg = float(payload.slope_deg)
            slope_estimated = False
        else:
            slope_deg = estimate_angat_slope_deg(routing.centroid_lon, routing.centroid_lat)
            slope_estimated = True

        ndvi_delta = float(payload.ndvi_delta) if payload.ndvi_delta is not None else -0.35
        ndvi_pre, ndvi_post = resolve_event_ndvi_pair(
            None,
            ndvi_delta,
            ndvi_pre_override=payload.ndvi_pre,
        )
        rain_7d = (
            float(payload.antecedent_rain_7d_mm)
            if payload.antecedent_rain_7d_mm is not None
            else None
        )

    comp = compute_runoff_hydraulics(
        hectares_affected=hectares_affected,
        slope_deg=slope_deg,
        slope_estimated=slope_estimated,
        ndvi_pre=ndvi_pre,
        ndvi_post=ndvi_post,
        rainfall_mm=rainfall_mm,
        duration_hours=duration_hours,
        antecedent_rain_7d_mm=rain_7d,
        scenario_name=payload.scenario_name,
    )
    hydraulics_out = _hydraulics_to_schema(comp, routing)
    hydrograph = build_triangular_hydrograph(
        time_to_peak_pre_hr=comp.time_to_peak_pre_hr,
        time_to_peak_post_hr=comp.time_to_peak_post_hr,
        peak_discharge_pre_m3s=comp.peak_discharge_pre_m3s,
        peak_discharge_post_m3s=comp.peak_discharge_post_m3s,
    )

    if payload.persist and event is not None:
        sim_row = _upsert_runoff_simulation(
            db,
            event=event,
            geom_shapely=geom_shapely,
            municipality=routing.municipality,
            comp=comp,
            routing=routing,
            triggered_by="manual_api",
            commit=True,
        )
        return HydrologySimulationResultOut(
            persisted=True,
            simulation_id=sim_row.id,
            feature=_row_to_feature(sim_row),
            hydraulics=hydraulics_out,
            hydrograph=hydrograph,
            disclaimer=HYDROLOGY_DISCLAIMER,
        )

    feature = HydrologyFeature(
        type="Feature",
        id=f"sim-{event.id if event is not None else 'adhoc'}-{comp.scenario_name}",
        geometry=geometry_to_geojson(geom_shapely, precision=5),
        properties=HydrologySimulationProperties(
            simulation_id=None,
            event_id=event.id if event is not None else None,
            municipality=routing.municipality.value,
            scenario_name=comp.scenario_name,
            scenario_label=comp.scenario_label,
            rainfall_mm=comp.rainfall_mm,
            duration_hours=comp.duration_hours,
            antecedent_rain_7d_mm=comp.antecedent_rain_7d_mm,
            amc_condition=comp.amc_condition,
            slope_deg=comp.slope_deg,
            slope_estimated=comp.slope_estimated,
            hectares_affected=comp.hectares_affected,
            canopy_cover_pre=comp.canopy_cover_pre,
            canopy_cover_post=comp.canopy_cover_post,
            mannings_n_pre=comp.mannings_n_pre,
            mannings_n_post=comp.mannings_n_post,
            mannings_n_reduction_pct=comp.mannings_n_reduction_pct,
            curve_number_pre=comp.curve_number_pre,
            curve_number_post=comp.curve_number_post,
            velocity_pre_ms=comp.velocity_pre_ms,
            velocity_post_ms=comp.velocity_post_ms,
            time_of_concentration_pre_min=comp.time_of_concentration_pre_min,
            time_of_concentration_post_min=comp.time_of_concentration_post_min,
            runoff_volume_pre_m3=comp.runoff_volume_pre_m3,
            runoff_volume_post_m3=comp.runoff_volume_post_m3,
            flood_volume_delta_m3=comp.flood_volume_delta_m3,
            peak_discharge_pre_m3s=comp.peak_discharge_pre_m3s,
            peak_discharge_post_m3s=comp.peak_discharge_post_m3s,
            peak_discharge_delta_m3s=comp.peak_discharge_delta_m3s,
            risk_tier=comp.risk_tier.value,
            downstream_dam=routing.downstream_dam,
            distance_to_dam_km=routing.distance_to_dam_km,
            downstream_barangays=list(routing.downstream_barangays),
            downstream_flow_line=routing.flow_path_geojson,
            centroid=HydrologyCentroid(lat=routing.centroid_lat, lng=routing.centroid_lon),
            triggered_by="manual_api",
            computed_at=None,
        ),
    )

    return HydrologySimulationResultOut(
        persisted=False,
        simulation_id=None,
        feature=feature,
        hydraulics=hydraulics_out,
        hydrograph=hydrograph,
        disclaimer=HYDROLOGY_DISCLAIMER,
    )


def get_hydrology_summary(
    db: Session,
    *,
    municipality: Municipality | None = None,
) -> HydrologySummaryOut:
    """Compute aggregate hydrological impact metrics across persisted simulations."""
    query = db.query(RunoffSimulation)
    if municipality is not None:
        query = query.filter(RunoffSimulation.municipality == municipality)

    rows = query.order_by(
        RunoffSimulation.flood_volume_delta_m3.desc(),
        RunoffSimulation.id.desc(),
    ).all()

    by_risk_tier: dict[str, int] = {tier.value: 0 for tier in RunoffRiskTier}
    mun_buckets: dict[str, dict[str, Any]] = {}
    distinct_events: set[int] = set()
    total_delta_m3 = 0.0
    total_n_red_pct = 0.0
    max_qp_delta = 0.0

    for row in rows:
        distinct_events.add(int(row.event_id))
        delta_m3 = float(row.flood_volume_delta_m3)
        total_delta_m3 += delta_m3

        n_pre = float(row.mannings_n_pre)
        n_post = float(row.mannings_n_post)
        n_red_pct = ((n_pre - n_post) / n_pre * 100.0) if n_pre > 0 else 0.0
        total_n_red_pct += n_red_pct

        qp_delta = float(row.peak_discharge_delta_m3s)
        if qp_delta > max_qp_delta:
            max_qp_delta = qp_delta

        tier_val = (
            row.risk_tier.value if hasattr(row.risk_tier, "value") else str(row.risk_tier).lower()
        )
        if tier_val in by_risk_tier:
            by_risk_tier[tier_val] += 1

        mun_val = _mun_str(row.municipality)
        bucket = mun_buckets.setdefault(
            mun_val,
            {
                "count": 0,
                "delta_sum": 0.0,
                "n_red_sum": 0.0,
                "critical": 0,
                "high": 0,
            },
        )
        bucket["count"] += 1
        bucket["delta_sum"] += delta_m3
        bucket["n_red_sum"] += n_red_pct
        if tier_val == RunoffRiskTier.CRITICAL.value:
            bucket["critical"] += 1
        elif tier_val == RunoffRiskTier.HIGH.value:
            bucket["high"] += 1

    count = len(rows)
    by_municipality = [
        HydrologyMunicipalityBreakdown(
            municipality=mun_key,
            simulation_count=stats["count"],
            total_flood_volume_delta_m3=round(stats["delta_sum"], 2),
            mean_mannings_n_reduction_pct=round(stats["n_red_sum"] / stats["count"], 2),
            critical_count=stats["critical"],
            high_count=stats["high"],
        )
        for mun_key, stats in sorted(mun_buckets.items())
    ]

    return HydrologySummaryOut(
        total_simulations=count,
        total_events_simulated=len(distinct_events),
        total_flood_volume_delta_m3=round(total_delta_m3, 2),
        mean_flood_volume_delta_m3=round(total_delta_m3 / count, 2) if count > 0 else 0.0,
        mean_mannings_n_reduction_pct=round(total_n_red_pct / count, 2) if count > 0 else 0.0,
        max_peak_discharge_delta_m3s=round(max_qp_delta, 4),
        by_risk_tier=by_risk_tier,
        by_municipality=by_municipality,
        highest_risk_event=_row_to_feature(rows[0]) if rows else None,
        disclaimer=HYDROLOGY_DISCLAIMER,
    )
