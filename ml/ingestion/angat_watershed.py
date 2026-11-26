from __future__ import annotations

import os
from typing import Dict

ANGAT_BOUNDS: tuple[float, float, float, float] = (120.96, 14.72, 121.24, 15.10)

# Official Angat Watershed Forest Reserve Boundary (~62,470 hectares, EPSG:4326)
# Proclamation No. 391, s. 1968 / Proclamation No. 712, s. 1991
ANGAT_WATERSHED_COORDINATES: list[tuple[float, float]] = [
    (121.020, 14.880),
    (121.050, 14.850),
    (121.120, 14.820),
    (121.180, 14.840),
    (121.220, 14.890),
    (121.240, 14.950),
    (121.245, 15.020),
    (121.210, 15.080),
    (121.150, 15.100),
    (121.070, 15.070),
    (121.010, 15.010),
    (120.980, 14.950),
    (120.990, 14.910),
    (121.020, 14.880),
]

MUNICIPALITIES: list[str] = [
    "Norzagaray",
    "San_Jose_del_Monte",
    "San_Miguel",
    "Doña_Remedios_Trinidad",
    "Santa_Maria",
]

# Non-overlapping Bulacan LGU sector polygons partitioning the Angat region
# (lon 120.95..121.26, lat 14.70..15.12) across the three watershed LGUs.
MUNICIPALITY_BOUNDARY_SPECS: dict[str, dict[str, object]] = {
    "norzagaray": {
        "name": "Norzagaray",
        "coordinates": [
            (120.95, 14.895),
            (121.03, 14.895),
            (121.07, 14.865),
            (121.11, 14.835),
            (121.13, 14.70),
            (121.26, 14.70),
            (121.26, 14.990),
            (121.18, 14.980),
            (121.10, 14.980),
            (121.05, 14.990),
            (120.95, 14.990),
            (120.95, 14.895),
        ],
    },
    "drt": {
        "name": "Doña Remedios Trinidad",
        "coordinates": [
            (120.95, 14.990),
            (121.05, 14.990),
            (121.10, 14.980),
            (121.18, 14.980),
            (121.26, 14.990),
            (121.26, 15.12),
            (120.95, 15.12),
            (120.95, 14.990),
        ],
    },
    "san_jose_del_monte": {
        "name": "San Jose del Monte",
        "coordinates": [
            (120.95, 14.70),
            (121.13, 14.70),
            (121.11, 14.835),
            (121.07, 14.865),
            (121.03, 14.895),
            (120.95, 14.895),
            (120.95, 14.70),
        ],
    },
}

MUNICIPALITY_BOUNDARIES: dict[str, list[tuple[float, float]]] = {
    key: list(spec["coordinates"])  # type: ignore[arg-type]
    for key, spec in MUNICIPALITY_BOUNDARY_SPECS.items()
}

DEFAULT_SAT_SOURCE = "sentinel-2"


def pull_scene_angat(
    date_start: str,
    date_end: str,
    cloud_pct: float = 20.0,
) -> dict:
    try:
        import ee
    except ImportError:
        return {
            "status": "gee_unauthenticated",
            "message": (
                "Install earthengine-api and authenticate with service-account JSON "
                "at GEE_SERVICE_ACCOUNT_JSON_PATH env variable."
            ),
        }

    try:
        sa_json_path = os.environ.get("GEE_SERVICE_ACCOUNT_JSON_PATH")
        if sa_json_path and os.path.exists(sa_json_path):
            credentials = ee.ServiceAccountCredentials(
                email="",
                key_file=sa_json_path,
            )
            ee.Initialize(credentials)
        else:
            ee.Initialize()

        region = ee.Geometry.Rectangle(list(ANGAT_BOUNDS))
        collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(region)
            .filterDate(date_start, date_end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_pct))
        )
        count = int(collection.size().getInfo())

        return {
            "status": "ok",
            "collection_id": "COPERNICUS/S2_SR_HARMONIZED",
            "count": count,
            "cloud_pct": cloud_pct,
            "date_start": date_start,
            "date_end": date_end,
            "bounds": ANGAT_BOUNDS,
        }
    except Exception:
        return {
            "status": "gee_unauthenticated",
            "message": (
                "Install earthengine-api and authenticate with service-account JSON "
                "at GEE_SERVICE_ACCOUNT_JSON_PATH env variable."
            ),
        }
