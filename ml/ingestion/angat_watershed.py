from __future__ import annotations

import os
from typing import Dict

ANGAT_BOUNDS: tuple[float, float, float, float] = (120.96, 14.72, 121.24, 15.10)

MUNICIPALITIES: list[str] = [
    "Norzagaray",
    "San_Jose_del_Monte",
    "San_Miguel",
    "Doña_Remedios_Trinidad",
    "Santa_Maria",
]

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
