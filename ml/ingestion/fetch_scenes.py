"""Sentinel-2 first, Landsat fallback scene selection for Angat Watershed."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.request import urlopen

from ingestion.angat_watershed import ANGAT_BOUNDS
from ingestion.gee_auth import initialize_earth_engine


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

BANDS = {
    "sentinel-2": ["B2", "B3", "B4", "B8", "B11", "B12", "SCL"],
    "landsat": ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "QA_PIXEL"],
}


def _collection(ee: Any, query: SceneQuery) -> Any:
    source = query.source.lower()
    if source not in COLLECTIONS:
        raise ValueError(f"Unsupported source: {query.source}; use sentinel-2 or landsat")
    collection = (
        ee.ImageCollection(COLLECTIONS[source])
        .filterBounds(ee.Geometry.Rectangle(list(ANGAT_BOUNDS)))
        .filterDate(query.date_start, query.date_end)
    )
    cloud_field = "CLOUDY_PIXEL_PERCENTAGE" if source == "sentinel-2" else "CLOUD_COVER"
    return collection.filter(ee.Filter.lt(cloud_field, query.cloud_pct))


def query_scenes(query: SceneQuery, ee_module: Any | None = None) -> dict:
    """Return metadata for the best available source, preferring Sentinel-2.

    The function intentionally returns metadata rather than downloading pixels;
    callers can use ``image.getDownloadURL`` after reviewing the selected scene.
    """
    ee = ee_module or initialize_earth_engine()
    preferred = _collection(ee, query)
    count = int(preferred.size().getInfo())
    selected_source = query.source.lower()
    if count == 0 and selected_source == "sentinel-2":
        fallback = _collection(ee, SceneQuery(
            query.date_start, query.date_end, query.cloud_pct, "landsat"
        ))
        count = int(fallback.size().getInfo())
        selected_source = "landsat"
    return {
        "status": "ok",
        "source": selected_source,
        "collection_id": COLLECTIONS[selected_source],
        "count": count,
        "date_start": query.date_start,
        "date_end": query.date_end,
        "cloud_pct": query.cloud_pct,
        "bounds": ANGAT_BOUNDS,
    }


def download_first_scene(
    query: SceneQuery,
    output_path: str | Path,
    scale_m: int = 10,
    include_qa: bool = True,
    tile_count: int = 1,
    ee_module: Any | None = None,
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
    selected_query = query
    collection = _collection(ee, selected_query)
    count = int(collection.size().getInfo())
    if count == 0 and query.source.lower() == "sentinel-2":
        selected_query = SceneQuery(
            query.date_start, query.date_end, query.cloud_pct, "landsat"
        )
        collection = _collection(ee, selected_query)
        count = int(collection.size().getInfo())
    collection = collection.sort(
        "CLOUDY_PIXEL_PERCENTAGE"
        if selected_query.source.lower() == "sentinel-2"
        else "CLOUD_COVER"
    )
    image = collection.first()
    if count == 0 or image is None:
        raise RuntimeError("No matching satellite scene found")
    selected_bands = BANDS[selected_query.source.lower()]
    if not include_qa:
        selected_bands = selected_bands[:6]
    image = image.select(selected_bands)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if tile_count == 1:
        url = image.getDownloadURL({
            "region": list(ANGAT_BOUNDS),
            "scale": scale_m,
            "format": "GEO_TIFF",
            "filePerBand": False,
        })
        with urlopen(url) as response, destination.open("wb") as target:
            target.write(response.read())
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
                url = image.getDownloadURL({
                    "region": region,
                    "scale": scale_m,
                    "format": "GEO_TIFF",
                    "filePerBand": False,
                })
                tile_path = Path(temporary_dir) / f"tile-{row}-{col}.tif"
                with urlopen(url) as response, tile_path.open("wb") as target:
                    target.write(response.read())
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
