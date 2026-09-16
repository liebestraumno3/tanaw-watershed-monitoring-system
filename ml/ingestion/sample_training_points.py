"""Sample Sentinel-2 features at manually reviewed training points."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingestion.gee_auth import initialize_earth_engine


SPECTRAL_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]


def _mask_sentinel2(image: ee.Image) -> ee.Image:
    scl = image.select("SCL")
    invalid_classes = [0, 1, 2, 3, 6, 7, 8, 9, 10, 11]
    return image.updateMask(scl.remap(invalid_classes, [0] * len(invalid_classes), 1))


def _build_points(path: str | Path) -> tuple[ee.FeatureCollection, set[str]]:
    labels = gpd.read_file(path)
    required = {"label", "region", "dataset", "clearing_id"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(
            f"Grouped labels missing columns: {sorted(missing)}; regenerate "
            "manual_labels_grouped.geojson first"
        )
    if labels.crs is None:
        raise ValueError("label GeoJSON must declare a CRS")
    labels = labels.to_crs("EPSG:4326")
    features = []
    point_ids = set()
    for index, row in labels.iterrows():
        if row.geometry.geom_type != "Point":
            raise ValueError("training labels must contain only Point geometries")
        point_id = str(row.get("fid", index))
        if point_id in point_ids:
            point_id = str(index)
        point_ids.add(point_id)
        properties = {
            "point_id": point_id,
            "label": int(row["label"]),
            "region": str(row["region"]),
            "dataset": str(row["dataset"]),
            "clearing_id": str(row["clearing_id"]),
            "longitude": float(row.geometry.x),
            "latitude": float(row.geometry.y),
        }
        for column in ("source", "observed_date", "notes"):
            value = row.get(column)
            if pd.notna(value):
                properties[column] = str(value)
        features.append(
            ee.Feature(
                ee.Geometry.Point([row.geometry.x, row.geometry.y]),
                properties,
            )
        )
    return ee.FeatureCollection(features), point_ids


def _feature_image(
    points: ee.FeatureCollection,
    date_start: str,
    date_end: str,
    cloud_pct: float,
) -> ee.Image:
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(points.geometry())
        .filterDate(date_start, date_end)
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", cloud_pct))
        .map(_mask_sentinel2)
    )
    composite = collection.median().select(SPECTRAL_BANDS).divide(10000)
    ndvi = composite.normalizedDifference(["B8", "B4"]).rename("ndvi")
    ndwi = composite.normalizedDifference(["B3", "B8"]).rename("ndwi")
    ndmi = composite.normalizedDifference(["B8", "B11"]).rename("ndmi")
    return composite.addBands([ndvi, ndwi, ndmi])


def sample_training_points(
    input_path: str | Path,
    output_path: str | Path,
    *,
    date_start: str = "2024-01-01",
    date_end: str = "2025-01-01",
    cloud_pct: float = 30.0,
    scale_m: int = 10,
) -> Path:
    """Sample a cloud-masked Sentinel-2 composite at grouped label points."""
    initialize_earth_engine()
    points, point_ids = _build_points(input_path)
    image = _feature_image(points, date_start, date_end, cloud_pct)
    sampled = image.sampleRegions(
        collection=points,
        properties=[
            "point_id",
            "label",
            "region",
            "dataset",
            "clearing_id",
            "longitude",
            "latitude",
            "source",
            "observed_date",
            "notes",
        ],
        scale=scale_m,
        geometries=False,
        tileScale=4,
    )
    rows = sampled.getInfo()["features"]
    records = [feature["properties"] for feature in rows]
    frame = pd.DataFrame(records)
    expected = len(point_ids)
    if frame.empty:
        raise RuntimeError("Earth Engine returned no unmasked labeled points")
    frame["date_start"] = date_start
    frame["date_end"] = date_end
    frame["sample_scale_m"] = scale_m
    frame["cloud_pct_filter"] = cloud_pct
    frame = frame.sort_values("point_id").reset_index(drop=True)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(json.dumps({
        "output": str(output),
        "input_points": expected,
        "sampled_points": len(frame),
        "dropped_masked_points": expected - len(frame),
        "labels": frame["label"].value_counts().to_dict(),
    }, indent=2, default=str))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--date-start", default="2024-01-01")
    parser.add_argument("--date-end", default="2025-01-01")
    parser.add_argument("--cloud-pct", type=float, default=30.0)
    parser.add_argument("--scale-m", type=int, default=10)
    args = parser.parse_args()
    sample_training_points(
        args.input,
        args.output,
        date_start=args.date_start,
        date_end=args.date_end,
        cloud_pct=args.cloud_pct,
        scale_m=args.scale_m,
    )


if __name__ == "__main__":
    main()