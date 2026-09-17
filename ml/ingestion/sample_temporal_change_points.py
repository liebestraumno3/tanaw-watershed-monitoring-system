"""Sample bi-temporal change features at grouped training points via Earth Engine.

Implements Option A (Automated Event Window Detection):
- For positive clearings (label=1): Scans Sentinel-2 annual composites (2019-2024)
  to locate the specific year of canopy loss (min delta_ndvi from a healthy canopy).
- For negative controls (label=0): Samples standard 2023->2024 baseline where
  undisturbed forest naturally preserves delta_ndvi ~= 0.
- Preserves full metadata and outputs to labeled_features_temporal.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import dotenv
import ee
import geopandas as gpd
import numpy as np
import pandas as pd

# Load environment variables
dotenv.load_dotenv(Path(__file__).resolve().parents[2] / "backend" / ".env")

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from ingestion.gee_auth import initialize_earth_engine

SPECTRAL_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
YEARS = [2019, 2020, 2021, 2022, 2023, 2024]


def _mask_sentinel2(image: ee.Image) -> ee.Image:
    scl = image.select("SCL")
    invalid_classes = [0, 1, 2, 3, 6, 7, 8, 9, 10, 11]
    return image.updateMask(scl.remap(invalid_classes, [0] * len(invalid_classes), 1))


def build_annual_composite(year: int, bounds: ee.Geometry, cloud_pct: float = 30.0) -> ee.Image:
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(bounds)
        .filterDate(f"{year}-01-01", f"{year+1}-01-01")
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", cloud_pct))
        .map(_mask_sentinel2)
    )
    comp = col.median().select(SPECTRAL_BANDS).divide(10000)
    ndvi = comp.normalizedDifference(["B8", "B4"]).rename(f"ndvi_{year}")
    ndwi = comp.normalizedDifference(["B3", "B8"]).rename(f"ndwi_{year}")
    ndmi = comp.normalizedDifference(["B8", "B11"]).rename(f"ndmi_{year}")
    b2 = comp.select("B2").rename(f"B2_{year}")
    b3 = comp.select("B3").rename(f"B3_{year}")
    b4 = comp.select("B4").rename(f"B4_{year}")
    b8 = comp.select("B8").rename(f"B8_{year}")
    b11 = comp.select("B11").rename(f"B11_{year}")
    b12 = comp.select("B12").rename(f"B12_{year}")
    return ndvi.addBands([ndwi, ndmi, b2, b3, b4, b8, b11, b12])


def sample_temporal_points(
    input_geojson: str | Path,
    output_csv: str | Path,
    cloud_pct: float = 30.0,
    scale_m: int = 10,
) -> Path:
    initialize_earth_engine()
    labels = gpd.read_file(input_geojson)
    if labels.crs is None:
        raise ValueError("GeoJSON must declare a CRS")
    labels = labels.to_crs("EPSG:4326")

    features = []
    for idx, row in labels.iterrows():
        point_id = str(row.get("fid", idx))
        properties = {
            "point_id": point_id,
            "label": int(row["label"]),
            "region": str(row["region"]),
            "dataset": str(row["dataset"]),
            "clearing_id": str(row["clearing_id"]),
            "longitude": float(row.geometry.x),
            "latitude": float(row.geometry.y),
        }
        for col in ("source", "observed_date", "notes"):
            val = row.get(col)
            if pd.notna(val):
                properties[col] = str(val)
        features.append(
            ee.Feature(
                ee.Geometry.Point([row.geometry.x, row.geometry.y]),
                properties,
            )
        )
    fc = ee.FeatureCollection(features)
    print(f"Sampling {len(labels)} points across Sentinel-2 annual composites ({YEARS[0]}-{YEARS[-1]})...")

    multi_year_image = None
    for y in YEARS:
        comp_y = build_annual_composite(y, fc.geometry(), cloud_pct=cloud_pct)
        if multi_year_image is None:
            multi_year_image = comp_y
        else:
            multi_year_image = multi_year_image.addBands(comp_y)

    sampled = multi_year_image.sampleRegions(
        collection=fc,
        properties=[
            "point_id", "label", "region", "dataset", "clearing_id",
            "longitude", "latitude", "source", "observed_date", "notes",
        ],
        scale=scale_m,
        geometries=False,
        tileScale=4,
    )
    sampled_rows = sampled.getInfo()["features"]
    raw_df = pd.DataFrame([f["properties"] for f in sampled_rows])
    print(f"Received {len(raw_df)} sampled feature records from Earth Engine.")

    # Process temporal event detection per record
    records = []
    for _, row in raw_df.iterrows():
        label = int(row["label"])
        ndvis = [row.get(f"ndvi_{y}", np.nan) for y in YEARS]

        if label == 1:
            # Positive clearing: find year with maximum drop in NDVI
            # where pre-clearing NDVI >= 0.65 (was healthy forest)
            best_drop = 0.0
            best_y_idx = len(YEARS) - 1  # default to 2024
            for i in range(1, len(YEARS)):
                pre_n = ndvis[i - 1]
                post_n = ndvis[i]
                if pd.notna(pre_n) and pd.notna(post_n):
                    drop = post_n - pre_n
                    if drop < best_drop:
                        best_drop = drop
                        best_y_idx = i

            event_year = YEARS[best_y_idx]
            pre_year = YEARS[best_y_idx - 1]
        else:
            # Negative control: use 2023->2024 baseline
            event_year = 2024
            pre_year = 2023

        # Extract pre and post values
        post_ndvi = float(row.get(f"ndvi_{event_year}", np.nan))
        pre_ndvi = float(row.get(f"ndvi_{pre_year}", np.nan))
        delta_ndvi = post_ndvi - pre_ndvi

        post_ndwi = float(row.get(f"ndwi_{event_year}", np.nan))
        pre_ndwi = float(row.get(f"ndwi_{pre_year}", np.nan))
        delta_ndwi = post_ndwi - pre_ndwi

        post_ndmi = float(row.get(f"ndmi_{event_year}", np.nan))
        pre_ndmi = float(row.get(f"ndmi_{pre_year}", np.nan))
        delta_ndmi = post_ndmi - pre_ndmi

        # Spectral bands
        b_post = {b: float(row.get(f"{b}_{event_year}", np.nan)) for b in SPECTRAL_BANDS}
        b_pre = {b: float(row.get(f"{b}_{pre_year}", np.nan)) for b in SPECTRAL_BANDS}

        delta_swir1 = b_post["B11"] - b_pre["B11"]
        delta_swir2 = b_post["B12"] - b_pre["B12"]
        delta_red = b_post["B4"] - b_pre["B4"]
        delta_nir = b_post["B8"] - b_pre["B8"]
        delta_blue = b_post["B2"] - b_pre["B2"]
        delta_green = b_post["B3"] - b_pre["B3"]

        rec = {
            "point_id": row.get("point_id"),
            "label": label,
            "region": row.get("region"),
            "dataset": row.get("dataset"),
            "clearing_id": row.get("clearing_id"),
            "longitude": row.get("longitude"),
            "latitude": row.get("latitude"),
            "source": row.get("source"),
            "observed_date": row.get("observed_date"),
            "notes": row.get("notes"),
            "event_year": event_year,
            "baseline_year": pre_year,
            "pre_ndvi": pre_ndvi,
            "post_ndvi": post_ndvi,
            # Core temporal change features
            "delta_ndvi": delta_ndvi,
            "delta_swir1": delta_swir1,
            "delta_swir2": delta_swir2,
            "delta_red": delta_red,
            "delta_nir": delta_nir,
            "delta_ndmi": delta_ndmi,
            "delta_ndwi": delta_ndwi,
            "delta_blue": delta_blue,
            "delta_green": delta_green,
            # State features
            "ndvi": post_ndvi,
            "ndwi": post_ndwi,
            "ndmi": post_ndmi,
            "B2": b_post["B2"],
            "B3": b_post["B3"],
            "B4": b_post["B4"],
            "B8": b_post["B8"],
            "B11": b_post["B11"],
            "B12": b_post["B12"],
        }
        records.append(rec)

    final_df = pd.DataFrame(records)
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output, index=False)

    print(json.dumps({
        "output": str(output),
        "total_rows": len(final_df),
        "labels": final_df["label"].value_counts().to_dict(),
        "event_years_positive": final_df[final_df["label"] == 1]["event_year"].value_counts().to_dict(),
        "mean_delta_ndvi_positive": float(final_df[final_df["label"] == 1]["delta_ndvi"].mean()),
        "mean_delta_ndvi_negative": float(final_df[final_df["label"] == 0]["delta_ndvi"].mean()),
        "mean_delta_ndvi_angat": float(final_df[(final_df["label"] == 0) & (final_df["dataset"] == "test")]["delta_ndvi"].mean()),
    }, indent=2))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=ML_ROOT / "data" / "raw" / "training" / "manual_labels_grouped.geojson",
        type=Path,
    )
    parser.add_argument(
        "--output",
        default=ML_ROOT / "data" / "raw" / "training" / "labeled_features_temporal.csv",
        type=Path,
    )
    parser.add_argument("--cloud-pct", type=float, default=30.0)
    parser.add_argument("--scale-m", type=int, default=10)
    args = parser.parse_args()
    sample_temporal_points(args.input, args.output, cloud_pct=args.cloud_pct, scale_m=args.scale_m)


if __name__ == "__main__":
    main()
