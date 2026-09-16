"""Load externally supplied historical scenes and labels into ML tables."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import geopandas as gpd
import pandas as pd
from sklearn.cluster import DBSCAN


def group_manual_labels(
    path: str | Path,
    *,
    distance_m: float = 50.0,
    label_column: str = "label",
    region_column: str = "region",
    dataset_column: str = "dataset",
) -> gpd.GeoDataFrame:
    """Add leakage-safe spatial group IDs to manually reviewed points.

    Points are clustered independently within each ``dataset``, ``region``,
    and label class. Clustering uses a projected CRS so ``distance_m`` is
    measured in meters. DBSCAN uses ``min_samples=1`` so every valid point is
    assigned to a group, including isolated samples.
    """
    if distance_m <= 0:
        raise ValueError("distance_m must be positive")

    labels = gpd.read_file(path)
    required = {label_column, region_column, dataset_column}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"manual labels missing columns: {sorted(missing)}")
    if labels.empty:
        raise ValueError("manual labels contain no features")
    if labels.geometry.is_empty.any() or labels.geometry.isna().any():
        raise ValueError("manual labels contain empty or missing geometries")
    if not labels.geometry.geom_type.eq("Point").all():
        raise ValueError("manual labels must contain only Point geometries")

    if labels.crs is None:
        raise ValueError("manual labels must declare a CRS")
    projected = labels.to_crs(labels.estimate_utm_crs())
    group_ids = pd.Series(index=labels.index, dtype="object")

    for group_key, indices in labels.groupby(
        [dataset_column, region_column, label_column], dropna=False
    ).groups.items():
        coordinates = projected.loc[indices].geometry.apply(
            lambda point: (point.x, point.y)
        ).tolist()
        cluster_labels = DBSCAN(
            eps=distance_m,
            min_samples=1,
            metric="euclidean",
        ).fit_predict(coordinates)
        dataset, region, label = (str(value) for value in group_key)
        for index, cluster_label in zip(indices, cluster_labels):
            group_ids.loc[index] = (
                f"{dataset}:{region}:{label}:{int(cluster_label):04d}"
            )

    result = labels.copy()
    result["clearing_id"] = group_ids
    return result


def write_grouped_manual_labels(
    input_path: str | Path,
    output_path: str | Path,
    *,
    distance_m: float = 50.0,
) -> Path:
    """Write grouped manual labels without modifying the source file."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    grouped = group_manual_labels(input_path, distance_m=distance_m)
    grouped.to_file(output, driver="GeoJSON")
    return output


def load_scene_manifest(path: str | Path) -> pd.DataFrame:
    """Load a scene manifest exported from GEE or a local acquisition job."""
    frame = pd.read_csv(path)
    required = {"capture_date", "source", "cloud_cover_pct", "raster_ref"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"scene manifest missing columns: {sorted(missing)}")
    frame["capture_date"] = pd.to_datetime(frame["capture_date"], utc=True)
    return frame.sort_values("capture_date").reset_index(drop=True)


def load_labeled_features(
    path: str | Path,
    label_column: str = "label",
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load a labeled feature CSV, keeping labels separate from predictors."""
    frame = pd.read_csv(path)
    if label_column not in frame:
        raise ValueError(f"labeled dataset must contain '{label_column}'")
    labels = frame.pop(label_column).astype(int)
    if frame.empty:
        raise ValueError("labeled dataset contains no feature columns")
    if labels.nunique() < 2:
        raise ValueError("labeled dataset must contain at least two label classes")
    return frame, labels
