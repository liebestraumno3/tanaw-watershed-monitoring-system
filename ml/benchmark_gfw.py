"""Benchmark detector predictions against supplied Global Forest Watch labels."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject
from sklearn.metrics import classification_report, confusion_matrix


def build_gfw_labels_csv(
    reference_raster: str | Path,
    lossyear_raster: str | Path,
    output_csv: str | Path,
    *,
    treecover_raster: str | Path | None = None,
    datamask_raster: str | Path | None = None,
    loss_year_start: int = 2001,
    loss_year_end: int = 2024,
    minimum_treecover_pct: float = 30.0,
) -> Path:
    """Align Hansen GFC loss labels to a TANAW reference raster grid.

    The output uses stable row/column IDs so TANAW predictions can be joined
    to the same cells. Hansen ``lossyear`` values are offsets from 2000.
    Pixels outside the requested baseline forest and valid data mask are
    excluded from the output.
    """
    if loss_year_start > loss_year_end:
        raise ValueError("loss_year_start must be <= loss_year_end")
    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(reference_raster) as reference:
        shape = (reference.height, reference.width)
        transform = reference.transform
        crs = reference.crs

        def aligned(path: str | Path, dtype: str) -> np.ndarray:
            with rasterio.open(path) as source:
                result = np.zeros(shape, dtype=dtype)
                reproject(
                    source=rasterio.band(source, 1),
                    destination=result,
                    src_transform=source.transform,
                    src_crs=source.crs,
                    dst_transform=transform,
                    dst_crs=crs,
                    resampling=Resampling.nearest,
                )
                return result

        lossyear = aligned(lossyear_raster, "uint8")
        eligible = np.ones(shape, dtype=bool)
        if treecover_raster is not None:
            eligible &= aligned(treecover_raster, "uint8") >= minimum_treecover_pct
        if datamask_raster is not None:
            eligible &= aligned(datamask_raster, "uint8") == 1

        first_year = loss_year_start - 2000
        last_year = loss_year_end - 2000
        labels = (lossyear >= first_year) & (lossyear <= last_year)
        rows, cols = np.where(eligible)
        xs, ys = rasterio.transform.xy(transform, rows, cols)

    frame = pd.DataFrame({
        "pixel_id": [f"{row}_{col}" for row, col in zip(rows, cols)],
        "row": rows,
        "col": cols,
        "x": xs,
        "y": ys,
        "label": labels[rows, cols].astype("int8"),
    })
    frame.to_csv(destination, index=False)
    return destination


def benchmark_against_gfw(
    predictions_csv: str | Path,
    gfw_labels_csv: str | Path,
    id_column: str = "pixel_id",
    label_column: str = "label",
) -> dict:
    """Join predictions to a GFW-exported label table and report metrics.

    This function does not download or claim ownership of GFW data. The caller
    must supply a legally obtained, documented export with matching IDs.
    """
    predictions = pd.read_csv(predictions_csv)
    labels = pd.read_csv(gfw_labels_csv)
    for frame, name in ((predictions, "predictions"), (labels, "labels")):
        if id_column not in frame or label_column not in frame:
            raise ValueError(f"{name} must contain {id_column!r} and {label_column!r}")
    joined = predictions[[id_column, label_column]].merge(
        labels[[id_column, label_column]],
        on=id_column,
        suffixes=("_pred", "_gfw"),
    )
    if joined.empty:
        raise ValueError("no matching IDs between predictions and GFW labels")
    y_true = joined[f"{label_column}_gfw"]
    y_pred = joined[f"{label_column}_pred"]
    return {
        "matched_rows": int(len(joined)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }
