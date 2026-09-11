"""Load externally supplied historical scenes and labels into ML tables."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd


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
