"""Train and persist the TANAW Random Forest classifier."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train_random_forest(
    features: pd.DataFrame,
    labels: Iterable[int],
    n_estimators: int = 200,
    random_state: int = 42,
) -> Pipeline:
    """Fit a classifier from caller-supplied, labeled raster features."""
    if features.empty:
        raise ValueError("features must contain at least one row")
    target = pd.Series(labels, index=features.index)
    if len(target) != len(features):
        raise ValueError("labels length must match feature rows")
    if target.nunique() < 2:
        raise ValueError("labels must contain at least two classes")

    model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        )),
    ])
    model.fit(features, target)
    return model


def save_model(model: Pipeline, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)
    return destination


def load_model(path: str | Path) -> Pipeline:
    model = joblib.load(path)
    if not isinstance(model, Pipeline):
        raise TypeError("saved model is not a scikit-learn Pipeline")
    return model
