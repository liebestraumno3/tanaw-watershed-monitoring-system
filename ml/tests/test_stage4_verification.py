"""Stage 4 ML verification tests for GEE compound co-occurrence enrichment helpers."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from shapely.geometry import box

_ML_ROOT = Path(__file__).resolve().parents[1]
if str(_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(_ML_ROOT))

from feature_contract import (  # noqa: E402
    ALPHAEARTH_EMBEDDING_BANDS,
    compute_embedding_drift_score,
    imerg_half_hourly_sum_to_mm,
)
from ingestion.fetch_scenes import (  # noqa: E402
    COPERNICUS_DEM_COLLECTION,
    FIRMS_COLLECTION,
    IMERG_PRECIPITATION_COLLECTION,
    ALPHAEARTH_EMBEDDING_COLLECTION,
    compound_signals_sidecar_path,
    enrich_scene_compound_signals,
    fetch_candidate_embedding_drift,
    fetch_candidate_firms_hotspots,
    fetch_candidate_terrain,
    fetch_watershed_rainfall_summary,
)


class _FakeResult:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def getInfo(self) -> Any:
        return self._payload


class _FakeGeometry:
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.buffered_m: float | None = None

    def buffer(self, meters: float) -> "_FakeGeometry":
        cloned = _FakeGeometry(self.payload)
        cloned.buffered_m = float(meters)
        return cloned


class _FakeGeometryFactory:
    @staticmethod
    def Polygon(coords: Any) -> _FakeGeometry:
        return _FakeGeometry({"type": "Polygon", "coordinates": coords})

    @staticmethod
    def Rectangle(bounds: Any) -> _FakeGeometry:
        return _FakeGeometry({"type": "Rectangle", "bounds": list(bounds)})

    def __call__(self, geojson: Any) -> _FakeGeometry:
        return _FakeGeometry(geojson)


class _FakeReducer:
    @staticmethod
    def mean() -> str:
        return "mean"

    @staticmethod
    def max() -> str:
        return "max"


class _FakeImage:
    def __init__(self, kind: str, *, ee_ref: "_FakeEE", meta: dict[str, Any] | None = None) -> None:
        self.kind = kind
        self._ee = ee_ref
        self.meta = dict(meta or {})

    def addBands(self, other: "_FakeImage") -> "_FakeImage":
        return _FakeImage("dem_slope", ee_ref=self._ee, meta={**self.meta, **other.meta})

    def select(self, bands: Any) -> "_FakeImage":
        return _FakeImage(self.kind, ee_ref=self._ee, meta={**self.meta, "bands": bands})

    def multiply(self, factor: float) -> "_FakeImage":
        return _FakeImage(self.kind, ee_ref=self._ee, meta={**self.meta, "factor": float(factor)})

    def reduceRegion(
        self,
        *,
        reducer: Any,
        geometry: _FakeGeometry,
        scale: int,
        maxPixels: int,
    ) -> _FakeResult:
        self._ee.calls.append((self.kind, reducer, geometry.buffered_m, self.meta))
        if self.kind == "dem_slope":
            return _FakeResult({"DEM": 318.4, "slope": 24.6})
        if self.kind == "imerg_sum":
            start = str(self.meta.get("start", ""))
            end = str(self.meta.get("end", ""))
            days = (np.datetime64(end) - np.datetime64(start)).astype(int)
            raw_rate_sum = 180.0 if days <= 7 else 520.0
            factor = float(self.meta.get("factor", 1.0))
            return _FakeResult({"precipitation": raw_rate_sum * factor})
        if self.kind == "firms_max":
            if self._ee.firms_empty:
                return _FakeResult({"T21": None})
            assert geometry.buffered_m == 250.0
            return _FakeResult({"T21": 334.75})
        if self.kind == "alphaearth":
            year = int(self.meta.get("year", 0))
            if year <= 2024:
                vec = {b: 1.0 / 8.0 for b in ALPHAEARTH_EMBEDDING_BANDS}
            else:
                vec = {
                    b: (1.0 / 8.0 if idx < 32 else -1.0 / 8.0)
                    for idx, b in enumerate(ALPHAEARTH_EMBEDDING_BANDS)
                }
            return _FakeResult(vec)
        return _FakeResult({})


class _FakeCollection:
    def __init__(self, collection_id: str, ee_ref: "_FakeEE", meta: dict[str, Any] | None = None) -> None:
        self.collection_id = collection_id
        self._ee = ee_ref
        self.meta = dict(meta or {})

    def filterBounds(self, _geom: Any) -> "_FakeCollection":
        return _FakeCollection(self.collection_id, self._ee, self.meta)

    def filterDate(self, start: str, end: str) -> "_FakeCollection":
        next_meta = {**self.meta, "start": start, "end": end}
        if self.collection_id == ALPHAEARTH_EMBEDDING_COLLECTION:
            next_meta["year"] = int(start[:4])
        return _FakeCollection(self.collection_id, self._ee, next_meta)

    def select(self, bands: Any) -> "_FakeCollection":
        return _FakeCollection(self.collection_id, self._ee, {**self.meta, "bands": bands})

    def size(self) -> _FakeResult:
        if self.collection_id == IMERG_PRECIPITATION_COLLECTION:
            return _FakeResult(0 if self._ee.imerg_empty else 48)
        if self.collection_id == FIRMS_COLLECTION:
            return _FakeResult(0 if self._ee.firms_empty else 3)
        if self.collection_id == ALPHAEARTH_EMBEDDING_COLLECTION:
            year = int(self.meta.get("year", 0))
            return _FakeResult(0 if year in self._ee.missing_embedding_years else 1)
        return _FakeResult(1)

    def mosaic(self) -> _FakeImage:
        if self.collection_id == COPERNICUS_DEM_COLLECTION:
            return _FakeImage("dem", ee_ref=self._ee, meta=self.meta)
        if self.collection_id == ALPHAEARTH_EMBEDDING_COLLECTION:
            return _FakeImage("alphaearth", ee_ref=self._ee, meta=self.meta)
        return _FakeImage(self.collection_id, ee_ref=self._ee, meta=self.meta)

    def sum(self) -> _FakeImage:
        return _FakeImage("imerg_sum", ee_ref=self._ee, meta=self.meta)

    def max(self) -> _FakeImage:
        return _FakeImage("firms_max", ee_ref=self._ee, meta=self.meta)


class _FakeTerrain:
    @staticmethod
    def slope(image: _FakeImage) -> _FakeImage:
        return _FakeImage("slope", ee_ref=image._ee, meta=image.meta)


class _FakeEE:
    Geometry = _FakeGeometryFactory()
    Reducer = _FakeReducer()
    Terrain = _FakeTerrain()

    def __init__(
        self,
        *,
        imerg_empty: bool = False,
        firms_empty: bool = False,
        missing_embedding_years: set[int] | None = None,
    ) -> None:
        self.imerg_empty = imerg_empty
        self.firms_empty = firms_empty
        self.missing_embedding_years = set(missing_embedding_years or set())
        self.calls: list[tuple[Any, ...]] = []

    def ImageCollection(self, collection_id: str) -> _FakeCollection:
        return _FakeCollection(collection_id, self)


def test_embedding_drift_and_imerg_conversion_contracts() -> None:
    assert len(ALPHAEARTH_EMBEDDING_BANDS) == 64
    assert imerg_half_hourly_sum_to_mm(100.0) == pytest.approx(50.0)
    assert imerg_half_hourly_sum_to_mm(None) is None

    unit = np.full(64, 1.0 / 8.0, dtype=np.float64)
    assert compute_embedding_drift_score(unit, unit) == pytest.approx(0.0, abs=1e-9)

    ortho = np.array([1.0 / 8.0 if i < 32 else -1.0 / 8.0 for i in range(64)], dtype=np.float64)
    assert compute_embedding_drift_score(unit, ortho) == pytest.approx(1.0, abs=1e-9)

    flipped = -unit
    assert compute_embedding_drift_score(unit, flipped) == pytest.approx(2.0, abs=1e-9)

    assert compute_embedding_drift_score(unit[:16], unit) is None
    assert compute_embedding_drift_score({b: 0.1 for b in ALPHAEARTH_EMBEDDING_BANDS[:10]}, unit) is None


def test_gee_compound_helpers_extract_signals_and_cache_sidecars(tmp_path: Path) -> None:
    cand_poly = box(121.14, 14.94, 121.142, 14.942)
    fake_ee = _FakeEE()
    raster_path = tmp_path / "angat_sentinel-2_2025-05-01_2025-05-20.tif"
    raster_path.write_bytes(b"stub")
    sidecar = compound_signals_sidecar_path(raster_path)

    payload = enrich_scene_compound_signals(
        [cand_poly],
        capture_date="2025-05-20",
        date_start="2025-05-01",
        date_end="2025-05-20",
        historical_date_end="2024-05-20",
        cache_path=sidecar,
        ee_module=fake_ee,
    )
    assert sidecar.is_file()
    assert payload["watershed_precipitation"]["rainfall_7d_mm"] == pytest.approx(90.0)
    assert payload["watershed_precipitation"]["rainfall_30d_mm"] == pytest.approx(260.0)
    cand = payload["candidates"][0]
    assert cand["elevation_m"] == pytest.approx(318.4)
    assert cand["slope_deg"] == pytest.approx(24.6)
    assert cand["rainfall_7d_mm"] == pytest.approx(90.0)
    assert cand["rainfall_30d_mm"] == pytest.approx(260.0)
    assert cand["thermal_hotspot_detected"] is True
    assert cand["firms_max_brightness"] == pytest.approx(334.75)
    assert cand["embedding_drift_score"] == pytest.approx(1.0, abs=1e-4)

    # Subsequent call reuses JSON cache cleanly without calling Earth Engine again
    prior_calls = len(fake_ee.calls)
    cached_payload = enrich_scene_compound_signals(
        [cand_poly],
        capture_date="2025-05-20",
        cache_path=sidecar,
        ee_module=fake_ee,
    )
    assert len(fake_ee.calls) == prior_calls
    assert cached_payload == payload


def test_offline_dem_cache_and_missing_asset_graceful_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cand_poly = box(121.14, 14.94, 121.142, 14.942)
    dem_tif = tmp_path / "cached_dem.tif"
    transform = Affine.translation(121.138, 14.944) @ Affine.scale(0.0005, -0.0005)
    dem_stack = np.stack(
        [np.full((16, 16), 275.5, dtype=np.float32), np.full((16, 16), 19.25, dtype=np.float32)],
        axis=0,
    )
    with rasterio.open(
        dem_tif,
        "w",
        driver="GTiff",
        height=16,
        width=16,
        count=2,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(dem_stack)

    terrain_cached = fetch_candidate_terrain([cand_poly], dem_cache_path=dem_tif)
    assert terrain_cached == [{"elevation_m": pytest.approx(275.5), "slope_deg": pytest.approx(19.25)}]

    # Missing annual embeddings / empty FIRMS / empty IMERG return safe fallbacks
    missing_ee = _FakeEE(imerg_empty=True, firms_empty=True, missing_embedding_years={2025})
    assert fetch_watershed_rainfall_summary("2025-05-20", ee_module=missing_ee)["rainfall_7d_mm"] is None
    assert fetch_candidate_firms_hotspots(
        [cand_poly], date_end="2025-05-20", ee_module=missing_ee
    ) == [{"thermal_hotspot_detected": False, "firms_max_brightness": None}]
    assert fetch_candidate_embedding_drift(
        [cand_poly], current_year=2025, baseline_year=2024, ee_module=missing_ee
    ) == [{"embedding_drift_score": None}]

    # Completely offline / GEE auth failure never raises
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("GEE_SERVICE_ACCOUNT_JSON_PATH", raising=False)
    offline_payload = enrich_scene_compound_signals(
        [cand_poly],
        capture_date="2025-05-20",
        cache_path=tmp_path / "missing.compound-signals.json",
    )
    assert len(offline_payload["candidates"]) == 1
    assert offline_payload["candidates"][0]["elevation_m"] is None
    assert offline_payload["candidates"][0]["rainfall_7d_mm"] is None
    assert os.getenv("ENVIRONMENT") == "production"
