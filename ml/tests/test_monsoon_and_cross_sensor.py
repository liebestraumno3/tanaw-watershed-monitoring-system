"""Tests for monsoon cloud escalation, Sentinel-1 SAR, cross-sensor grid alignment, and driver triage."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from shapely.geometry import box

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ML_ROOT = _REPO_ROOT / "ml"
_BACKEND_ROOT = _REPO_ROOT / "backend"
for _p in (str(_ML_ROOT), str(_BACKEND_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ingestion.angat_watershed import ANGAT_BOUNDS  # noqa: E402
from ingestion.fetch_scenes import (  # noqa: E402
    S1_GRD_COLLECTION,
    SceneQuery,
    _resolve_collection,
    build_acquisition_metadata,
    compute_sar_change_signal,
    download_composite_scene_with_metadata,
    query_scenes,
    query_sentinel1_sar,
    recommended_scale_m,
)


class _FakeValue:
    def __init__(self, val: Any) -> None:
        self._val = val

    def getInfo(self) -> Any:
        return self._val


class _FakeImage:
    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self._payload = payload or {}

    def select(self, _bands: Any) -> "_FakeImage":
        return self

    def remap(self, _src: Any, _dst: Any, _default: Any) -> "_FakeImage":
        return self

    def bitwiseAnd(self, _mask: Any) -> "_FakeImage":
        return self

    def eq(self, _val: Any) -> "_FakeImage":
        return self

    def updateMask(self, _mask: Any) -> "_FakeImage":
        return self

    def mask(self) -> "_FakeImage":
        return self

    def unmask(self, _val: Any) -> "_FakeImage":
        return self

    def rename(self, _name: Any) -> "_FakeImage":
        return self

    def toFloat(self) -> "_FakeImage":
        return self

    def divide(self, _val: float) -> "_FakeImage":
        return self

    def multiply(self, _val: float) -> "_FakeImage":
        return self

    def add(self, _val: float) -> "_FakeImage":
        return self

    def clamp(self, _lo: float, _hi: float) -> "_FakeImage":
        return self

    def addBands(self, _other: Any) -> "_FakeImage":
        return self

    def getDownloadURL(self, _params: dict[str, Any]) -> str:
        return "https://example.test/monsoon-composite.tif"

    def reduceRegion(self, **_kwargs: Any) -> _FakeValue:
        return _FakeValue(self._payload)


class _FakeEscalationCollection:
    def __init__(
        self,
        collection_id: str,
        ee_ref: "_FakeEscalationEE",
        *,
        cloud_lt: float | None = None,
        date_start: str | None = None,
        date_end: str | None = None,
    ) -> None:
        self.collection_id = collection_id
        self._ee = ee_ref
        self.cloud_lt = cloud_lt
        self.date_start = date_start
        self.date_end = date_end
        self.filters: list[tuple[Any, ...]] = []

    def filterBounds(self, _bounds: Any) -> "_FakeEscalationCollection":
        return self

    def filterDate(self, start: str, end: str) -> "_FakeEscalationCollection":
        self.date_start = start
        self.date_end = end
        return self

    def filter(self, cond: Any) -> "_FakeEscalationCollection":
        self.filters.append(cond)
        if isinstance(cond, tuple) and len(cond) == 3 and cond[0] == "lt":
            self.cloud_lt = float(cond[2])
        return self

    def merge(self, _other: "_FakeEscalationCollection") -> "_FakeEscalationCollection":
        return self

    def sort(self, _field: str) -> "_FakeEscalationCollection":
        return self

    def select(self, _bands: Any) -> "_FakeEscalationCollection":
        return self

    def map(self, _fn: Any) -> "_FakeEscalationCollection":
        return self

    def median(self) -> _FakeImage:
        if self.collection_id == S1_GRD_COLLECTION:
            if self.date_start in self._ee.s1_vh_by_start:
                return _FakeImage({"VH": self._ee.s1_vh_by_start[self.date_start]})
            return _FakeImage({})
        return _FakeImage()

    def first(self) -> _FakeImage:
        return self.median()

    def size(self) -> _FakeValue:
        if self.collection_id == S1_GRD_COLLECTION:
            self._ee.s1_queries.append(
                {
                    "date_start": self.date_start,
                    "date_end": self.date_end,
                    "filters": list(self.filters),
                }
            )
            return _FakeValue(self._ee.s1_counts_by_start.get(self.date_start, self._ee.s1_default_count))

        thresh = self.cloud_lt if self.cloud_lt is not None else 0.0
        self._ee.optical_checks.append((self.collection_id, thresh))
        by_thresh = self._ee.counts.get(self.collection_id, {})
        return _FakeValue(int(by_thresh.get(thresh, 0)))


class _FakeEscalationEE:
    class Geometry:
        @staticmethod
        def Rectangle(bounds: Any) -> dict[str, Any]:
            return {"rectangle": list(bounds)}

        @staticmethod
        def Polygon(coords: Any) -> dict[str, Any]:
            return {"polygon": coords}

        def __call__(self, geojson: Any) -> Any:
            return geojson

    class Filter:
        @staticmethod
        def lt(field: str, value: float) -> tuple[str, str, float]:
            return ("lt", field, float(value))

        @staticmethod
        def eq(field: str, value: Any) -> tuple[str, str, Any]:
            return ("eq", field, value)

        @staticmethod
        def listContains(field: str, value: Any) -> tuple[str, str, Any]:
            return ("listContains", field, value)

    class Reducer:
        @staticmethod
        def mean() -> str:
            return "mean"

    @staticmethod
    def Image(_val: Any) -> _FakeImage:
        return _FakeImage()

    def __init__(
        self,
        counts: dict[str, dict[float, int]] | None = None,
        *,
        s1_default_count: int = 0,
        s1_counts_by_start: dict[str, int] | None = None,
        s1_vh_by_start: dict[str, float] | None = None,
    ) -> None:
        self.counts = counts or {}
        self.optical_checks: list[tuple[str, float]] = []
        self.s1_default_count = s1_default_count
        self.s1_counts_by_start = s1_counts_by_start or {}
        self.s1_vh_by_start = s1_vh_by_start or {}
        self.s1_queries: list[dict[str, Any]] = []

    def ImageCollection(self, collection_id: str) -> _FakeEscalationCollection:
        return _FakeEscalationCollection(collection_id, self)


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False

    def read(self) -> bytes:
        return self._payload


def test_recommended_scale_m_and_atomic_download_scale(tmp_path: Path) -> None:
    assert recommended_scale_m("sentinel-2") == 10
    assert recommended_scale_m("landsat") == 30
    assert recommended_scale_m("LANDSAT") == 30
    assert recommended_scale_m("unknown") == 10

    from app.services.scene_jobs import _atomic_download_scene

    recorded_scales: list[tuple[str, int]] = []

    class _StubFetchScenes:
        @staticmethod
        def recommended_scale_m(source: str) -> int:
            return recommended_scale_m(source)

        @staticmethod
        def download_composite_scene_with_metadata(query: Any, path: Path, **kwargs: Any):
            recorded_scales.append((query.source, kwargs["scale_m"]))
            Path(path).write_bytes(b"stub-tif")
            return Path(path), {
                "selected_source": query.source,
                "scene_count": 2,
                "composite_used": True,
            }

    temp_paths: list[Path] = []
    _atomic_download_scene(
        _StubFetchScenes,
        SceneQuery("2025-07-01", "2025-07-20", 20.0, "sentinel-2"),
        tmp_path / "s2.tif",
        job_id="12345678-abcd",
        created_temp_paths=temp_paths,
    )
    _atomic_download_scene(
        _StubFetchScenes,
        SceneQuery("2025-07-01", "2025-07-20", 20.0, "landsat"),
        tmp_path / "ls.tif",
        job_id="87654321-abcd",
        created_temp_paths=temp_paths,
    )
    assert recorded_scales == [("sentinel-2", 10), ("landsat", 30)]


def _open_isolated_sqlite_session(tmp_path: Path):
    """Create an initialized temporary SQLite+spatial session for cross-layer ML tests."""
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import sessionmaker

    from app.db.base import Base
    from app.db.session import setup_sqlite_spatial
    import app.models.models  # noqa: F401

    db_file = tmp_path / f"monsoon_test_{uuid4().hex[:8]}.db"
    eng = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    event.listen(eng, "connect", setup_sqlite_spatial)
    Base.metadata.create_all(bind=eng)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    return session_factory(), eng


def test_run_real_scene_job_preserves_effective_cloud_pct_and_scale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.enums import ProcessingStatus
    from app.models.models import NdviScene, ProcessingJob
    from app.services import ml_persistence, scene_jobs
    from ingestion import fetch_scenes

    storage_root = tmp_path / "job_rasters"
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(storage_root))
    ml_persistence._ensure_ml_importable()

    seen_downloads: list[tuple[str, float, int]] = []
    captured_scene_meta: list[dict[str, Any]] = []

    def fake_query_scenes(query: SceneQuery) -> dict[str, Any]:
        return {
            "source": "landsat",
            "count": 2,
            "effective_cloud_pct": 50.0,
            "cloud_threshold_escalated": True,
        }

    def fake_download(query: SceneQuery, path: Path, **kwargs: Any):
        seen_downloads.append((query.source, query.cloud_pct, kwargs["scale_m"]))
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"stub")
        return dest, {
            "selected_source": query.source,
            "scene_count": 2,
            "composite_used": True,
            "effective_cloud_pct": query.cloud_pct,
        }

    def fake_persist(db: Any, **kwargs: Any):
        captured_scene_meta.append(kwargs["scene_metadata"])
        from geoalchemy2.shape import from_shape

        scene = NdviScene(
            capture_date=kwargs["capture_date"],
            source=kwargs["source"],
            cloud_cover_pct=kwargs["cloud_cover_pct"],
            geometry=from_shape(box(121.1, 14.9, 121.2, 15.0), srid=4326),
            raster_ref=kwargs["raster_path"],
            processing_status=ProcessingStatus.COMPLETE,
        )
        db.add(scene)
        db.commit()
        db.refresh(scene)
        return scene

    monkeypatch.setattr(fetch_scenes, "query_scenes", fake_query_scenes)
    monkeypatch.setattr(fetch_scenes, "download_composite_scene_with_metadata", fake_download)
    monkeypatch.setattr(
        fetch_scenes,
        "fetch_jrc_max_extent_mask",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    monkeypatch.setattr(ml_persistence, "persist_downloaded_scene", fake_persist)

    db, eng = _open_isolated_sqlite_session(tmp_path)
    job_id = None
    scene_id = None
    try:
        job, _ = scene_jobs.enqueue_processing_job(
            db,
            date_start="2025-07-01",
            date_end="2025-07-20",
            cloud_pct=20.0,
            trigger_source="manual",
        )
        job_id = job.id
        scene_jobs.run_real_scene_job(job.id, db=db)
        db.refresh(job)
        scene_id = job.scene_id
        assert job.status == ProcessingStatus.COMPLETE
        assert seen_downloads == [("landsat", 50.0, 30)]
        assert len(captured_scene_meta) == 1
        assert captured_scene_meta[0]["cloud_threshold_escalated"] is True
        assert captured_scene_meta[0]["effective_cloud_pct"] == pytest.approx(50.0)
        assert captured_scene_meta[0]["requested_cloud_pct"] == pytest.approx(20.0)
        assert any("escalated" in w.lower() for w in captured_scene_meta[0]["quality_warnings"])
    finally:
        if job_id is not None:
            db.query(ProcessingJob).filter(ProcessingJob.id == job_id).delete(
                synchronize_session=False
            )
        if scene_id is not None:
            db.query(NdviScene).filter(NdviScene.id == scene_id).delete(
                synchronize_session=False
            )
        db.commit()
        db.close()
        eng.dispose()


def test_adaptive_monsoon_cloud_escalation_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Case 1: S2 has 0 at 20%, 3 at 50% -> escalates S2 to 50% without Landsat fallback
    ee_s2_50 = _FakeEscalationEE(
        {"COPERNICUS/S2_SR_HARMONIZED": {20.0: 0, 50.0: 3, 80.0: 5}}
    )
    q_meta = query_scenes(SceneQuery("2025-07-01", "2025-07-20", 20.0), ee_module=ee_s2_50)
    assert q_meta["source"] == "sentinel-2"
    assert q_meta["count"] == 3
    assert q_meta["cloud_pct"] == pytest.approx(20.0)
    assert q_meta["effective_cloud_pct"] == pytest.approx(50.0)
    assert q_meta["cloud_threshold_escalated"] is True
    assert q_meta["composite_eligible"] is True
    assert q_meta["fallback_used"] is False
    assert any("escalated" in w.lower() for w in q_meta["quality_warnings"])
    assert ee_s2_50.optical_checks == [
        ("COPERNICUS/S2_SR_HARMONIZED", 20.0),
        ("COPERNICUS/S2_SR_HARMONIZED", 50.0),
    ]

    monkeypatch.setattr("ingestion.fetch_scenes.urlopen", lambda url, **_kw: _FakeResponse(b"s2-50"))
    _, dl_meta = download_composite_scene_with_metadata(
        SceneQuery("2025-07-01", "2025-07-20", 20.0),
        tmp_path / "s2_50.tif",
        ee_module=ee_s2_50,
    )
    assert dl_meta["selected_source"] == "sentinel-2"
    assert dl_meta["cloud_threshold_escalated"] is True
    assert dl_meta["effective_cloud_pct"] == pytest.approx(50.0)
    assert dl_meta["requested_cloud_pct"] == pytest.approx(20.0)

    # Case 2: S2 has 0 at 20/50/80, Landsat has 2 at 50 -> escalates Landsat to 50
    ee_ls_50 = _FakeEscalationEE(
        {
            "COPERNICUS/S2_SR_HARMONIZED": {20.0: 0, 50.0: 0, 80.0: 0},
            "LANDSAT/LC08/C02/T1_L2": {20.0: 0, 50.0: 2, 80.0: 4},
        }
    )
    ls_meta = query_scenes(SceneQuery("2025-07-01", "2025-07-20", 20.0), ee_module=ee_ls_50)
    assert ls_meta["source"] == "landsat"
    assert ls_meta["count"] == 2
    assert ls_meta["effective_cloud_pct"] == pytest.approx(50.0)
    assert ls_meta["cloud_threshold_escalated"] is True
    assert ls_meta["fallback_used"] is True
    assert ee_ls_50.optical_checks == [
        ("COPERNICUS/S2_SR_HARMONIZED", 20.0),
        ("COPERNICUS/S2_SR_HARMONIZED", 50.0),
        ("COPERNICUS/S2_SR_HARMONIZED", 80.0),
        ("LANDSAT/LC08/C02/T1_L2", 20.0),
        ("LANDSAT/LC08/C02/T1_L2", 50.0),
    ]

    # Case 3: allow_cloud_escalation=False preserves single-threshold behavior
    ee_disabled = _FakeEscalationEE(
        {
            "COPERNICUS/S2_SR_HARMONIZED": {20.0: 0, 50.0: 4},
            "LANDSAT/LC08/C02/T1_L2": {20.0: 1},
        }
    )
    _, selected_query, count = _resolve_collection(
        ee_disabled,
        SceneQuery("2025-07-01", "2025-07-20", 20.0),
        allow_cloud_escalation=False,
    )
    assert selected_query.source == "landsat"
    assert selected_query.cloud_pct == pytest.approx(20.0)
    assert count == 1

    # Case 4: Backward compatibility of build_acquisition_metadata defaults
    legacy_meta = build_acquisition_metadata("sentinel-2", "sentinel-2", 3, composite_used=True)
    assert legacy_meta["cloud_threshold_escalated"] is False
    assert "effective_cloud_pct" not in legacy_meta


def test_sentinel1_sar_query_and_change_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    assert S1_GRD_COLLECTION == "COPERNICUS/S1_GRD"
    cand_a = box(121.14, 14.94, 121.142, 14.942)
    cand_b = box(121.15, 14.95, 121.152, 14.952)

    ee_sar = _FakeEscalationEE(
        s1_counts_by_start={"2025-07-01": 4, "2024-07-01": 5},
        s1_vh_by_start={"2025-07-01": -15.6, "2024-07-01": -13.2},
    )
    sar_meta = query_sentinel1_sar("2025-07-01", "2025-07-20", ee_module=ee_sar)
    assert sar_meta["status"] == "ok"
    assert sar_meta["collection_id"] == S1_GRD_COLLECTION
    assert sar_meta["count"] == 4
    assert sar_meta["bounds"] == ANGAT_BOUNDS
    assert ("eq", "instrumentMode", "IW") in ee_sar.s1_queries[0]["filters"]
    assert ("listContains", "transmitterReceiverPolarisation", "VH") in ee_sar.s1_queries[0]["filters"]
    assert ("listContains", "transmitterReceiverPolarisation", "VV") in ee_sar.s1_queries[0]["filters"]

    # Loss > 1.5 dB drop triggers disturbance flag
    sig_drop = compute_sar_change_signal(
        [cand_a],
        date_start="2025-07-01",
        date_end="2025-07-20",
        historical_date_start="2024-07-01",
        historical_date_end="2024-07-20",
        ee_module=ee_sar,
    )
    assert len(sig_drop) == 1
    assert sig_drop[0]["sar_delta_vh_db"] == pytest.approx(-2.4)
    assert sig_drop[0]["sar_disturbance_flag"] is True

    # Minor change (-0.4 dB) does not trigger disturbance flag
    ee_mild = _FakeEscalationEE(
        s1_counts_by_start={"2025-07-01": 3, "2024-07-01": 3},
        s1_vh_by_start={"2025-07-01": -13.6, "2024-07-01": -13.2},
    )
    sig_mild = compute_sar_change_signal(
        [cand_b],
        date_start="2025-07-01",
        date_end="2025-07-20",
        historical_date_start="2024-07-01",
        historical_date_end="2024-07-20",
        ee_module=ee_mild,
    )
    assert sig_mild[0]["sar_delta_vh_db"] == pytest.approx(-0.4)
    assert sig_mild[0]["sar_disturbance_flag"] is False

    # Empty S1 collection and offline GEE degrade gracefully to None
    ee_empty = _FakeEscalationEE(s1_default_count=0)
    assert compute_sar_change_signal(
        [cand_a],
        date_start="2025-07-01",
        date_end="2025-07-20",
        ee_module=ee_empty,
    ) == [{"sar_delta_vh_db": None, "sar_disturbance_flag": None}]

    monkeypatch.setattr(
        "ingestion.fetch_scenes.initialize_earth_engine",
        lambda: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    offline_query = query_sentinel1_sar("2025-07-01", "2025-07-20")
    assert offline_query["status"] == "unavailable"
    assert offline_query["count"] == 0
    assert compute_sar_change_signal(
        [cand_a],
        date_start="2025-07-01",
        date_end="2025-07-20",
    ) == [{"sar_delta_vh_db": None, "sar_disturbance_flag": None}]


def _write_geotiff(path: Path, data: np.ndarray, transform: Affine, *, crs: str = "EPSG:4326") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=str(data.dtype),
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(data)


def test_cross_sensor_grid_reprojection_and_driver_classification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.models.models import Alert, DegradationEvent, NdviScene
    from app.services import ml_persistence

    # 1. Direct unit checks on classify_disturbance_driver (including SAR corroboration)
    driver_fire, rat_fire = ml_persistence.classify_disturbance_driver(
        slope_deg=35.0,
        rainfall_7d_mm=150.0,
        thermal_hotspot_detected=True,
    )
    assert driver_fire == "kaingin_or_fire_suspected"
    assert "triage heuristic" in rat_fire.lower()

    driver_slide, rat_slide = ml_persistence.classify_disturbance_driver(
        slope_deg=32.0,
        rainfall_7d_mm=110.0,
        thermal_hotspot_detected=False,
        sar_delta_vh_db=-2.1,
    )
    assert driver_slide == "landslide_or_storm_suspected"
    assert "steep terrain" in rat_slide.lower()
    assert "sentinel-1 sar" in rat_slide.lower()

    driver_slide_30d, _ = ml_persistence.classify_disturbance_driver(
        slope_deg=30.0,
        rainfall_7d_mm=20.0,
        rainfall_30d_mm=305.0,
        thermal_hotspot_detected=None,
    )
    assert driver_slide_30d == "landslide_or_storm_suspected"

    driver_clear, rat_clear = ml_persistence.classify_disturbance_driver(
        slope_deg=18.0,
        rainfall_7d_mm=45.0,
        thermal_hotspot_detected=False,
    )
    assert driver_clear == "clearing_or_logging_suspected"
    assert "field verification" in rat_clear.lower()
    assert "sentinel-1 sar" not in rat_clear.lower()

    # 2. Cross-sensor YoY reprojection: 10m Sentinel-2 current (30x60) vs 30m Landsat historical (10x20)
    raster_root = tmp_path / "cross_sensor_rasters"
    monkeypatch.setenv("RASTER_STORAGE_ROOT", str(raster_root))
    monkeypatch.setattr(
        ml_persistence,
        "_resolve_water_mask_path",
        lambda *, raster=None, water_mask_path=None: None,
    )

    forest = (0.03, 0.05, 0.04, 0.42, 0.14, 0.06)
    cleared = (0.06, 0.09, 0.14, 0.16, 0.28, 0.16)

    curr_stack = np.zeros((7, 30, 60), dtype=np.float32)
    for b_idx, val in enumerate(forest):
        curr_stack[b_idx, :, :] = val
    curr_stack[6, :, :] = 4.0  # Sentinel-2 SCL vegetation
    for b_idx, val in enumerate(cleared):
        curr_stack[b_idx, 6:18, 15:27] = val  # 12x12 = 144 S2 pixels inside Angat

    hist_stack = np.zeros((7, 10, 20), dtype=np.float32)
    for b_idx, val in enumerate(forest):
        hist_stack[b_idx, :, :] = val
    hist_stack[6, :, :] = 0.0  # Landsat QA_PIXEL clear
    # Mark one Landsat pixel cloudy in corner outside clearing to check QA nearest reprojection
    hist_stack[6, 0, 0] = float(1 << 3)

    curr_transform = Affine.translation(121.140, 14.940) @ Affine.scale(0.0001, -0.0001)
    hist_transform = Affine.translation(121.140, 14.940) @ Affine.scale(0.0003, -0.0003)

    tag = uuid4().hex[:8]
    curr_path = raster_root / f"angat_sentinel-2_2025-07-01_2025-07-20_{tag}.tif"
    hist_path = raster_root / f"angat_landsat_2024-07-01_2024-07-20_{tag}.tif"
    _write_geotiff(curr_path, curr_stack, curr_transform)
    _write_geotiff(hist_path, hist_stack, hist_transform)

    with rasterio.open(curr_path) as ref_ds:
        aligned_hist, aligned_qa = ml_persistence._read_historical_stack_and_qa(
            str(hist_path),
            "landsat",
            reference_raster=ref_ds,
        )
    assert aligned_hist is not None
    assert aligned_hist.shape == (6, 30, 60)
    assert aligned_qa is not None
    assert aligned_qa.shape == (30, 60)
    assert bool(aligned_qa[0, 0]) is True
    assert bool(aligned_qa[15, 20]) is False

    supplied_signals = {
        "watershed_precipitation": {"rainfall_7d_mm": 135.0, "rainfall_30d_mm": 350.0},
        "candidates": [
            {
                "elevation_m": 340.0,
                "slope_deg": 33.5,
                "rainfall_7d_mm": 135.0,
                "rainfall_30d_mm": 350.0,
                "thermal_hotspot_detected": False,
                "embedding_drift_score": 0.45,
                "sar_delta_vh_db": -2.1,
                "sar_disturbance_flag": True,
            }
        ],
    }

    db, eng = _open_isolated_sqlite_session(tmp_path)
    created_scene_ids: list[int] = []
    try:
        scene = ml_persistence.persist_downloaded_scene(
            db,
            raster_path=str(curr_path),
            capture_date=datetime(2025, 7, 20, 9, 0, 0),
            source="sentinel-2",
            cloud_cover_pct=50.0,
            historical_raster_path=str(hist_path),
            historical_source="landsat",
            min_pixel_area=20,
            correlate_alerts=False,
            compound_signals=supplied_signals,
        )
        created_scene_ids.append(scene.id)
        events = db.query(DegradationEvent).filter(DegradationEvent.scene_id == scene.id).all()
        assert len(events) == 1
        snap = events[0].feature_snapshot
        assert isinstance(snap, dict)
        assert snap["likely_driver"] == "landslide_or_storm_suspected"
        assert "triage heuristic" in snap["driver_rationale"].lower()
        assert "sentinel-1 sar" in snap["driver_rationale"].lower()
        assert snap["sar_delta_vh_db"] == pytest.approx(-2.1)

        meta = json.loads(Path(f"{curr_path}.metadata.json").read_text(encoding="utf-8"))
        assert meta["cross_sensor_comparison"] is True
    finally:
        if created_scene_ids:
            ev_ids = [
                row[0]
                for row in db.query(DegradationEvent.id)
                .filter(DegradationEvent.scene_id.in_(created_scene_ids))
                .all()
            ]
            if ev_ids:
                db.query(Alert).filter(Alert.event_id.in_(ev_ids)).delete(synchronize_session=False)
                db.query(DegradationEvent).filter(DegradationEvent.id.in_(ev_ids)).delete(
                    synchronize_session=False
                )
            db.query(NdviScene).filter(NdviScene.id.in_(created_scene_ids)).delete(
                synchronize_session=False
            )
            db.commit()
        db.close()
        eng.dispose()


def test_rule_based_detect_honors_explicit_min_pixel_area_and_scales_default() -> None:
    from detectors.rule_based import detect

    ndvi = np.full((20, 20), 0.75, dtype=np.float32)
    delta = np.zeros((20, 20), dtype=np.float32)
    # 9-pixel clearing (3x3): below 20-px default at 10 m, above explicit min_pixel_area=6, above 3-px default at 30 m
    ndvi[5:8, 5:8] = 0.20
    delta[5:8, 5:8] = -0.55

    assert detect(ndvi, delta_ndvi=delta, pixel_size_m=10.0) == []
    explicit = detect(ndvi, delta_ndvi=delta, min_pixel_area=6, pixel_size_m=10.0)
    assert len(explicit) == 1
    assert explicit[0]["pixel_count"] == 9
    assert explicit[0]["hectares_estimate"] == pytest.approx(0.09)

    landsat_default = detect(ndvi, delta_ndvi=delta, pixel_size_m=30.0)
    assert len(landsat_default) == 1
    assert landsat_default[0]["pixel_count"] == 9
    assert landsat_default[0]["hectares_estimate"] == pytest.approx(0.81)
