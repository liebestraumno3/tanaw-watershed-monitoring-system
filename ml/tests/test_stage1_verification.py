"""Focused Stage 1 verification tests for ML ingestion, calibration, and feature contract."""
from __future__ import annotations

import io
import sys
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

_ML_ROOT = Path(__file__).resolve().parents[1]
if str(_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(_ML_ROOT))

from feature_contract import (  # noqa: E402
    TEMPORAL_V2_FEATURE_COLUMNS,
    _normalize_stack,
    compute_temporal_feature_maps,
    raster_temporal_v2_features,
)
from ingestion import fetch_scenes  # noqa: E402
from ingestion.fetch_scenes import (  # noqa: E402
    BANDS,
    JRC_GLOBAL_SURFACE_WATER_IMAGE,
    SceneQuery,
    _download_image,
    download_composite_scene_with_metadata,
    download_first_scene,
    fetch_jrc_max_extent_mask,
)


class _FakeUrlResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self) -> _FakeUrlResponse:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        return False

    def read(self) -> bytes:
        return self._payload


class _NumericEEImage:
    """Duck-typed Earth Engine Image storing per-band NumPy arrays and validity masks."""

    def __init__(
        self,
        bands: dict[str, np.ndarray],
        *,
        valid_mask: np.ndarray | None = None,
        sink: list[_NumericEEImage] | None = None,
    ) -> None:
        self.bands = {k: np.asarray(v, dtype=np.float64).copy() for k, v in bands.items()}
        first_arr = next(iter(self.bands.values()))
        self.valid_mask = (
            np.ones(first_arr.shape, dtype=bool)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=bool).copy()
        )
        self._sink = sink

    def _clone(
        self,
        bands: dict[str, np.ndarray],
        valid_mask: np.ndarray | None = None,
    ) -> _NumericEEImage:
        return _NumericEEImage(
            bands,
            valid_mask=self.valid_mask if valid_mask is None else valid_mask,
            sink=self._sink,
        )

    def select(self, band_names: str | list[str]) -> _NumericEEImage:
        names = [band_names] if isinstance(band_names, str) else list(band_names)
        return self._clone({name: self.bands[name] for name in names})

    def divide(self, divisor: float) -> _NumericEEImage:
        return self._clone({k: v / float(divisor) for k, v in self.bands.items()})

    def multiply(self, factor: float) -> _NumericEEImage:
        return self._clone({k: v * float(factor) for k, v in self.bands.items()})

    def add(self, offset: float) -> _NumericEEImage:
        return self._clone({k: v + float(offset) for k, v in self.bands.items()})

    def clamp(self, lo: float, hi: float) -> _NumericEEImage:
        return self._clone({k: np.clip(v, lo, hi) for k, v in self.bands.items()})

    def toFloat(self) -> _NumericEEImage:
        return self._clone({k: v.astype(np.float32) for k, v in self.bands.items()})

    def toUint8(self) -> _NumericEEImage:
        return self._clone({k: v.astype(np.uint8) for k, v in self.bands.items()})

    def addBands(self, other: _NumericEEImage) -> _NumericEEImage:
        merged = dict(self.bands)
        merged.update(other.bands)
        return self._clone(merged)

    def rename(self, name: str) -> _NumericEEImage:
        first_val = next(iter(self.bands.values()))
        return self._clone({name: first_val})

    def remap(self, from_vals: list[int], to_vals: list[int], default_val: int) -> _NumericEEImage:
        mapping = dict(zip(from_vals, to_vals))
        arr = next(iter(self.bands.values()))
        out = np.full(arr.shape, default_val, dtype=np.float64)
        for src_v, dst_v in mapping.items():
            out[arr == src_v] = dst_v
        return self._clone({"remapped": out})

    def bitwiseAnd(self, bitmask: int) -> _NumericEEImage:
        arr = next(iter(self.bands.values())).astype(np.int64)
        return self._clone({"bitand": (arr & int(bitmask)).astype(np.float64)})

    def eq(self, value: int | float) -> _NumericEEImage:
        arr = next(iter(self.bands.values()))
        return self._clone({"eq": (arr == value).astype(np.float64)})

    def gt(self, value: int | float) -> _NumericEEImage:
        arr = next(iter(self.bands.values()))
        return self._clone({"gt": (arr > value).astype(np.float64)})

    def updateMask(self, mask_img: _NumericEEImage) -> _NumericEEImage:
        mask_arr = next(iter(mask_img.bands.values())) != 0
        combined_mask = self.valid_mask & mask_arr & mask_img.valid_mask
        return self._clone(self.bands, valid_mask=combined_mask)

    def mask(self) -> _NumericEEImage:
        return self._clone({"mask": self.valid_mask.astype(np.float64)}, valid_mask=self.valid_mask)

    def unmask(self, fill_value: float) -> _NumericEEImage:
        filled = {
            k: np.where(self.valid_mask, v, float(fill_value))
            for k, v in self.bands.items()
        }
        return self._clone(filled, valid_mask=np.ones_like(self.valid_mask, dtype=bool))

    def focalMax(self, radius: float, kernel_type: str, units: str) -> _NumericEEImage:
        return self._clone(self.bands)

    def getDownloadURL(self, params: dict) -> str:
        if self._sink is not None:
            self._sink.append(self)
        return "https://example.test/numeric-scene.tif"


class _NumericEECollection:
    def __init__(self, images: list[_NumericEEImage], *, sink: list[_NumericEEImage]) -> None:
        self._images = list(images)
        self._sink = sink

    def merge(self, other: _NumericEECollection) -> _NumericEECollection:
        return _NumericEECollection([*self._images, *other._images], sink=self._sink)

    def filterBounds(self, bounds) -> _NumericEECollection:
        return self

    def filterDate(self, start: str, end: str) -> _NumericEECollection:
        return self

    def filter(self, condition) -> _NumericEECollection:
        return self

    def sort(self, field: str) -> _NumericEECollection:
        return self

    def size(self):
        count = len(self._images)
        return type("_CountVal", (), {"getInfo": staticmethod(lambda: count)})()

    def first(self) -> _NumericEEImage | None:
        return self._images[0] if self._images else None

    def map(self, fn) -> _NumericEECollection:
        return _NumericEECollection([fn(img) for img in self._images], sink=self._sink)

    def median(self) -> _NumericEEImage:
        band_names = list(self._images[0].bands.keys())
        shape = next(iter(self._images[0].bands.values())).shape
        median_bands: dict[str, np.ndarray] = {}
        any_valid = np.zeros(shape, dtype=bool)
        for img in self._images:
            any_valid |= img.valid_mask
        for name in band_names:
            stacked = np.stack(
                [
                    np.where(img.valid_mask, img.bands[name], np.nan)
                    for img in self._images
                ],
                axis=0,
            )
            med = np.zeros(shape, dtype=np.float64)
            if np.any(any_valid):
                med[any_valid] = np.nanmedian(stacked[:, any_valid], axis=0)
            median_bands[name] = med
        return _NumericEEImage(median_bands, valid_mask=any_valid, sink=self._sink)


class _NumericEE:
    class Geometry:
        @staticmethod
        def Rectangle(bounds):
            return list(bounds)

    class Filter:
        @staticmethod
        def lt(field: str, value: float):
            return (field, value)

    def __init__(
        self,
        collections: dict[str, list[_NumericEEImage]],
        exported_sink: list[_NumericEEImage],
        const_shape: tuple[int, int],
    ) -> None:
        self._collections = collections
        self._sink = exported_sink
        self._const_shape = const_shape

    def Image(self, value: float) -> _NumericEEImage:
        return _NumericEEImage(
            {"constant": np.full(self._const_shape, float(value), dtype=np.float64)},
            sink=self._sink,
        )

    def ImageCollection(self, cid: str) -> _NumericEECollection:
        return _NumericEECollection(self._collections.get(cid, []), sink=self._sink)


def _make_single_scene_geotiff_bytes(
    *,
    width: int = 4,
    height: int = 4,
    west: float = 121.0,
    north: float = 15.0,
    pixel_val: float = 0.5,
) -> bytes:
    buf = io.BytesIO()
    transform = Affine.translation(west, north) @ Affine.scale(0.001, -0.001)
    with rasterio.MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
        ) as dst:
            dst.write(np.full((1, height, width), pixel_val, dtype=np.float32))
        buf.write(mem.read())
    return buf.getvalue()


def test_landsat_c2_and_sentinel2_numerical_calibration_with_duck_typed_ee(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact Landsat C2 (0.0000275*DN - 0.2) and S2 (/10000) calibration on duck-typed EE."""
    monkeypatch.setattr(
        "ingestion.fetch_scenes.urlopen",
        lambda url, timeout=None: _FakeUrlResponse(b"calibrated-tiff"),
    )

    exported: list[_NumericEEImage] = []

    # 1. Landsat single-scene: test negative clamp, linear midpoint, high clamp, and unscaled QA_PIXEL
    ls_dn = np.array([[5000.0, 20000.0], [30000.0, 50000.0]], dtype=np.float64)
    ls_qa = np.array([[21824.0, 21952.0], [21824.0, 22080.0]], dtype=np.float64)
    ls_img = _NumericEEImage(
        {**{b: ls_dn for b in BANDS["landsat"][:6]}, "QA_PIXEL": ls_qa},
        sink=exported,
    )
    ee_ls_single = _NumericEE(
        {"COPERNICUS/S2_SR_HARMONIZED": [], "LANDSAT/LC08/C02/T1_L2": [ls_img], "LANDSAT/LC09/C02/T1_L2": []},
        exported,
        const_shape=(2, 2),
    )

    out_ls_single = download_first_scene(
        SceneQuery("2025-01-01", "2025-01-31", source="sentinel-2"),
        tmp_path / "ls_single.tif",
        ee_module=ee_ls_single,
    )
    assert out_ls_single.read_bytes() == b"calibrated-tiff"
    final_ls = exported[-1]
    assert list(final_ls.bands.keys()) == BANDS["landsat"]
    expected_ls = np.clip(ls_dn * 0.0000275 - 0.2, 0.0, 1.0).astype(np.float32)
    for band_name in BANDS["landsat"][:6]:
        np.testing.assert_allclose(final_ls.bands[band_name], expected_ls, atol=1e-6)
    # QA_PIXEL must never be scaled by 0.0000275
    np.testing.assert_allclose(final_ls.bands["QA_PIXEL"], ls_qa.astype(np.float32), atol=1e-6)

    # include_qa=False omits QA_PIXEL cleanly
    exported.clear()
    download_first_scene(
        SceneQuery("2025-01-01", "2025-01-31", source="landsat"),
        tmp_path / "ls_no_qa.tif",
        include_qa=False,
        ee_module=ee_ls_single,
    )
    assert list(exported[-1].bands.keys()) == BANDS["landsat"][:6]

    # 2. Landsat-8 + Landsat-9 merged composite masks QA_PIXEL cloud bits before median + scaling
    exported.clear()
    l8_img = _NumericEEImage(
        {
            **{b: np.array([[20000.0, 45000.0], [20000.0, 20000.0]]) for b in BANDS["landsat"][:6]},
            "QA_PIXEL": np.array([[0.0, 8.0], [8.0, 0.0]]),  # (0,1) cloud in L8, (1,0) cloud in both
        },
        sink=exported,
    )
    l9_img = _NumericEEImage(
        {
            **{b: np.array([[28000.0, 20000.0], [45000.0, 20000.0]]) for b in BANDS["landsat"][:6]},
            "QA_PIXEL": np.array([[0.0, 0.0], [8.0, 0.0]]),  # (0,1) clear in L9, (1,0) cloud in both
        },
        sink=exported,
    )
    ee_ls_comp = _NumericEE(
        {
            "COPERNICUS/S2_SR_HARMONIZED": [],
            "LANDSAT/LC08/C02/T1_L2": [l8_img],
            "LANDSAT/LC09/C02/T1_L2": [l9_img],
        },
        exported,
        const_shape=(2, 2),
    )
    _, ls_meta = download_composite_scene_with_metadata(
        SceneQuery("2025-01-01", "2025-01-31", source="sentinel-2"),
        tmp_path / "ls_comp.tif",
        ee_module=ee_ls_comp,
    )
    assert ls_meta["selected_source"] == "landsat"
    assert ls_meta["scene_count"] == 2
    assert ls_meta["composite_used"] is True
    assert ls_meta["imagery_mode"] == "landsat_median_composite"

    comp_bands = exported[-1].bands
    # (0,0): median(20000, 28000)=24000 -> 0.46; (0,1): L8 masked -> L9 20000 -> 0.35
    # (1,0): masked in both -> unmasked 0 before scaling -> clamp(0.0*0.0000275 - 0.2) = 0.0
    assert comp_bands["SR_B4"][0, 0] == pytest.approx(24000.0 * 0.0000275 - 0.2, abs=1e-6)
    assert comp_bands["SR_B4"][0, 1] == pytest.approx(20000.0 * 0.0000275 - 0.2, abs=1e-6)
    assert comp_bands["SR_B4"][1, 0] == pytest.approx(0.0, abs=1e-6)
    # Synthetic Landsat QA_PIXEL: 0 where any scene was clear, 1 where all scenes were cloudy
    np.testing.assert_allclose(
        comp_bands["QA_PIXEL"],
        np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        atol=1e-6,
    )

    # 3. Sentinel-2 single-scene and multi-scene composite (/ 10000.0, SCL preserved/synthesized)
    exported.clear()
    s2_dn = np.array([[0.0, 2500.0], [5000.0, 12000.0]], dtype=np.float64)
    s2_scl = np.array([[4.0, 8.0], [4.0, 4.0]], dtype=np.float64)
    s2_img1 = _NumericEEImage(
        {**{b: s2_dn for b in BANDS["sentinel-2"][:6]}, "SCL": s2_scl},
        sink=exported,
    )
    s2_img2 = _NumericEEImage(
        {
            **{b: np.array([[1000.0, 3500.0], [5000.0, 4000.0]]) for b in BANDS["sentinel-2"][:6]},
            "SCL": np.array([[4.0, 9.0], [4.0, 4.0]]),  # (0,1) cloudy in both scenes (SCL 8 and 9)
        },
        sink=exported,
    )
    ee_s2_single = _NumericEE({"COPERNICUS/S2_SR_HARMONIZED": [s2_img1]}, exported, const_shape=(2, 2))
    download_first_scene(
        SceneQuery("2025-01-01", "2025-01-31", source="sentinel-2"),
        tmp_path / "s2_single.tif",
        ee_module=ee_s2_single,
    )
    final_s2_single = exported[-1]
    expected_s2 = np.clip(s2_dn / 10000.0, 0.0, 1.0).astype(np.float32)
    for band_name in BANDS["sentinel-2"][:6]:
        np.testing.assert_allclose(final_s2_single.bands[band_name], expected_s2, atol=1e-6)
    np.testing.assert_allclose(final_s2_single.bands["SCL"], s2_scl.astype(np.float32), atol=1e-6)

    exported.clear()
    ee_s2_comp = _NumericEE({"COPERNICUS/S2_SR_HARMONIZED": [s2_img1, s2_img2]}, exported, const_shape=(2, 2))
    _, s2_meta = download_composite_scene_with_metadata(
        SceneQuery("2025-01-01", "2025-01-31", source="sentinel-2"),
        tmp_path / "s2_comp.tif",
        ee_module=ee_s2_comp,
    )
    assert s2_meta["fallback_used"] is False
    assert s2_meta["imagery_mode"] == "sentinel2_median_composite"
    final_s2_comp = exported[-1].bands
    assert final_s2_comp["B4"][0, 0] == pytest.approx(0.05, abs=1e-6)
    assert final_s2_comp["B4"][1, 1] == pytest.approx(0.80, abs=1e-6)  # median(12000, 4000)/10000 = 0.80
    assert final_s2_comp["B4"][0, 1] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(
        final_s2_comp["SCL"],
        np.array([[4.0, 0.0], [4.0, 4.0]], dtype=np.float32),
        atol=1e-6,
    )


def test_normalize_stack_preserves_scaled_landsat_and_mixed_sensor_features() -> None:
    """Ensure [0, 1] Landsat stacks are never divided by 10000.0 or double-scaled."""
    ls_scaled = np.array(
        [
            [[0.0, 0.05], [0.12, 0.35]],
            [[0.04, 0.09], [0.18, 0.45]],
            [[0.03, 0.14], [0.22, 0.60]],
            [[0.42, 0.16], [0.15, 0.85]],
            [[0.14, 0.28], [0.35, 0.72]],
            [[0.06, 0.16], [0.25, 1.00]],
        ],
        dtype=np.float32,
    )
    ls_with_nan = ls_scaled.copy()
    ls_with_nan[0, 1, 1] = np.nan

    preserved = _normalize_stack(ls_with_nan, source="landsat")
    np.testing.assert_allclose(preserved, ls_with_nan, equal_nan=True)
    # Peak exactly 10.0 still treated as scaled reflectance, whereas 10.01 triggers DN scaling
    glint_boundary = np.full((6, 2, 2), 0.25, dtype=np.float32)
    glint_boundary[0, 0, 0] = 10.0
    np.testing.assert_allclose(_normalize_stack(glint_boundary, source="landsat"), glint_boundary)

    # Raw Landsat DN -> [0, 1] and Sentinel-2 DN -> [0, 1] yield identical v2 features
    ls_dn = ((ls_scaled + 0.2) / 0.0000275).astype(np.float32)
    s2_hist_scaled = np.full((6, 2, 2), 0.10, dtype=np.float32)
    s2_hist_scaled[2] = 0.04
    s2_hist_scaled[3] = 0.44
    s2_hist_scaled[4] = 0.13
    s2_hist_scaled[5] = 0.05
    s2_hist_dn = (s2_hist_scaled * 10000.0).astype(np.float32)

    maps_scaled = compute_temporal_feature_maps(
        ls_scaled,
        s2_hist_scaled,
        source="landsat",
        historical_source="sentinel-2",
    )
    maps_dn = compute_temporal_feature_maps(
        ls_dn,
        s2_hist_dn,
        source="landsat",
        historical_source="sentinel-2",
    )
    for col in TEMPORAL_V2_FEATURE_COLUMNS:
        np.testing.assert_allclose(maps_scaled[col], maps_dn[col], atol=1e-4)

    df_scaled = raster_temporal_v2_features(
        ls_scaled,
        s2_hist_scaled,
        source="landsat",
        historical_source="sentinel-2",
    )
    df_dn = raster_temporal_v2_features(
        ls_dn,
        s2_hist_dn,
        source="landsat",
        historical_source="sentinel-2",
    )
    assert list(df_scaled.columns) == TEMPORAL_V2_FEATURE_COLUMNS
    np.testing.assert_allclose(df_scaled.to_numpy(), df_dn.to_numpy(), atol=1e-4)


def test_download_image_default_timeout_120_retries_and_tiled_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify default timeout=120s, transient error retries/backoff, and tiled mosaicking."""

    class EEException(Exception):
        pass

    sleeps: list[float] = []
    monkeypatch.setattr(fetch_scenes.time, "sleep", lambda s: sleeps.append(s))

    class StubImage:
        def __init__(self, fail_once_transient_ee: bool = False) -> None:
            self.fail_once = fail_once_transient_ee
            self.calls = 0

        def getDownloadURL(self, params: dict) -> str:
            self.calls += 1
            if self.fail_once and self.calls == 1:
                raise EEException("429 Too Many Requests: rate limit exceeded")
            return f"https://example.test/tile-{params['region'][0]:.3f}-{params['region'][1]:.3f}.tif"

    # 1. Default timeout=120.0 forwarded on urlopen, and transient errors back off [1, 2, 4]
    recorded_timeouts: list[float | None] = []
    attempts = {"n": 0}

    def transient_then_ok(url: str, timeout: float | None = None):
        recorded_timeouts.append(timeout)
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise HTTPError(url, 502, "Bad Gateway", {}, None)
        if attempts["n"] == 2:
            raise HTTPException("incomplete read")
        return _FakeUrlResponse(b"ok-after-retries")

    monkeypatch.setattr("ingestion.fetch_scenes.urlopen", transient_then_ok)
    out_single = _download_image(
        StubImage(fail_once_transient_ee=True),
        tmp_path / "default_timeout.tif",
    )
    assert out_single.read_bytes() == b"ok-after-retries"
    assert recorded_timeouts == [120.0, 120.0, 120.0]
    assert sleeps == [1.0, 2.0, 4.0]

    # 2. Non-transient EEException or 400 HTTP error fails immediately without backoff
    sleeps.clear()
    bad_ee_img = type(
        "_BadEEImg",
        (),
        {"getDownloadURL": staticmethod(lambda _p: (_ for _ in ()).throw(EEException("Invalid geometry")))},
    )()
    with pytest.raises(EEException, match="Invalid geometry"):
        _download_image(bad_ee_img, tmp_path / "bad_ee.tif")
    assert sleeps == []

    monkeypatch.setattr(
        "ingestion.fetch_scenes.urlopen",
        lambda url, timeout=None: (_ for _ in ()).throw(HTTPError(url, 400, "Bad Request", {}, None)),
    )
    with pytest.raises(HTTPError):
        _download_image(StubImage(), tmp_path / "bad_400.tif")
    assert sleeps == []

    # 3. Parameter validation
    with pytest.raises(ValueError, match="timeout must be positive"):
        _download_image(StubImage(), tmp_path / "x.tif", timeout=0.0)
    with pytest.raises(ValueError, match="max_retries must be non-negative"):
        _download_image(StubImage(), tmp_path / "x.tif", max_retries=-1)

    # 4. Tiled download (tile_count=2) retries transient tile failure, uses timeout=120, and merges tiles
    sleeps.clear()
    tile_timeouts: list[float | None] = []
    tile_calls: dict[str, int] = {}

    class TiledImage:
        def getDownloadURL(self, params: dict) -> str:
            w, s, e, n = params["region"]
            return f"https://example.test/tile?w={w}&s={s}&e={e}&n={n}"

    def tiled_urlopen(url: str, timeout: float | None = None):
        tile_timeouts.append(timeout)
        tile_calls[url] = tile_calls.get(url, 0) + 1
        if len(tile_calls) == 1 and tile_calls[url] == 1:
            raise URLError("temporary network blip on tile 0")
        query = url.split("?", 1)[1]
        kv = dict(item.split("=", 1) for item in query.split("&"))
        tile_bytes = _make_single_scene_geotiff_bytes(
            west=float(kv["w"]),
            north=float(kv["n"]),
            pixel_val=0.42,
        )
        return _FakeUrlResponse(tile_bytes)

    monkeypatch.setattr("ingestion.fetch_scenes.urlopen", tiled_urlopen)
    mosaic_path = _download_image(
        TiledImage(),
        tmp_path / "tiled_mosaic.tif",
        tile_count=2,
    )
    assert mosaic_path.is_file()
    assert sleeps == [1.0]
    assert tile_timeouts == [120.0] * 5
    with rasterio.open(mosaic_path) as merged:
        assert merged.count == 1
        assert merged.width > 4 and merged.height > 4


def test_fetch_jrc_max_extent_mask_offline_fallback_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify JRC water mask validation, cached fallback when GEE is offline, and failure without cache."""
    with pytest.raises(ValueError, match="tile_count"):
        fetch_jrc_max_extent_mask(tmp_path / "bad.tif", tile_count=0)
    with pytest.raises(ValueError, match="scale_m"):
        fetch_jrc_max_extent_mask(tmp_path / "bad.tif", scale_m=0)
    with pytest.raises(ValueError, match="buffer_m"):
        fetch_jrc_max_extent_mask(tmp_path / "bad.tif", buffer_m=-5.0)

    cached_default = tmp_path / "cached_jrc_default.tif"
    cached_default.write_bytes(b"cached-jrc-bytes")
    monkeypatch.setattr(fetch_scenes, "DEFAULT_JRC_WATER_MASK_PATH", cached_default)

    def _offline_init():
        raise RuntimeError(f"GEE offline for {JRC_GLOBAL_SURFACE_WATER_IMAGE}")

    monkeypatch.setattr(fetch_scenes, "initialize_earth_engine", _offline_init)

    # When buffer_m == 0.0 and default cache exists, copies cache without touching GEE
    copied_path = tmp_path / "copied_jrc.tif"
    assert fetch_jrc_max_extent_mask(copied_path) == copied_path
    assert copied_path.read_bytes() == b"cached-jrc-bytes"

    # When buffer_m > 0.0 and GEE fails offline, falls back to default cache cleanly
    fallback_path = tmp_path / "fallback_jrc.tif"
    assert fetch_jrc_max_extent_mask(fallback_path, buffer_m=30.0) == fallback_path
    assert fallback_path.read_bytes() == b"cached-jrc-bytes"

    # When no cache exists and GEE fails, raises explicitly
    monkeypatch.setattr(fetch_scenes, "DEFAULT_JRC_WATER_MASK_PATH", tmp_path / "missing_cache.tif")
    with pytest.raises(RuntimeError, match="GEE offline"):
        fetch_jrc_max_extent_mask(tmp_path / "uncached_jrc.tif", buffer_m=30.0)
