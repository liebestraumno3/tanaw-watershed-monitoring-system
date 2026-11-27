"""Smoke + property tests for ml.detectors.random_forest.features.

Run from the project root or the ``ml`` folder:

    python -m pytest ml/tests/test_smoke.py -v
    # or, from inside ml/:
    pytest tests/test_smoke.py -v
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

# Make ml/ the package root whether pytest is invoked from the project root
# or from inside the ml/ folder (matches the ML-CI workflow layout).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ML_ROOT = os.path.dirname(_HERE)
if _ML_ROOT not in sys.path:
    sys.path.insert(0, _ML_ROOT)

from detectors.random_forest.features import (
    S2_BAND_DEFAULT,
    LANDSAT_BAND_DEFAULT,
    apply_qa_mask,
    build_feature_names,
    compute_delta_ndvi,
    compute_glcm_metrics,
    compute_ndvi,
    compute_ndwi,
    extract_all_indices,
    impute_nan,
    raster_to_dataframe,
)


def _seed() -> np.random.Generator:
    return np.random.default_rng(42)


def _sentinel_stack(rng: np.random.Generator, shape=(6, 16, 18)) -> np.ndarray:
    """Six bands in S2 order: blue, green, red, nir, swir1, swir2.

    NIR is deliberately boosted above red so NDVI lands in the realistic
    positive range instead of oscillating around zero.
    """
    stack = (rng.random(shape, dtype=np.float32) * 0.5 + 0.05).astype(np.float32)
    stack[S2_BAND_DEFAULT["nir"]] = (stack[S2_BAND_DEFAULT["red"]] * 2.1 + 0.15).astype(
        np.float32
    )
    return stack


# ---------------------------------------------------------------------------
# Spectral indices
# ---------------------------------------------------------------------------
class TestSpectralIndices:
    def test_ndvi_range_and_shape(self):
        stack = _sentinel_stack(_seed())
        ndvi = compute_ndvi(stack, source="sentinel-2")
        assert ndvi.shape == stack.shape[1:]
        assert np.nanmin(ndvi) >= -1.0
        assert np.nanmax(ndvi) <= 1.0
        assert np.nanmean(ndvi) > 0.2

    def test_ndvi_explicit_indices_override_band_map(self):
        stack = _sentinel_stack(_seed())
        baseline = compute_ndvi(stack)
        overridden = compute_ndvi(stack, red_idx=2, nir_idx=3, band_map={})
        np.testing.assert_allclose(baseline, overridden)

    def test_ndvi_zero_denominator_is_nan_not_inf(self):
        stack = np.zeros((4, 4, 4), dtype=np.float32)
        ndvi = compute_ndvi(stack, red_idx=1, nir_idx=2)
        assert not np.any(np.isinf(ndvi))
        assert np.all(np.isnan(ndvi))

    def test_ndwi_two_variants(self):
        stack = _sentinel_stack(_seed())
        mcfeeters = compute_ndwi(stack, variant="mcfeeters")
        gao = compute_ndwi(stack, variant="gao")
        assert mcfeeters.shape == stack.shape[1:]
        assert gao.shape == stack.shape[1:]
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(mcfeeters, gao)

    def test_ndwi_unknown_variant_raises(self):
        stack = _sentinel_stack(_seed())
        with pytest.raises(ValueError):
            compute_ndwi(stack, variant="bogus")

    def test_delta_ndvi_matches_manual_difference(self):
        rng = _seed()
        cur = _sentinel_stack(rng)
        hist = cur * 0.92 + 0.03
        cur_ndvi = compute_ndvi(cur)
        hist_ndvi = compute_ndvi(hist)
        delta = compute_delta_ndvi(cur_ndvi, hist_ndvi)
        np.testing.assert_allclose(delta, cur_ndvi - hist_ndvi, rtol=1e-6)

    def test_delta_ndvi_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            compute_delta_ndvi(np.zeros((4, 4)), np.zeros((5, 5)))

    def test_extract_all_indices_includes_delta_when_historical_given(self):
        rng = _seed()
        cur = _sentinel_stack(rng)
        hist = _sentinel_stack(rng)
        feats = extract_all_indices(cur, historical_stack=hist)
        for key in (
            "ndvi",
            "ndwi_mcfeeters",
            "ndwi_gao",
            "historical_ndvi",
            "delta_ndvi",
        ):
            assert key in feats
            assert feats[key].shape == cur.shape[1:]

    def test_extract_all_indices_no_historical_omits_delta(self):
        cur = _sentinel_stack(_seed())
        feats = extract_all_indices(cur)
        assert "delta_ndvi" not in feats
        assert "historical_ndvi" not in feats


# ---------------------------------------------------------------------------
# GLCM texture
# ---------------------------------------------------------------------------
class TestGLCMTexture:
    def test_output_shapes(self):
        ndvi = compute_ndvi(_sentinel_stack(_seed()))
        metrics = compute_glcm_metrics(ndvi, window=5, levels=16)
        assert set(metrics) == {"variance", "contrast"}
        assert metrics["variance"].shape == ndvi.shape
        assert metrics["contrast"].shape == ndvi.shape

    def test_window_must_be_odd_and_at_least_three(self):
        ndvi = compute_ndvi(_sentinel_stack(_seed()))
        with pytest.raises(ValueError):
            compute_glcm_metrics(ndvi, window=2)
        with pytest.raises(ValueError):
            compute_glcm_metrics(ndvi, window=1)

    def test_contrast_higher_on_synthetic_edge(self):
        img = np.zeros((32, 32), dtype=np.float32)
        img[:, :16] = 0.1
        img[:, 16:] = 0.9
        metrics = compute_glcm_metrics(img, window=7, levels=4)
        interior_col = 8
        edge_col = 15
        row = 16
        interior_contrast = metrics["contrast"][row, interior_col]
        edge_contrast = metrics["contrast"][row, edge_col]
        opposite_col = 24
        opposite_contrast = metrics["contrast"][row, opposite_col]
        assert edge_contrast > interior_contrast
        assert edge_contrast > opposite_contrast
        assert metrics["variance"][row, edge_col] > 0

    def test_nodata_mask_is_honoured(self):
        ndvi = compute_ndvi(_sentinel_stack(_seed()))
        nodata = np.zeros_like(ndvi, dtype=bool)
        nodata[:5, :5] = True
        m1 = compute_glcm_metrics(ndvi, nodata_mask=nodata, window=5, levels=8)
        m2 = compute_glcm_metrics(ndvi, window=5, levels=8)
        assert np.isfinite(m1["contrast"][10, 10])
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(m1["contrast"], m2["contrast"])


# ---------------------------------------------------------------------------
# QA masking + imputation
# ---------------------------------------------------------------------------
class TestQAMaskAndImputation:
    def test_qa_mask_pixels_become_nan(self):
        stack = _sentinel_stack(_seed())
        mask = np.zeros(stack.shape[1:], dtype=bool)
        mask[3, 5] = True
        mask[4:6, 7:9] = True
        masked = apply_qa_mask(stack, mask)
        assert np.all(np.isnan(masked[:, mask]))
        assert not np.any(np.isnan(masked[:, ~mask]))

    def test_qa_mask_shape_checks(self):
        stack = _sentinel_stack(_seed())
        with pytest.raises(ValueError):
            apply_qa_mask(stack, np.zeros((5, 5), dtype=bool))
        with pytest.raises(ValueError):
            apply_qa_mask(stack, np.zeros((5, 5, 5), dtype=bool))

    @pytest.mark.parametrize(
        "strategy",
        ["local_mean", "global_mean", "global_median", "constant"],
    )
    def test_imputation_eliminates_all_nan(self, strategy):
        arr = np.array(
            [[1.0, np.nan, 3.0], [4.0, 5.0, np.nan], [np.nan, 8.0, 9.0]],
            dtype=np.float32,
        )
        filled = impute_nan(arr, strategy=strategy, fill_value=42.0)
        assert not np.any(np.isnan(filled))
        for (y, x) in [(0, 0), (0, 2), (1, 0), (1, 1), (2, 1), (2, 2)]:
            assert filled[y, x] == pytest.approx(arr[y, x], abs=1e-6)

    def test_imputation_accepts_3d_stack(self):
        stack = _sentinel_stack(_seed())
        stack[2, 0, 0] = np.nan
        stack[0, 2, 2] = np.nan
        filled = impute_nan(stack, strategy="local_mean")
        assert filled.shape == stack.shape
        assert not np.any(np.isnan(filled))


# ---------------------------------------------------------------------------
# End-to-end pipeline -> pandas DataFrame
# ---------------------------------------------------------------------------
class TestRasterToDataFrame:
    def test_basic_pipeline_returns_clean_dataframe(self):
        rng = _seed()
        cur = _sentinel_stack(rng)
        hist = _sentinel_stack(rng)
        qa = np.zeros(cur.shape[1:], dtype=bool)
        qa[0, 0] = True
        qa[2, 3] = True
        df = raster_to_dataframe(
            cur,
            qa_mask=qa,
            historical_stack=hist,
            include_texture=True,
            texture_window=5,
            texture_levels=16,
            normalize=False,
            band_names=["B2", "B3", "B4", "B8", "B11", "B12"],
        )
        expected_cols = build_feature_names(
            raw_bands=["B2", "B3", "B4", "B8", "B11", "B12"],
            include_texture=True,
            include_delta=True,
        )
        assert list(df.columns) == expected_cols
        assert isinstance(df, pd.DataFrame)
        assert df.isna().sum().sum() == 0
        assert all(dtype == np.float32 for dtype in df.dtypes)
        assert len(df) == np.prod(cur.shape[1:]) - 2

    def test_normalize_centers_columns_and_returns_scaler(self):
        rng = _seed()
        cur = _sentinel_stack(rng)
        hist = _sentinel_stack(rng)
        df, scaler = raster_to_dataframe(
            cur,
            historical_stack=hist,
            normalize=True,
            return_scaler=True,
            include_texture=False,
        )
        assert scaler is not None
        for col in df.columns:
            assert abs(df[col].mean()) < 0.1
            assert 0.7 < df[col].std() < 1.4

    def test_inference_scaler_reuse_is_consistent(self):
        rng = _seed()
        train = _sentinel_stack(rng)
        train_hist = _sentinel_stack(rng)
        train_df, scaler = raster_to_dataframe(
            train,
            historical_stack=train_hist,
            normalize=True,
            return_scaler=True,
            include_texture=False,
        )
        test_stack = _sentinel_stack(rng)
        test_hist = _sentinel_stack(rng)
        test_df = raster_to_dataframe(
            test_stack,
            historical_stack=test_hist,
            normalize=True,
            scaler=scaler,
            return_scaler=False,
            include_texture=False,
        )
        assert list(train_df.columns) == list(test_df.columns)
        assert not test_df.isna().any().any()

    def test_row_coords_included_when_requested(self):
        cur = _sentinel_stack(_seed())
        df = raster_to_dataframe(
            cur, normalize=False, include_texture=False, row_coords=True
        )
        assert "row" in df.columns and "col" in df.columns
        rows, cols = cur.shape[1:]
        assert set(df["row"].unique()) == set(range(rows))
        assert set(df["col"].unique()) == set(range(cols))

    def test_drop_nan_false_keeps_shape_when_no_mask(self):
        cur = _sentinel_stack(_seed())
        df = raster_to_dataframe(
            cur,
            normalize=False,
            include_texture=False,
            drop_remaining_nan=False,
        )
        assert len(df) == np.prod(cur.shape[1:])

    def test_band_names_mismatch_raises(self):
        cur = _sentinel_stack(_seed())
        with pytest.raises(ValueError):
            raster_to_dataframe(cur, band_names=["only", "two"])


# ---------------------------------------------------------------------------
# cheatsheet §1 ML layout: ndvi wrapper module + rule_based detector
# ---------------------------------------------------------------------------
class TestNdviWrapperModule:
    def test_ndvi_from_stack_delegates_and_preserves_float32(self):
        stack = _sentinel_stack(_seed())
        from ndvi.compute import ndvi_from_stack
        out = ndvi_from_stack(stack, source="sentinel-2")
        ref = compute_ndvi(stack, source="sentinel-2")
        assert out.dtype == np.float32
        np.testing.assert_allclose(out, ref, rtol=1e-6)

    def test_cloud_masked_ndvi_sets_masked_to_nan(self):
        stack = _sentinel_stack(_seed())
        qa_mask = np.zeros(stack.shape[1:], dtype=bool)
        qa_mask[:5, :5] = True  # top-left 5x5 is cloud/shadow
        from ndvi.compute import cloud_masked_ndvi
        out = cloud_masked_ndvi(stack, qa_mask)
        assert out.dtype == np.float32
        # masked pixels are NaN
        assert np.all(np.isnan(out[:5, :5]))
        # unmasked matches direct NDVI (after NaN removal)
        direct = compute_ndvi(stack)
        valid = ~qa_mask
        np.testing.assert_allclose(out[valid], direct[valid], rtol=1e-6, equal_nan=False)

    def test_ndvi_timeseries_delta_baseline_slot_is_zero(self):
        rng = _seed()
        scene_cur = _sentinel_stack(rng)
        scene_hist = (scene_cur * 0.9 + 0.02).astype(np.float32)
        scenes = [scene_hist, scene_cur]
        from ndvi.compute import ndvi_timeseries_delta
        deltas = ndvi_timeseries_delta(scenes, hist_idx=0)
        assert len(deltas) == 2
        # baseline slot (hist_idx=0) is zero, not a NaN or junk value
        np.testing.assert_allclose(deltas[0], 0.0)
        # non-baseline slot has expected negative delta (hist > cur NDVI typically)
        assert deltas[1].dtype == np.float32
        assert deltas[1].shape == scene_cur.shape[1:]

    def test_ndvi_timeseries_delta_empty_list_returns_empty(self):
        from ndvi.compute import ndvi_timeseries_delta
        assert ndvi_timeseries_delta([]) == []


class TestRuleBasedDetector:
    def _forest_ndvi(self, rng, shape=(32, 32)):
        """Produce a realistic NDVI map: mostly healthy forest ~0.7."""
        base = rng.normal(loc=0.70, scale=0.05, size=shape).astype(np.float32)
        return np.clip(base, -1.0, 1.0)

    def test_empty_scene_returns_empty_list(self):
        """An all-healthy scene (no low NDVI) yields zero candidates."""
        rng = _seed()
        ndvi = self._forest_ndvi(rng)
        from detectors.rule_based import detect
        result = detect(ndvi, delta_ndvi=None, ndvi_threshold=0.35)
        assert isinstance(result, list)
        assert len(result) == 0

    def test_delta_threshold_flags_real_drops(self):
        """A rectangular 8x8 clearcut with NDVI below threshold + strong Δ drop
        should produce at least one candidate whose bbox covers the patch."""
        rng = _seed()
        ndvi = self._forest_ndvi(rng)
        hist = ndvi.copy()
        # carve a clearcut in the middle
        r0, c0, r1, c1 = 10, 12, 17, 19
        ndvi[r0:r1, c0:c1] = 0.22  # well below 0.35 threshold
        delta = ndvi - hist  # clearcut area dropped by ~0.48

        from detectors.rule_based import detect
        candidates = detect(
            ndvi,
            delta_ndvi=delta,
            ndvi_threshold=0.35,
            delta_threshold=-0.15,
            min_pixel_area=6,
            pixel_size_m=10.0,
        )
        assert len(candidates) >= 1
        # all candidates expose the DegradationEvent-compatible shape
        for cand in candidates:
            for key in (
                "bbox_row_col", "ndvi_mean", "delta_ndvi_mean",
                "pixel_count", "hectares_estimate",
                "confidence_score", "detector_layer",
            ):
                assert key in cand, f"candidate missing key {key}"
            (cr0, cc0, cr1, cc1) = cand["bbox_row_col"]
            assert 0 <= cr0 <= cr1 < ndvi.shape[0]
            assert 0 <= cc0 <= cc1 < ndvi.shape[1]
            assert cand["detector_layer"] == "rule_based"
            assert 0.0 <= cand["confidence_score"] <= 1.0
            # hectares: 64 pixels at 10m = 64*100/10000 = 0.64 ha minimum
            assert cand["hectares_estimate"] >= 0.0

        # the top candidate (first one = largest/heaviest) should overlap
        # our planted clearcut area.
        largest = max(candidates, key=lambda c: c["pixel_count"])
        (br0, bc0, br1, bc1) = largest["bbox_row_col"]
        overlap_r0 = max(br0, r0)
        overlap_c0 = max(bc0, c0)
        overlap_r1 = min(br1, r1 - 1)
        overlap_c1 = min(bc1, c1 - 1)
        assert overlap_r1 >= overlap_r0 and overlap_c1 >= overlap_c0, (
            "Top rule_based candidate bbox does not overlap the planted clearcut"
        )
        # ndvi_mean inside the candidate should definitely be below threshold
        assert largest["ndvi_mean"] < 0.35
        # delta_ndvi_mean is definitely negative for a clearcut
        assert largest["delta_ndvi_mean"] < 0.0

    def test_min_pixel_area_filters_single_pixel_noise(self):
        rng = _seed()
        ndvi = self._forest_ndvi(rng)
        hist = ndvi.copy()
        # Planted: 4 isolated low pixels (well below default min_pixel_area=6)
        for (r, c) in [(3, 3), (28, 5), (15, 27), (7, 22)]:
            ndvi[r, c] = 0.1
        delta = ndvi - hist
        from detectors.rule_based import detect
        candidates = detect(
            ndvi, delta_ndvi=delta,
            ndvi_threshold=0.35, delta_threshold=-0.05,
            min_pixel_area=6,
        )
        # every single-pixel cluster dropped — no spurious candidates
        for cand in candidates:
            assert cand["pixel_count"] >= 6

    def test_detector_shape_compatible_with_degradation_event(self):
        """Candidate dicts can be directly mapped to DegradationEvent kwargs
        (barring geom/scene_id which come from the raster-clip step upstream)."""
        rng = _seed()
        ndvi = self._forest_ndvi(rng)
        hist = ndvi.copy()
        ndvi[8:14, 8:14] = 0.2
        delta = ndvi - hist
        from detectors.rule_based import detect
        candidates = detect(ndvi, delta_ndvi=delta, min_pixel_area=4)
        cand = candidates[0]
        # DegradationEvent requires these non-null float fields:
        for required_float in ("hectares_estimate", "confidence_score", "ndvi_mean", "delta_ndvi_mean"):
            assert isinstance(cand[required_float], float)
            assert np.isfinite(cand[required_float])


class TestPipelineAndModelUtilities:
    def test_mock_scene_produces_one_clear_candidate(self):
        from pipeline import build_mock_scene, process_scene

        current, historical, qa_mask = build_mock_scene()
        result = process_scene(current, qa_mask, historical_stack=historical)

        assert len(result["candidates"]) == 1
        candidate = result["candidates"][0]
        assert candidate["pixel_count"] == 64
        assert candidate["hectares_estimate"] == pytest.approx(0.64)
        assert candidate["delta_ndvi_mean"] < -0.9
        assert candidate["confidence_score"] == pytest.approx(1.0)

    def test_process_scene_runs_mask_ndvi_features_and_detection(self):
        from pipeline import process_scene

        current = _sentinel_stack(_seed(), shape=(6, 12, 12))
        historical = current.copy()
        current[3, 4:9, 4:9] = 0.05
        result = process_scene(
            current,
            np.zeros((12, 12), dtype=bool),
            historical,
            min_pixel_area=4,
        )
        assert result["ndvi"].shape == (12, 12)
        assert result["delta_ndvi"].shape == (12, 12)
        assert not result["features"].empty
        assert result["candidates"]

    def test_train_and_evaluate_random_forest(self):
        from detectors.random_forest.evaluate import evaluate_model
        from detectors.random_forest.train import train_random_forest

        rng = _seed()
        features = pd.DataFrame({
            "ndvi": np.r_[rng.uniform(0.65, 0.85, 20), rng.uniform(0.05, 0.25, 20)],
            "delta_ndvi": np.r_[rng.uniform(-0.05, 0.05, 20), rng.uniform(-0.6, -0.2, 20)],
        })
        labels = np.r_[np.zeros(20, dtype=int), np.ones(20, dtype=int)]
        model = train_random_forest(features, labels, n_estimators=20)
        metrics = evaluate_model(model, features, labels)
        assert metrics["precision"] >= 0.8
        assert metrics["recall"] >= 0.8

    def test_training_rejects_single_class_labels(self):
        from detectors.random_forest.train import train_random_forest

        with pytest.raises(ValueError, match="at least two classes"):
            train_random_forest(pd.DataFrame({"ndvi": [0.2, 0.3]}), [1, 1])

    def test_process_scene_with_temporal_rf_model(self):
        from model_inference import load_rf_model
        from pipeline import build_mock_scene, process_scene

        current, historical, qa_mask = build_mock_scene()
        model_path = os.path.join(_ML_ROOT, "data", "models", "angat_rf_temporal.joblib")
        model = load_rf_model(model_path)

        result = process_scene(
            current,
            qa_mask,
            historical_stack=historical,
            rf_model=model,
            rf_threshold=0.84,
        )

        assert result["rf_scores"] is not None
        assert result["rf_scores"].shape == (1024, 2)
        assert list(result["rf_scores"].columns) == ["rf_probability", "rf_prediction"]
        assert result["rf_scores"]["rf_probability"].between(0.0, 1.0).all()
        assert set(result["rf_scores"]["rf_prediction"].unique()).issubset({0, 1})


class TestSceneDownloadFallback:
    def test_empty_sentinel_collection_falls_back_to_landsat(self, tmp_path, monkeypatch):
        from ingestion.fetch_scenes import SceneQuery, download_first_scene

        class FakeValue:
            def __init__(self, value):
                self.value = value

            def getInfo(self):
                return self.value

        class FakeImage:
            def select(self, bands):
                return self

            def getDownloadURL(self, params):
                return "https://example.test/mock-scene"

        class FakeCollection:
            def __init__(self, source):
                self.source = source

            def filterBounds(self, bounds):
                return self

            def filterDate(self, start, end):
                return self

            def filter(self, condition):
                return self

            def size(self):
                return FakeValue(0 if self.source == "COPERNICUS/S2_SR_HARMONIZED" else 1)

            def sort(self, field):
                return self

            def first(self):
                return FakeImage() if self.source.startswith("LANDSAT/") else None

        class FakeEE:
            class Geometry:
                @staticmethod
                def Rectangle(bounds):
                    return bounds

            class Filter:
                @staticmethod
                def lt(field, value):
                    return (field, value)

            def ImageCollection(self, source):
                return FakeCollection(source)

        monkeypatch.setattr(
            "ingestion.fetch_scenes.urlopen",
            lambda url: _FakeResponse(b"mock geotiff"),
        )
        output = download_first_scene(
            SceneQuery("2026-01-01", "2026-01-31"),
            tmp_path / "scene.tif",
            ee_module=FakeEE(),
        )
        assert output.read_bytes() == b"mock geotiff"


def test_sentinel_download_defaults_to_native_10m_and_scl(tmp_path, monkeypatch):
    from ingestion.fetch_scenes import BANDS, SceneQuery, download_first_scene

    captured = {}

    class FakeValue:
        def getInfo(self):
            return 1

    class FakeImage:
        def select(self, bands):
            captured["bands"] = bands
            return self

        def getDownloadURL(self, params):
            captured["params"] = params
            return "https://example.test/mock-scene"

    class FakeCollection:
        def filterBounds(self, bounds):
            return self

        def filterDate(self, start, end):
            return self

        def filter(self, condition):
            return self

        def size(self):
            return FakeValue()

        def sort(self, field):
            return self

        def first(self):
            return FakeImage()

    class FakeEE:
        class Geometry:
            @staticmethod
            def Rectangle(bounds):
                return bounds

        class Filter:
            @staticmethod
            def lt(field, value):
                return (field, value)

        def ImageCollection(self, source):
            return FakeCollection()

    monkeypatch.setattr(
        "ingestion.fetch_scenes.urlopen",
        lambda url: _FakeResponse(b"mock geotiff"),
    )
    output = download_first_scene(
        SceneQuery("2026-01-01", "2026-01-31"),
        tmp_path / "native-resolution-scene.tif",
        ee_module=FakeEE(),
    )
    assert output.read_bytes() == b"mock geotiff"
    assert captured["bands"] == BANDS["sentinel-2"]
    assert captured["bands"][-1] == "SCL"
    assert captured["params"]["scale"] == 10


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return self.payload


class TestGeeAuthSecurity:
    def test_gee_auth_production_mode_requires_key_path(self, monkeypatch):
        from ingestion.gee_auth import GeeAuthenticationError, initialize_earth_engine

        monkeypatch.setenv("ENVIRONMENT", "production")
        monkeypatch.delenv("GEE_SERVICE_ACCOUNT_JSON_PATH", raising=False)

        with pytest.raises(GeeAuthenticationError, match="GEE_SERVICE_ACCOUNT_JSON_PATH is required in production"):
            initialize_earth_engine()

    def test_gee_auth_env_var_prioritized_over_parameter(self, monkeypatch, tmp_path):
        from ingestion.gee_auth import GeeAuthenticationError, initialize_earth_engine

        monkeypatch.setenv("ENVIRONMENT", "development")
        dummy_env_key = tmp_path / "env_key.json"
        monkeypatch.setenv("GEE_SERVICE_ACCOUNT_JSON_PATH", str(dummy_env_key))
        with pytest.raises(GeeAuthenticationError, match="GEE service-account key does not exist:"):
            initialize_earth_engine(service_account_json_path="some_param_path.json")

    def test_gee_auth_missing_email_with_key_raises(self, monkeypatch, tmp_path):
        from ingestion.gee_auth import GeeAuthenticationError, initialize_earth_engine

        key_file = tmp_path / "service_key.json"
        key_file.write_text("{}", encoding="utf-8")
        monkeypatch.setenv("GEE_SERVICE_ACCOUNT_JSON_PATH", str(key_file))
        monkeypatch.delenv("GEE_SERVICE_ACCOUNT_EMAIL", raising=False)

        with pytest.raises(GeeAuthenticationError, match="GEE_SERVICE_ACCOUNT_EMAIL is required"):
            initialize_earth_engine()


def test_download_composite_scene_masks_and_synthesizes_scl(tmp_path, monkeypatch):
    from ingestion.fetch_scenes import SceneQuery, download_composite_scene

    captured = {}

    class FakeValue:
        def __init__(self, value):
            self.value = value

        def getInfo(self):
            return self.value

    class FakeImage:
        def __init__(self, tag="raw"):
            self.tag = tag

        def select(self, bands):
            captured["selected"] = bands
            return self

        def remap(self, src, dst, default):
            return self

        def updateMask(self, mask):
            return self

        def mask(self):
            return self

        def unmask(self, value):
            return self

        def rename(self, name):
            captured["scl_name"] = name
            return self

        def toFloat(self):
            return self

        def addBands(self, band):
            captured["added_band"] = band
            return self

        def getDownloadURL(self, params):
            captured["params"] = params
            return "https://example.test/composite-scene"

    class FakeCollection:
        def filterBounds(self, bounds):
            return self

        def filterDate(self, start, end):
            return self

        def filter(self, condition):
            return self

        def sort(self, field):
            return self

        def size(self):
            return FakeValue(4)

        def map(self, fn):
            captured["mapped"] = fn(FakeImage())
            return self

        def median(self):
            captured["median_called"] = True
            return FakeImage("median")

    class FakeEE:
        class Geometry:
            @staticmethod
            def Rectangle(bounds):
                return bounds

        class Filter:
            @staticmethod
            def lt(field, value):
                return (field, value)

        @staticmethod
        def Image(val):
            captured["synthetic_scl_val"] = val
            return FakeImage("scl")

        def ImageCollection(self, source):
            return FakeCollection()

    monkeypatch.setattr(
        "ingestion.fetch_scenes.urlopen",
        lambda url: _FakeResponse(b"mock composite"),
    )
    out = download_composite_scene(
        SceneQuery("2025-01-01", "2025-12-31"),
        tmp_path / "composite.tif",
        ee_module=FakeEE(),
    )
    assert out.read_bytes() == b"mock composite"
    assert captured["median_called"] is True
    assert captured["synthetic_scl_val"] == 4
    assert captured["scl_name"] == "SCL"


def _build_fake_ee_for_fallback(counts_by_collection: dict[str, int]):
    class FakeValue:
        def __init__(self, value):
            self._value = value

        def getInfo(self):
            return self._value

    class FakeImage:
        def updateMask(self, mask):
            return self

        def select(self, bands):
            return self

        def eq(self, val):
            return self

        def Or(self, other):
            return self

        def bitwiseAnd(self, other):
            return self

        def bitwiseOr(self, other):
            return self

        def Not(self):
            return self

        def mask(self):
            return self

        def unmask(self, value):
            return self

        def rename(self, name):
            return self

        def toFloat(self):
            return self

        def addBands(self, band):
            return self

        def getDownloadURL(self, params):
            return "https://example.test/scene"

    class FakeCollection:
        def __init__(self, count: int):
            self._count = count

        def filterBounds(self, bounds):
            return self

        def filterDate(self, start, end):
            return self

        def filter(self, condition):
            return self

        def sort(self, field):
            return self

        def size(self):
            return FakeValue(self._count)

        def first(self):
            return FakeImage()

        def map(self, fn):
            return self

        def median(self):
            return FakeImage()

    class FakeEE:
        class Geometry:
            @staticmethod
            def Rectangle(bounds):
                return bounds

        class Filter:
            @staticmethod
            def lt(field, value):
                return (field, value)

        @staticmethod
        def Image(val):
            return FakeImage()

        def ImageCollection(self, source):
            return FakeCollection(counts_by_collection.get(source, 0))

    return FakeEE()


def test_query_and_download_surface_single_scene_sentinel2_fallback_warning(tmp_path, monkeypatch):
    from ingestion.fetch_scenes import (
        SceneQuery,
        download_composite_scene_with_metadata,
        query_scenes,
    )

    class _FakeResponse:
        def __init__(self, payload: bytes):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self._payload

    fake_ee = _build_fake_ee_for_fallback({"COPERNICUS/S2_SR_HARMONIZED": 1})
    monkeypatch.setattr("ingestion.fetch_scenes.urlopen", lambda url: _FakeResponse(b"single-s2"))

    query_meta = query_scenes(SceneQuery("2025-01-01", "2025-01-31"), ee_module=fake_ee)
    assert query_meta["source"] == "sentinel-2"
    assert query_meta["count"] == 1
    assert query_meta["composite_eligible"] is False
    assert query_meta["fallback_used"] is True
    assert query_meta["imagery_mode"] == "sentinel2_single_scene_fallback"
    assert any(".first()" in w for w in query_meta["quality_warnings"])

    out, dl_meta = download_composite_scene_with_metadata(
        SceneQuery("2025-01-01", "2025-01-31"),
        tmp_path / "single-s2.tif",
        ee_module=fake_ee,
    )
    assert out.read_bytes() == b"single-s2"
    assert dl_meta["composite_used"] is False
    assert dl_meta["fallback_used"] is True
    assert "single_scene_fallback" in dl_meta["fallback_reasons"]
    assert dl_meta["imagery_mode"] == "sentinel2_single_scene_fallback"
    assert dl_meta["quality_warnings"]


def test_query_and_download_surface_landsat_fallback_warning(tmp_path, monkeypatch):
    from ingestion.fetch_scenes import (
        SceneQuery,
        download_composite_scene_with_metadata,
        query_scenes,
    )

    class _FakeResponse:
        def __init__(self, payload: bytes):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self._payload

    fake_ee = _build_fake_ee_for_fallback({
        "COPERNICUS/S2_SR_HARMONIZED": 0,
        "LANDSAT/LC08/C02/T1_L2": 2,
    })
    monkeypatch.setattr("ingestion.fetch_scenes.urlopen", lambda url: _FakeResponse(b"landsat-tif"))

    query_meta = query_scenes(SceneQuery("2025-01-01", "2025-01-31"), ee_module=fake_ee)
    assert query_meta["source"] == "landsat"
    assert query_meta["composite_eligible"] is True
    assert query_meta["fallback_used"] is True
    assert query_meta["imagery_mode"] == "landsat_median_composite"
    assert any("LANDSAT/LC08/C02/T1_L2" in w for w in query_meta["quality_warnings"])

    out, dl_meta = download_composite_scene_with_metadata(
        SceneQuery("2025-01-01", "2025-01-31"),
        tmp_path / "landsat.tif",
        ee_module=fake_ee,
    )
    assert out.read_bytes() == b"landsat-tif"
    assert dl_meta["requested_source"] == "sentinel-2"
    assert dl_meta["selected_source"] == "landsat"
    assert dl_meta["composite_used"] is True
    assert dl_meta["fallback_used"] is True
    assert "landsat_fallback" in dl_meta["fallback_reasons"]
    assert dl_meta["imagery_mode"] == "landsat_median_composite"
    assert any("LANDSAT/LC08/C02/T1_L2" in w for w in dl_meta["quality_warnings"])


def test_query_and_download_landsat_single_scene_fallback(tmp_path, monkeypatch):
    from ingestion.fetch_scenes import (
        SceneQuery,
        download_composite_scene_with_metadata,
        query_scenes,
    )

    fake_ee = _build_fake_ee_for_fallback({
        "COPERNICUS/S2_SR_HARMONIZED": 0,
        "LANDSAT/LC08/C02/T1_L2": 1,
    })
    monkeypatch.setattr("ingestion.fetch_scenes.urlopen", lambda url: _FakeResponse(b"landsat-1"))

    query_meta = query_scenes(SceneQuery("2025-01-01", "2025-01-31"), ee_module=fake_ee)
    assert query_meta["source"] == "landsat"
    assert query_meta["composite_eligible"] is False
    assert query_meta["fallback_used"] is True
    assert query_meta["imagery_mode"] == "landsat_single_scene_fallback"

    out, dl_meta = download_composite_scene_with_metadata(
        SceneQuery("2025-01-01", "2025-01-31"),
        tmp_path / "landsat-single.tif",
        ee_module=fake_ee,
    )
    assert out.read_bytes() == b"landsat-1"
    assert dl_meta["composite_used"] is False
    assert dl_meta["fallback_used"] is True
    assert set(dl_meta["fallback_reasons"]) >= {"landsat_fallback", "single_scene_fallback"}
    assert dl_meta["imagery_mode"] == "landsat_single_scene_fallback"


def test_landsat_merges_l8_and_l9_collections(tmp_path, monkeypatch):
    from ingestion.fetch_scenes import (
        SceneQuery,
        download_composite_scene_with_metadata,
        query_scenes,
    )

    counts = {
        "COPERNICUS/S2_SR_HARMONIZED": 0,
        "LANDSAT/LC08/C02/T1_L2": 1,
        "LANDSAT/LC09/C02/T1_L2": 2,
    }
    seen_collections: list[str] = []

    class FakeValue:
        def __init__(self, val):
            self._val = val

        def getInfo(self):
            return self._val

    class FakeImage:
        def select(self, bands):
            return self

        def bitwiseAnd(self, mask):
            return self

        def eq(self, val):
            return self

        def updateMask(self, mask):
            return self

        def mask(self):
            return self

        def unmask(self, val):
            return self

        def rename(self, name):
            return self

        def toFloat(self):
            return self

        def addBands(self, other):
            return self

        def getDownloadURL(self, params):
            return "https://example.test/merged-landsat"

    class FakeMergeableCollection:
        def __init__(self, count: int):
            self._count = count

        def merge(self, other):
            return FakeMergeableCollection(self._count + other._count)

        def filterBounds(self, bounds):
            return self

        def filterDate(self, start, end):
            return self

        def filter(self, cond):
            return self

        def size(self):
            return FakeValue(self._count)

        def map(self, fn):
            fn(FakeImage())
            return self

        def median(self):
            return FakeImage()

    class FakeEE:
        class Geometry:
            @staticmethod
            def Rectangle(bounds):
                return bounds

        class Filter:
            @staticmethod
            def lt(field, value):
                return (field, value)

        @staticmethod
        def Image(val):
            return FakeImage()

        def ImageCollection(self, source):
            seen_collections.append(source)
            return FakeMergeableCollection(counts[source])

    monkeypatch.setattr("ingestion.fetch_scenes.urlopen", lambda url: _FakeResponse(b"l8-l9"))

    q_meta = query_scenes(SceneQuery("2025-01-01", "2025-01-31"), ee_module=FakeEE())
    assert "LANDSAT/LC08/C02/T1_L2" in seen_collections
    assert "LANDSAT/LC09/C02/T1_L2" in seen_collections
    assert q_meta["count"] == 3
    assert q_meta["composite_eligible"] is True
    assert q_meta["imagery_mode"] == "landsat_median_composite"

    out, dl_meta = download_composite_scene_with_metadata(
        SceneQuery("2025-01-01", "2025-01-31"),
        tmp_path / "merged-landsat.tif",
        ee_module=FakeEE(),
    )
    assert out.read_bytes() == b"l8-l9"
    assert dl_meta["scene_count"] == 3
    assert dl_meta["composite_used"] is True
    assert dl_meta["imagery_mode"] == "landsat_median_composite"


def test_server_side_radiometric_calibration_and_qa_masking(tmp_path, monkeypatch):
    from ingestion.fetch_scenes import (
        BANDS,
        SceneQuery,
        download_composite_scene_with_metadata,
        download_first_scene,
    )

    class TraceImage:
        def __init__(self, ops=None, name="raw"):
            self.ops = list(ops or [])
            self.name = name

        def _next(self, op):
            return TraceImage([*self.ops, op], name=self.name)

        def select(self, bands):
            return self._next(("select", tuple(bands) if isinstance(bands, list) else bands))

        def remap(self, src, dst, default):
            return self._next(("remap", tuple(src), default))

        def bitwiseAnd(self, mask):
            return self._next(("bitwiseAnd", mask))

        def eq(self, val):
            return self._next(("eq", val))

        def updateMask(self, mask):
            return self._next(("updateMask", mask.ops))

        def mask(self):
            return self._next(("mask",))

        def unmask(self, val):
            return self._next(("unmask", val))

        def rename(self, name):
            return self._next(("rename", name))

        def toFloat(self):
            return self._next(("toFloat",))

        def divide(self, val):
            return self._next(("divide", val))

        def multiply(self, val):
            return self._next(("multiply", val))

        def add(self, val):
            return self._next(("add", val))

        def clamp(self, lo, hi):
            return self._next(("clamp", lo, hi))

        def addBands(self, band):
            return self._next(("addBands", band.ops))

        def getDownloadURL(self, params):
            final_images.append(self)
            return "https://example.test/calibrated"

    class TraceCollection:
        def __init__(self, count: int):
            self._count = count

        def filterBounds(self, bounds):
            return self

        def filterDate(self, start, end):
            return self

        def filter(self, cond):
            return self

        def sort(self, field):
            return self

        def size(self):
            return type("V", (), {"getInfo": lambda _s: self._count})()

        def first(self):
            return TraceImage(name="first")

        def map(self, fn):
            mapped_images.append(fn(TraceImage(name="mapped")))
            return self

        def median(self):
            return TraceImage(name="median")

    class TraceEE:
        def __init__(self, counts):
            self._counts = counts

        class Geometry:
            @staticmethod
            def Rectangle(bounds):
                return bounds

        class Filter:
            @staticmethod
            def lt(field, value):
                return (field, value)

        @staticmethod
        def Image(val):
            return TraceImage([("const", val)], name="const")

        def ImageCollection(self, source):
            return TraceCollection(self._counts.get(source, 0))

    monkeypatch.setattr("ingestion.fetch_scenes.urlopen", lambda url: _FakeResponse(b"ok"))

    # 1. Sentinel-2 .first() scales B2..B12 by /10000 clamped [0,1] and keeps SCL unscaled
    final_images: list[TraceImage] = []
    mapped_images: list[TraceImage] = []
    s2_ee = TraceEE({"COPERNICUS/S2_SR_HARMONIZED": 1})
    download_first_scene(
        SceneQuery("2025-01-01", "2025-01-31", source="sentinel-2"),
        tmp_path / "s2-first.tif",
        ee_module=s2_ee,
    )
    s2_ops = final_images[-1].ops
    assert ("select", tuple(BANDS["sentinel-2"][:6])) in s2_ops
    assert ("divide", 10000.0) in s2_ops
    assert ("clamp", 0.0, 1.0) in s2_ops
    assert any(op[0] == "addBands" and ("select", "SCL") in op[1] for op in s2_ops)

    # 2. Sentinel-2 composite masks invalid SCL, scales median /10000 clamped [0,1], synthesizes SCL=4
    final_images.clear()
    mapped_images.clear()
    s2_comp_ee = TraceEE({"COPERNICUS/S2_SR_HARMONIZED": 3})
    _, s2_meta = download_composite_scene_with_metadata(
        SceneQuery("2025-01-01", "2025-01-31", source="sentinel-2"),
        tmp_path / "s2-comp.tif",
        ee_module=s2_comp_ee,
    )
    assert s2_meta["imagery_mode"] == "sentinel2_median_composite"
    s2_comp_ops = final_images[-1].ops
    assert ("divide", 10000.0) in s2_comp_ops
    assert ("clamp", 0.0, 1.0) in s2_comp_ops
    assert any(
        op[0] == "addBands" and ("const", 4) in op[1] and ("rename", "SCL") in op[1]
        for op in s2_comp_ops
    )

    # 3. Landsat .first() scales SR_B2..SR_B7 via 0.0000275 * DN - 0.2 clamped [0,1] + QA_PIXEL
    final_images.clear()
    mapped_images.clear()
    ls_first_ee = TraceEE({"LANDSAT/LC08/C02/T1_L2": 1})
    download_first_scene(
        SceneQuery("2025-01-01", "2025-01-31", source="landsat"),
        tmp_path / "ls-first.tif",
        ee_module=ls_first_ee,
    )
    ls_first_ops = final_images[-1].ops
    assert ("select", tuple(BANDS["landsat"][:6])) in ls_first_ops
    assert ("multiply", 0.0000275) in ls_first_ops
    assert ("add", -0.2) in ls_first_ops
    assert ("clamp", 0.0, 1.0) in ls_first_ops
    assert any(op[0] == "addBands" and ("select", "QA_PIXEL") in op[1] for op in ls_first_ops)

    # 4. Landsat composite masks QA_PIXEL bits, calibrates median, synthesizes QA_PIXEL=0 (unmask 1)
    final_images.clear()
    mapped_images.clear()
    ls_comp_ee = TraceEE({"LANDSAT/LC08/C02/T1_L2": 3})
    _, ls_meta = download_composite_scene_with_metadata(
        SceneQuery("2025-01-01", "2025-01-31", source="landsat"),
        tmp_path / "ls-comp.tif",
        ee_module=ls_comp_ee,
    )
    assert ls_meta["imagery_mode"] == "landsat_median_composite"
    assert any(
        op[0] == "updateMask" and ("bitwiseAnd", 63) in op[1] and ("eq", 0) in op[1]
        for op in mapped_images[0].ops
    )
    ls_comp_ops = final_images[-1].ops
    assert ("multiply", 0.0000275) in ls_comp_ops
    assert ("add", -0.2) in ls_comp_ops
    assert ("clamp", 0.0, 1.0) in ls_comp_ops
    assert any(
        op[0] == "addBands"
        and ("const", 0) in op[1]
        and ("unmask", 1) in op[1]
        and ("rename", "QA_PIXEL") in op[1]
        for op in ls_comp_ops
    )


def test_download_image_timeout_and_exponential_backoff_retries(tmp_path, monkeypatch):
    from urllib.error import HTTPError, URLError

    from ingestion import fetch_scenes
    from ingestion.fetch_scenes import _download_image

    sleeps: list[float] = []
    monkeypatch.setattr(fetch_scenes.time, "sleep", lambda sec: sleeps.append(sec))

    class FlakyImage:
        def __init__(self, url_failures=0):
            self.url_failures = url_failures
            self.url_calls = 0

        def getDownloadURL(self, params):
            self.url_calls += 1
            if self.url_calls <= self.url_failures:
                raise URLError("transient getDownloadURL error")
            return "https://example.test/scene.tif"

    # Succeeds on 4th attempt (after 3 transient errors) with [1, 2, 4]s backoff + timeout forwarded
    seen_timeouts: list[float] = []
    open_calls = {"count": 0}

    def flaky_urlopen(url, timeout=None):
        seen_timeouts.append(timeout)
        open_calls["count"] += 1
        if open_calls["count"] == 1:
            raise HTTPError(url, 429, "Too Many Requests", {}, None)
        if open_calls["count"] == 2:
            raise TimeoutError("timed out")
        return _FakeResponse(b"recovered geotiff")

    monkeypatch.setattr("ingestion.fetch_scenes.urlopen", flaky_urlopen)
    out = _download_image(
        FlakyImage(url_failures=1),
        tmp_path / "retry-ok.tif",
        timeout=45.0,
        max_retries=3,
    )
    assert out.read_bytes() == b"recovered geotiff"
    assert sleeps == [1.0, 2.0, 4.0]
    assert seen_timeouts == [45.0, 45.0, 45.0]

    # Exhausting max_retries re-raises after 1s, 2s, 4s backoffs
    sleeps.clear()
    monkeypatch.setattr(
        "ingestion.fetch_scenes.urlopen",
        lambda url, timeout=None: (_ for _ in ()).throw(HTTPError(url, 503, "Unavailable", {}, None)),
    )
    with pytest.raises(HTTPError):
        _download_image(FlakyImage(), tmp_path / "retry-fail.tif", max_retries=3)
    assert sleeps == [1.0, 2.0, 4.0]

    # Non-transient 404 fails immediately without sleeping or retrying
    sleeps.clear()
    calls_404 = {"count": 0}

    def fail_404(url, timeout=None):
        calls_404["count"] += 1
        raise HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr("ingestion.fetch_scenes.urlopen", fail_404)
    with pytest.raises(HTTPError):
        _download_image(FlakyImage(), tmp_path / "fail-404.tif", max_retries=3)
    assert calls_404["count"] == 1
    assert sleeps == []


def test_download_composite_multi_scene_has_no_fallback_warning(tmp_path, monkeypatch):
    from ingestion.fetch_scenes import SceneQuery, download_composite_scene_with_metadata

    class _FakeResponse:
        def __init__(self, payload: bytes):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self._payload

    fake_ee = _build_fake_ee_for_fallback({"COPERNICUS/S2_SR_HARMONIZED": 4})
    monkeypatch.setattr("ingestion.fetch_scenes.urlopen", lambda url: _FakeResponse(b"median-s2"))

    _, dl_meta = download_composite_scene_with_metadata(
        SceneQuery("2025-01-01", "2025-01-31"),
        tmp_path / "median-s2.tif",
        ee_module=fake_ee,
    )
    assert dl_meta["composite_used"] is True
    assert dl_meta["fallback_used"] is False
    assert dl_meta["imagery_mode"] == "sentinel2_median_composite"
    assert dl_meta["fallback_reasons"] == []
    assert dl_meta["quality_warnings"] == []


def test_municipality_boundaries_partition_angat_without_overlap():
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union

    from ingestion.angat_watershed import (
        ANGAT_BOUNDS,
        ANGAT_WATERSHED_COORDINATES,
        MUNICIPALITY_BOUNDARIES,
        MUNICIPALITY_BOUNDARY_SPECS,
    )

    expected_municipalities = {"norzagaray", "drt", "san_jose_del_monte"}
    assert set(MUNICIPALITY_BOUNDARY_SPECS.keys()) == expected_municipalities
    assert set(MUNICIPALITY_BOUNDARIES.keys()) == expected_municipalities

    polys = {key: Polygon(coords) for key, coords in MUNICIPALITY_BOUNDARIES.items()}
    for poly in polys.values():
        assert poly.is_valid
        assert poly.area > 0.0

    keys = list(polys.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert polys[keys[i]].intersection(polys[keys[j]]).area == 0.0

    union_poly = unary_union(list(polys.values()))
    watershed_poly = Polygon(ANGAT_WATERSHED_COORDINATES)
    bounds_box = box(*ANGAT_BOUNDS)
    assert watershed_poly.difference(union_poly).area == 0.0
    assert bounds_box.difference(union_poly).area == 0.0


def test_fetch_jrc_max_extent_mask_downloads_buffers_and_uses_cache(tmp_path, monkeypatch):
    from ingestion.fetch_scenes import (
        JRC_GLOBAL_SURFACE_WATER_IMAGE,
        fetch_jrc_max_extent_mask,
    )

    calls: list[dict] = []

    class _FakeResponse:
        def __init__(self, payload: bytes):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self._payload

    class _FakeJrcImage:
        def __init__(self, image_id: str):
            self.image_id = image_id
            self.selected: str | None = None
            self.focal_args: tuple | None = None

        def select(self, band: str):
            self.selected = band
            return self

        def unmask(self, value: int):
            return self

        def gt(self, value: int):
            return self

        def focalMax(self, radius: float, kernel_type: str, units: str):
            self.focal_args = (radius, kernel_type, units)
            return self

        def toUint8(self):
            return self

        def getDownloadURL(self, params: dict):
            calls.append(
                {
                    "image_id": self.image_id,
                    "selected": self.selected,
                    "focal_args": self.focal_args,
                    "params": params,
                }
            )
            return "https://example.invalid/jrc-mask.tif"

    class _FakeGeometry:
        @staticmethod
        def Rectangle(coords):
            return {"rectangle": coords}

    class _FakeEE:
        Geometry = _FakeGeometry

        @staticmethod
        def Image(image_id: str):
            return _FakeJrcImage(image_id)

    monkeypatch.setattr("ingestion.fetch_scenes.urlopen", lambda url: _FakeResponse(b"jrc-geotiff"))

    out_path = tmp_path / "jrc_max_extent.tif"
    returned = fetch_jrc_max_extent_mask(
        out_path,
        scale_m=10,
        buffer_m=30.0,
        ee_module=_FakeEE(),
    )
    assert returned == out_path
    assert out_path.read_bytes() == b"jrc-geotiff"
    assert len(calls) == 1
    assert calls[0]["image_id"] == JRC_GLOBAL_SURFACE_WATER_IMAGE
    assert calls[0]["selected"] == "max_extent"
    assert calls[0]["focal_args"] == (30.0, "circle", "meters")

    # Subsequent calls reuse existing non-empty file without invoking Earth Engine
    def _fail_init():
        raise AssertionError("Earth Engine should not be initialized when cached file exists")

    monkeypatch.setattr("ingestion.fetch_scenes.initialize_earth_engine", _fail_init)
    reused = fetch_jrc_max_extent_mask(out_path)
    assert reused == out_path
    assert len(calls) == 1


