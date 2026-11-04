"""Independent adversarial stress testing harness for Phase 2 temporal pipeline.

Empirical verification of:
1. High-throughput batching across varying scene dimensions and random seeds.
2. Memory stability and leak resistance over repeated invocations.
3. Strict numerical consistency and determinism across identical scenes.
4. Scale invariance (raw Digital Numbers >= 10.0 vs normalized reflectance [0, 1]).
5. Arbitrary rectangular scene dimensions and varying cloud cover ratios.
6. Robust validation contract boundaries and descriptive exception handling.
"""
from __future__ import annotations

import gc
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

_ML_ROOT = Path(__file__).resolve().parents[1]
if str(_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(_ML_ROOT))

from model_inference import load_rf_model  # noqa: E402
from pipeline import build_mock_scene, process_scene  # noqa: E402

MODEL_PATH = _ML_ROOT / "data" / "models" / "angat_rf_temporal.joblib"


@pytest.fixture(scope="module")
def temporal_model():
    """Load the trained Angat temporal RF model."""
    assert MODEL_PATH.is_file(), f"Model artifact not found at {MODEL_PATH}"
    return load_rf_model(MODEL_PATH)


def test_temporal_pipeline_high_throughput_batch(temporal_model):
    """Feed 50 diverse scenes through process_scene to confirm stability and output contracts."""
    num_scenes = 50
    for seed in range(num_scenes):
        rows = 16 + (seed % 5) * 8  # sizes: 16, 24, 32, 40, 48
        cols = 16 + ((seed * 3) % 5) * 8
        rng = np.random.default_rng(seed)
        shape = (6, rows, cols)

        historical = rng.uniform(0.1, 0.7, size=shape).astype(np.float32)
        current = historical.copy()
        # inject synthetic disturbance
        r_slice = slice(rows // 4, 3 * rows // 4)
        c_slice = slice(cols // 4, 3 * cols // 4)
        current[2, r_slice, c_slice] += 0.25  # Red increase
        current[3, r_slice, c_slice] -= 0.35  # NIR drop

        qa_mask = rng.choice([False, True], size=(rows, cols), p=[0.9, 0.1])

        res = process_scene(
            current,
            qa_mask,
            historical_stack=historical,
            rf_model=temporal_model,
        )

        unmasked_count = int(np.sum(~qa_mask))
        scores = res["rf_scores"]
        assert scores is not None, "rf_scores must be populated when rf_model is provided"
        assert scores.shape == (unmasked_count, 2)
        assert list(scores.columns) == ["rf_probability", "rf_prediction"]

        probs = scores["rf_probability"].to_numpy()
        preds = scores["rf_prediction"].to_numpy()
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
        assert set(np.unique(preds)).issubset({0, 1})
        assert np.isfinite(probs).all()


def test_temporal_pipeline_memory_stability(temporal_model):
    """Profile memory consumption across 100 consecutive scene inferences to check for leaks."""
    gc.collect()
    tracemalloc.start()
    curr, hist, qa = build_mock_scene(42)

    # Warm-up pass
    _ = process_scene(curr, qa, historical_stack=hist, rf_model=temporal_model)
    gc.collect()
    snap_baseline = tracemalloc.take_snapshot()

    # 100 consecutive runs
    for i in range(100):
        _ = process_scene(curr, qa, historical_stack=hist, rf_model=temporal_model)
        if i % 25 == 0:
            gc.collect()

    gc.collect()
    snap_end = tracemalloc.take_snapshot()
    tracemalloc.stop()

    top_stats = snap_end.compare_to(snap_baseline, "lineno")
    total_diff_kb = sum(stat.size_diff for stat in top_stats) / 1024.0

    # Memory drift across 100 iterations must be contained (under 2 MB)
    assert total_diff_kb < 2048, f"Suspected memory leak: {total_diff_kb:.2f} KB growth"


def test_temporal_pipeline_numerical_consistency(temporal_model):
    """Confirm 100% bitwise determinism when inferring identical scenes repeatedly."""
    curr, hist, qa = build_mock_scene(99)

    first_res = process_scene(curr, qa, historical_stack=hist, rf_model=temporal_model)
    first_probs = first_res["rf_scores"]["rf_probability"].to_numpy()
    first_preds = first_res["rf_scores"]["rf_prediction"].to_numpy()

    for trial in range(10):
        repeat_res = process_scene(curr, qa, historical_stack=hist, rf_model=temporal_model)
        repeat_probs = repeat_res["rf_scores"]["rf_probability"].to_numpy()
        repeat_preds = repeat_res["rf_scores"]["rf_prediction"].to_numpy()

        assert np.array_equal(first_probs, repeat_probs), f"Divergent probability in trial {trial}"
        assert np.array_equal(first_preds, repeat_preds), f"Divergent prediction in trial {trial}"


def test_temporal_pipeline_scale_invariance(temporal_model):
    """Verify that raw DN scenes (>10.0) are auto-scaled by 10,000 and match normalized outputs."""
    curr_norm, hist_norm, qa = build_mock_scene(123)
    curr_dn = (curr_norm * 10000.0).astype(np.float32)
    hist_dn = (hist_norm * 10000.0).astype(np.float32)

    res_norm = process_scene(curr_norm, qa, historical_stack=hist_norm, rf_model=temporal_model)
    res_dn = process_scene(curr_dn, qa, historical_stack=hist_dn, rf_model=temporal_model)

    probs_norm = res_norm["rf_scores"]["rf_probability"].to_numpy()
    probs_dn = res_dn["rf_scores"]["rf_probability"].to_numpy()

    assert np.allclose(probs_norm, probs_dn, atol=1e-5), "Scaling divergence between DN and float"


def test_temporal_pipeline_varying_dimensions(temporal_model):
    """Verify inference over non-square and large aspect ratios."""
    test_shapes = [
        (6, 17, 31),
        (6, 64, 16),
        (6, 45, 45),
        (6, 80, 50),
    ]
    for shape in test_shapes:
        rng = np.random.default_rng(7)
        curr = rng.uniform(0.2, 0.8, size=shape).astype(np.float32)
        hist = rng.uniform(0.2, 0.8, size=shape).astype(np.float32)
        qa = np.zeros(shape[1:], dtype=bool)

        res = process_scene(curr, qa, historical_stack=hist, rf_model=temporal_model)
        expected_pixels = shape[1] * shape[2]
        assert res["rf_scores"].shape == (expected_pixels, 2)


def test_temporal_pipeline_cloud_mask_proportions(temporal_model):
    """Verify that masking out 0%, 25%, 50%, 75%, 90% of pixels adjusts score shape exactly."""
    curr, hist, _ = build_mock_scene(42)
    rows, cols = curr.shape[1], curr.shape[2]
    total_pixels = rows * cols

    for mask_ratio in [0.0, 0.25, 0.50, 0.75, 0.90]:
        mask = np.zeros(total_pixels, dtype=bool)
        masked_count = int(total_pixels * mask_ratio)
        mask[:masked_count] = True
        np.random.default_rng(42).shuffle(mask)
        qa = mask.reshape((rows, cols))

        res = process_scene(curr, qa, historical_stack=hist, rf_model=temporal_model)
        expected_unmasked = total_pixels - masked_count
        assert res["rf_scores"].shape == (expected_unmasked, 2)


def test_temporal_pipeline_contract_exceptions(temporal_model):
    """Verify defensive exceptions on invalid inputs."""
    curr, hist, qa = build_mock_scene(42)

    # 1. Shape mismatch between current and historical
    mismatched_hist = np.zeros((6, 32, 33), dtype=np.float32)
    with pytest.raises(ValueError, match="identical shapes"):
        process_scene(curr, qa, historical_stack=mismatched_hist, rf_model=temporal_model)

    # 2. Fewer than 6 bands in scene stack
    fewer_bands = np.zeros((5, 32, 32), dtype=np.float32)
    with pytest.raises(ValueError, match=r"shape \(>=6, rows, cols\)"):
        process_scene(fewer_bands, qa, historical_stack=fewer_bands, rf_model=temporal_model)

    # 3. Missing historical stack with temporal model triggers missing delta columns
    with pytest.raises(ValueError, match="temporal model features missing columns"):
        process_scene(curr, qa, historical_stack=None, rf_model=temporal_model)
