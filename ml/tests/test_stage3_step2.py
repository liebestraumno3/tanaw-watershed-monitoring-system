"""Stage 3 Step 2 ML tests: cloud-blindness usable coverage telemetry helpers."""
from __future__ import annotations

import numpy as np
import pytest

from ingestion import (
    LOW_USABLE_COVERAGE_THRESHOLD_PCT,
    compute_usable_coverage_pct,
)
from ingestion.fetch_scenes import (
    LOW_USABLE_COVERAGE_THRESHOLD_PCT as FETCH_THRESHOLD,
    compute_usable_coverage_pct as fetch_compute_usable_coverage_pct,
)


def test_usable_coverage_constants_and_reexport() -> None:
    assert LOW_USABLE_COVERAGE_THRESHOLD_PCT == 25.0
    assert LOW_USABLE_COVERAGE_THRESHOLD_PCT == FETCH_THRESHOLD
    assert compute_usable_coverage_pct is fetch_compute_usable_coverage_pct


def test_compute_usable_coverage_pct_full_grid_and_region_scoping() -> None:
    usable = np.array(
        [
            [True, False, False, False],
            [True, True, True, False],
            [False, False, False, False],
            [True, True, True, True],
        ],
        dtype=bool,
    )
    # Full grid: 8/16 = 50.0%
    assert compute_usable_coverage_pct(usable) == 50.0

    # Region with 3 pixels where 1 is usable -> 33.33%
    region = np.zeros_like(usable, dtype=bool)
    region[0, 0] = True
    region[0, 1] = True
    region[0, 2] = True
    assert compute_usable_coverage_pct(usable, region_mask=region) == 33.33

    # Region with 0 True pixels falls back to full usable grid
    empty_region = np.zeros_like(usable, dtype=bool)
    assert compute_usable_coverage_pct(usable, region_mask=empty_region) == 50.0

    # All-usable and all-clouded boundaries
    assert compute_usable_coverage_pct(np.ones((2, 2), dtype=bool)) == 100.0
    assert compute_usable_coverage_pct(np.zeros((2, 2), dtype=bool)) == 0.0
    assert compute_usable_coverage_pct(np.empty((0, 0), dtype=bool)) == 0.0

    with pytest.raises(ValueError, match="region_mask shape"):
        compute_usable_coverage_pct(usable, region_mask=np.ones((2, 2), dtype=bool))
