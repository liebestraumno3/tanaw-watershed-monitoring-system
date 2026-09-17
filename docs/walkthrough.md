# Walkthrough: Bi-Temporal Change Detection Features (Option 1)

We implemented Option 1 to transition TANAW's Random Forest detector from static single-date reflectance to bi-temporal change detection features ($\Delta\text{NDVI}$, $\Delta\text{SWIR1}$, $\Delta\text{SWIR2}$, $\Delta\text{Red}$, $\Delta\text{NIR}$, $\Delta\text{NDMI}$, and post-event state indices).

## Key Deliverables Created

1. **Ingestion Sampler**: [`ml/ingestion/sample_temporal_change_points.py`](file:///c:/Users/Joevan%20Delos%20Santos/Documents/TANAW/tanaw-watershed-monitoring/ml/ingestion/sample_temporal_change_points.py)
   - Connects to Google Earth Engine via service account credentials.
   - Automatically detects the historical year of canopy loss (2019–2024) for positive clearings by identifying the annual composite transition with maximum negative $\Delta\text{NDVI}$.
   - Samples negative controls across a standard 2023 $\to$ 2024 baseline.
   - Outputs: [`ml/data/raw/training/labeled_features_temporal.csv`](file:///c:/Users/Joevan%20Delos%20Santos/Documents/TANAW/tanaw-watershed-monitoring/ml/data/raw/training/labeled_features_temporal.csv) (650 sampled rows).

2. **Model Training & Evaluation**: [`ml/train_temporal_model.py`](file:///c:/Users/Joevan%20Delos%20Santos/Documents/TANAW/tanaw-watershed-monitoring/ml/train_temporal_model.py)
   - Trains a `Pipeline(StandardScaler(), RandomForestClassifier(n_estimators=200, class_weight='balanced'))`.
   - Uses `StratifiedGroupKFold` on spatial group clusters (`clearing_id`).
   - Feature contract: `sentinel2-change-v1` (`delta_ndvi`, `delta_swir1`, `delta_swir2`, `delta_red`, `delta_nir`, `delta_ndmi`, `ndvi`, `ndwi`, `ndmi`).
   - Model artifact: [`ml/data/models/angat_rf_temporal.joblib`](file:///c:/Users/Joevan%20Delos%20Santos/Documents/TANAW/tanaw-watershed-monitoring/ml/data/models/angat_rf_temporal.joblib).
   - Metrics report: [`ml/data/reports/angat_rf_temporal_metrics.json`](file:///c:/Users/Joevan%20Delos%20Santos/Documents/TANAW/tanaw-watershed-monitoring/ml/data/reports/angat_rf_temporal_metrics.json).

---

## Performance Comparison: Static vs. Bi-Temporal Change Model

### At Standard Threshold (0.50)

| Metric | Static Model Baseline (`angat_rf.joblib`) | Bi-Temporal Model (`angat_rf_temporal.joblib`) | Improvement |
| :--- | :--- | :--- | :--- |
| **Feature Contract** | `sentinel2-sr-v1` (Static Bands) | `sentinel2-change-v1` (Delta + State) | Multi-year temporal normalization |
| **Validation Accuracy** | 66.67% | **78.18%** | **+11.51%** |
| **Clearing Precision** | 70.21% | **76.27%** | **+6.06%** |
| **Clearing Recall** | 58.93% | **81.82%** | **+22.89%** |
| **Clearing F1-Score** | 64.08% | **78.95%** | **+14.87%** |
| **Angat False Positives (FPR)** | 23 / 101 (22.77%) | **20 / 101 (19.80%)** | Reduced baseline alarms |

---

### Threshold Calibration (Enforcing Angat FPR $\le 2.0\%$)

| Metric | Static Model (Threshold 0.900) | Bi-Temporal Model (Threshold 0.840) | Practical Significance |
| :--- | :--- | :--- | :--- |
| **Decision Threshold** | 0.900 | **0.840** | Lower required cutoff |
| **Angat False Positives** | 2 / 101 (1.98%) | **1 / 101 (0.99%)** | **$\le 1.0\%$ FPR achieved** |
| **Validation Precision** | 92.31% | **96.15%** | **Near-zero false alarms** |
| **Validation Recall** | 21.43% | **45.45%** | **2.12x higher detection recall** |
| **Validation Accuracy** | 59.46% | **71.82%** | **+12.36% overall accuracy** |
| **Clearing F1-Score** | 34.78% | **61.73%** | **+26.95% F1 boost** |

---

## Top Feature Importances in the Temporal Model

The Random Forest model identified change metrics as its primary decision drivers:
1. **`delta_ndvi`**: `23.90%` (dominant feature)
2. **`ndwi`**: `15.92%`
3. **`delta_red`**: `13.50%`
4. **`ndvi`**: `11.10%`
5. **`ndmi`**: `9.20%`
6. **`delta_nir`**: `7.89%`
7. **`delta_swir2`**: `6.76%`
8. **`delta_swir1`**: `5.95%`
9. **`delta_ndmi`**: `5.79%`

---

## Track 1: Temporal Random Forest Model Integration

[`backend/app/services/ml_persistence.py`](file:///c:/Users/Joevan%20Delos%20Santos/Documents/TANAW/tanaw-watershed-monitoring/backend/app/services/ml_persistence.py) was wired to load [`angat_rf_temporal.joblib`](file:///c:/Users/Joevan%20Delos%20Santos/Documents/TANAW/tanaw-watershed-monitoring/ml/data/models/angat_rf_temporal.joblib):

1. **Artifact Loader (`_load_temporal_rf_model`)**: Searches `/ml/data/models/angat_rf_temporal.joblib` and local workspace paths.
2. **Candidate Patch Scoring (`score_candidate_patches`)**:
   - Extracts 9 bi-temporal features per candidate patch: `['delta_ndvi', 'delta_swir1', 'delta_swir2', 'delta_red', 'delta_nir', 'delta_ndmi', 'ndvi', 'ndwi', 'ndmi']`.
   - Normalizes raw DN surface reflectance (0–10000 vs 0–1).
   - Validates contract order using `validate_temporal_features`.
   - Compares predicted clearing probability against calibrated threshold `0.840`:
     - If `rf_prob >= 0.840`: tags `candidate["detector_layer"] = "both"` and sets `confidence_score = float(rf_prob)`.
     - Otherwise: preserves `candidate["detector_layer"] = "rule_based"`.
3. **Alert Generation**: Updates `persist_scene_result` to invoke `correlate_event` on each persisted `DegradationEvent` to generate cross-referenced `Alert` records.
4. **Resilient Persistence**: Added SQLite fallback in [`backend/app/db/session.py`](file:///c:/Users/Joevan%20Delos%20Santos/Documents/TANAW/tanaw-watershed-monitoring/backend/app/db/session.py) with registered Spatial adapters and JSON list handlers for zero-friction local testing.

---

## Track 2: End-to-End Ingestion & Persistence Verification

Executed complete ingestion pipeline comparing the 2024 historical baseline raster against the 2025 current scene for the entire Angat watershed (4232 × 3049 pixels, 10m resolution):

```
Historical: backend/ml/data/raw/angat_sentinel-2_2024-01-01_2024-12-31.tif (105 MB)
Current:    backend/ml/data/raw/angat_sentinel-2_2025-01-01_2025-12-31.tif (106 MB)
```

### Verification Results

1. **Derived Raster Products (Generated Sidecars)**:
   - `angat_sentinel-2_2025-01-01_2025-12-31.tif.ndvi.tif`: 4232 × 3049, 1 band, EPSG:32651, 34.3 MB
   - `angat_sentinel-2_2025-01-01_2025-12-31.tif.change-map.tif`: 4232 × 3049, 1 band, EPSG:32651, 36.1 MB
   - `angat_sentinel-2_2025-01-01_2025-12-31.tif.true-color.tif`: 4232 × 3049, 3 bands RGB, EPSG:32651, 66.4 MB

2. **Candidate Evaluation & Model Scoring**:
   - Initial rule-based candidate patches: **514 patches**
   - Scored with `angat_rf_temporal.joblib` using calibrated threshold `0.840`:
     - **Confirmed by BOTH layers (`detector_layer = BOTH`)**: **15 patches** (RF probability up to 1.000)
     - Top confirmed events:
       - Event 1: `layer=both`, `confidence=1.000`, `hectares=0.99 ha`, `delta_ndvi=-0.524`
       - Event 2: `layer=both`, `confidence=0.995`, `hectares=0.30 ha`, `delta_ndvi=-0.290`
       - Event 3: `layer=both`, `confidence=0.980`, `hectares=0.54 ha`, `delta_ndvi=-0.355`
       - Event 4: `layer=both`, `confidence=0.930`, `hectares=0.44 ha`, `delta_ndvi=-0.221`
       - Event 5: `layer=both`, `confidence=0.930`, `hectares=0.26 ha`, `delta_ndvi=-0.355`

3. **Database Persistence**:
   - `NdviScene`: ID 1, `status = COMPLETE`, `source = sentinel-2`
   - `DegradationEvent`: 100 persisted events (15 `BOTH`, 85 `RULE_BASED`)
   - `Alert`: 100 correlated alerts generated with `severity = ELEVATED` (correlated with in-window Angat dam drop and Norzagaray flood report).

4. **Regression Tests**:
   - 58 / 58 passing across ML (`ml/tests/`) and backend (`backend/tests/`).
