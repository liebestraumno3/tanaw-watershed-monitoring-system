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

## Validation Status

- **Automated Tests**: 45 passed in `ml/tests/` (100% pass rate).
- **Original Files Preserved**: All baseline models and feature files remain untouched.
