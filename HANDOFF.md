# Gemini's Response


# TANAW Handoff

Date: 2026-09-15
Owner context: Delos Santos, Joevan - Backend, AI/ML

## Goal

Continue the TANAW ML workflow using manually reviewed GeoJSON labels and **Option 1**:
query Sentinel-2 features directly from Google Earth Engine at each labeled point. Do not create regional TIFF files unless the point-sampling approach proves insufficient.

## Completed Work

### Earth Engine and imagery

- Fixed `ml/ingestion/gee_auth.py` to read `GEE_SERVICE_ACCOUNT_JSON_PATH`.
- Local credentials are configured in `backend/.env`. Do not print or commit the key.
- Earth Engine service-account initialization was successfully tested.
- Updated Sentinel-2 collection to `COPERNICUS/S2_SR_HARMONIZED` so `SCL` is available.
- Sentinel-2 bands are:
  - `B2`, `B3`, `B4`, `B8`, `B11`, `B12`, `SCL`
- Downloads default to 10 m.
- Large Earth Engine requests are split into a 4x4 tile grid and mosaicked locally.
- Fresh Angat rasters exist locally at:
  - `backend/ml/data/raw/angat_sentinel-2_2024-01-01_2024-12-31.tif`
  - `backend/ml/data/raw/angat_sentinel-2_2025-01-01_2025-12-31.tif`
- Verified Angat rasters are approximately `3049 x 4232`, 7 bands, 10 m resolution, EPSG:32651, with valid SCL values.

### ML

- NDVI and NDVI delta are implemented in `ml/ndvi/compute.py`.
- Rule-based detector is implemented in `ml/detectors/rule_based.py`.
- Random Forest features are implemented in `ml/detectors/random_forest/features.py`.
- Random Forest training utilities are in `ml/detectors/random_forest/train.py`.
- Evaluation utilities are in `ml/detectors/random_forest/evaluate.py`.
- Main orchestration is in `ml/pipeline.py`.
- GFW/Hansen alignment is implemented in `ml/benchmark_gfw.py`.
- GFW labels were generated locally at `ml/data/raw/gfw/angat_gfw_labels.csv` and aligned to the 10 m Angat grid.

### Manual labels

Source file:

```text
ml/data/raw/training/manual_labels.geojson
```

The GeoJSON uses CRS84 longitude/latitude Points and includes:

- `label`: `1` clearing, `0` non-clearing
- `region`
- `dataset`
- `source`
- `notes`
- optional `fid`

The labels cover multiple Philippine areas, including Palawan, Quezon, Ilocos, San Jose, Davao Occidental, Surigao, and Angat.

Important split semantics:

- `dataset=train`: external Philippine samples for model training/validation.
- `dataset=test`: Angat negative samples reserved for target-area false-positive assessment.
- Do not fabricate Angat positive labels.

A grouped derived file exists at:

```text
ml/data/raw/training/manual_labels_grouped.geojson
```

It was generated with `group_manual_labels()` in `ml/datasets/prepare.py`, using:

```text
dataset + region + label + 50 m DBSCAN clustering
```

Previous validation showed:

```text
652 points
547 groups
276 positive training points
275 negative training points
101 Angat test negatives
0 missing clearing_id values
```

The source GeoJSON was subsequently corrected so the Ilocos feature with `fid=181` is `label=1` and `notes=forest clearing`. Therefore regenerate the grouped file before training:

```powershell
Push-Location ml
& ..\\.venv\\Scripts\\python.exe -c "from datasets import write_grouped_manual_labels; write_grouped_manual_labels('data/raw/training/manual_labels.geojson', 'data/raw/training/manual_labels_grouped.geojson', distance_m=50)"
Pop-Location
```

## Option 1: Next Implementation

Build a GEE point-sampling script. It should:

1. Load `manual_labels.geojson` or the regenerated grouped GeoJSON.
2. Split records by the existing `dataset` field.
3. Query Sentinel-2 SR imagery for the labeled regions.
4. Use a consistent initial window, recommended:
   - `2024-01-01` to `2024-12-31`
5. Prefer a cloud-masked annual composite or least-cloudy scene.
6. Sample these bands at each point:
   - `B2`, `B3`, `B4`, `B8`, `B11`, `B12`
   - optionally SCL-derived validity/cloud flag
7. Compute or export:
   - raw bands
   - NDVI
   - NDWI/NDMI if practical
   - `delta_ndvi` only if a comparable historical image is also sampled
8. Preserve these columns in the output:
   - `pixel_id` or stable point ID
   - `clearing_id`
   - `label`
   - `dataset`
   - `region`
   - longitude/latitude
   - image date/window
   - feature columns
9. Write the result to:

```text
ml/data/raw/training/labeled_features.csv
```

Do not use Google Satellite RGB values as model features. Google Satellite is only the visual source used for manual labeling; the model features must come from Sentinel-2 data so training matches production inference.

## Training and Evaluation Plan

Use the grouped IDs to prevent leakage:

- Split only `dataset=train` records.
- Keep every `clearing_id` wholly in either train or validation.
- Stratify by label where possible.
- Do not split individual points randomly without respecting `clearing_id`.
- Keep Angat `dataset=test` records out of training.

Recommended outputs:

```text
ml/data/models/angat_rf.joblib
ml/data/reports/angat_rf_metrics.json
```

Training flow:

```python
from datasets import load_labeled_features
from detectors.random_forest.train import train_random_forest, save_model

features, labels = load_labeled_features("data/raw/training/labeled_features.csv")
model = train_random_forest(features, labels)
save_model(model, "data/models/angat_rf.joblib")
```

The current `load_labeled_features()` only separates the label column. The next agent should extend the preparation/training workflow to preserve metadata and perform grouped splitting before passing feature columns into scikit-learn.

Evaluation must report separately:

1. Held-out external-region validation metrics.
2. Angat negative false-positive rate, since no confirmed Angat positives are available.
3. GFW/Hansen benchmark metrics, kept separate from manually reviewed training labels.

## Option 1 Implementation Status

Option 1 is now implemented in:

```text
ml/ingestion/sample_training_points.py
```

The sampler:

- Reads the grouped manual-label GeoJSON.
- Uses `COPERNICUS/S2_SR_HARMONIZED`.
- Builds a cloud-masked 2024 Sentinel-2 median composite.
- Samples B2, B3, B4, B8, B11, and B12 at 10 m.
- Computes NDVI, NDWI, and NDMI.
- Preserves `label`, `dataset`, `region`, `clearing_id`, coordinates, and source metadata.

Generated feature table:

```text
ml/data/raw/training/labeled_features.csv
```

Sampling result:

```text
652 input points
652 sampled points
0 masked/dropped points
276 positive rows
376 negative rows total
275 negative training rows
101 Angat test negatives
```

The training CLI is:

```text
ml/train_labeled_model.py
```

It uses `StratifiedGroupKFold` and keeps every `clearing_id` in only one split. Generated outputs:

```text
ml/data/models/angat_rf.joblib
ml/data/reports/angat_rf_metrics.json
```

Initial grouped validation results:

```text
validation rows: 111
validation groups: 90
group overlap: 0
accuracy: 0.6577
positive precision: 0.6957
positive recall: 0.5714
positive F1: 0.6275
```

Angat negative-only assessment:

```text
Angat test rows: 101
predicted positive: 22
false-positive rate: 0.2178
```

The training CLI now also writes research evaluation fields to the same JSON report:

- `validation_thresholds` compares the fixed `0.5` threshold with a threshold selected only from the external validation fold.
- `region_held_out` evaluates each external region as a geographic holdout while keeping Angat rows out of fitting.
- `angat_selected_threshold` applies the validation-selected threshold to Angat negatives for descriptive false-positive analysis only.

The current research evaluation selected threshold `0.185` on the external validation fold. Its validation positive F1 was `0.6974`, but its Angat negative-only false-positive rate was `0.9010`; therefore it must not be treated as a production threshold. Region-held-out accuracy ranged from `0.1163` for Ilocos Norte to `0.7973` for Davao Occidental, which reinforces the geographic domain-shift limitation.

This model remains a research baseline, not production-ready. The 21.8% Angat false-positive rate at the original model threshold and the regional variation show that the model is not validated for Angat deforestation detection. Further work should investigate feature/label date alignment and obtain additional Angat-specific evidence before production integration.

## Scientific Caveats

- Training positives come from other Philippine regions, not Angat. This introduces geographic/domain shift.
- Google Satellite label dates are mostly missing or approximate. Record the Sentinel-2 sampling window explicitly.
- The GFW/Hansen raster is an external satellite-derived reference, not field truth.
- Do not claim Angat recall or sensitivity when the Angat test set contains only negatives.
- The defensible thesis statement is that the model was trained on cross-region Philippine clearing samples and tested for false positives on Angat, with Angat-specific positive field validation remaining future work.

## Key Validation Already Passed

- ML smoke suite: `40 passed`.
- `ml/ingestion/fetch_scenes.py`, `ml/ingestion/angat_watershed.py`, backend scene processing, and persistence modules compiled successfully after the 10 m/SCL changes.
- Earth Engine authentication succeeded.
- 10 m Angat current/historical downloads succeeded.

Run tests from the project virtual environment:

```powershell
Push-Location ml
& ..\\.venv\\Scripts\\python.exe -m pytest tests/test_smoke.py -q
Pop-Location
```

## Backend Integration Context

Backend ML persistence is in:

```text
backend/app/services/ml_persistence.py
```

Real scene processing is in:

```text
backend/app/api/routers/scenes.py
```

The backend currently runs the rule-based detector and persists scene/event data. Random Forest training and inference are not yet wired into production processing.

## Do Not Do

- Do not commit `backend/gee-key.json` or any credentials.
- Do not overwrite the original manual labels without preserving a backup.
- Do not upscale the old 30 m rasters and call them 10 m data.
- Do not use Angat negative-only data to train a binary Random Forest.
- Do not use GFW labels as both training labels and an independent benchmark.
- Do not report random point-split accuracy if grouped spatial splitting was not used.
