# ML Integration Runbook

## Local mock integration

The mock path is disabled by default. Start the backend with
`ENABLE_MOCK_ML=true`, authenticate as a local demo user, then call:

```text
POST /scenes/mock-process
```

The endpoint runs deterministic reflectance arrays through the NDVI and rule
detector pipeline, then persists one `ndvi_scenes` row and its
`degradation_events` rows. It is for development and integration testing only.

## Real Earth Engine ingestion

Configure these values locally or in the deployment secret store. Do not put
credentials in the repository or send them in chat:

```text
GEE_PROJECT=<earth-engine-project-id>
GEE_SERVICE_ACCOUNT_EMAIL=<service-account-email>
GEE_SERVICE_ACCOUNT_JSON_PATH=<path-to-key-file>
```

Then use `query_scenes()` and `download_first_scene()` from
`ml/ingestion/fetch_scenes.py`. Sentinel-2 is queried first; an empty result
automatically retries Landsat 8. The downloaded raster still needs a
georeferencing-aware adapter to provide the band stack, QA mask, scene
geometry, and candidate polygons required by `persist_scene_result()`.

Real labeled features and GFW labels are only needed for Random Forest
training/evaluation and external benchmarking; they are not required for the
database wiring or rule-based integration path.