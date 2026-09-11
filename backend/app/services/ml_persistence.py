"""Persist ML scene metadata and detection candidates into the backend schema."""
from __future__ import annotations

from datetime import datetime
from typing import Iterable, Sequence

from geoalchemy2.shape import from_shape
from shapely import wkt
from sqlalchemy.orm import Session

from app.core.enums import DetectorLayer, EventStatus, ProcessingStatus
from app.models.models import DegradationEvent, NdviScene


def _ensure_ml_importable() -> None:
    import sys
    from pathlib import Path

    candidates = [Path("/ml"), Path(__file__).resolve().parents[3] / "ml"]
    for candidate in candidates:
        if (candidate / "pipeline.py").is_file() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
            return


def persist_downloaded_scene(
    db: Session,
    *,
    raster_path: str,
    capture_date: datetime,
    source: str,
    cloud_cover_pct: float,
    historical_raster_path: str | None = None,
    min_pixel_area: int = 20,
    min_confidence: float = 0.6,
    max_candidates: int = 100,
) -> NdviScene:
    """Run the detector on a downloaded six-band raster and persist results.

    The downloader requests bands in the order expected by the ML pipeline:
    blue, green, red, NIR, SWIR1, SWIR2. A historical raster is optional; no
    NDVI delta is invented when it is absent. Raster row/column boxes are
    transformed from the source CRS into WGS84 polygons before persistence.
    """
    import numpy as np
    import rasterio
    from rasterio.warp import transform_bounds, transform_geom
    from shapely.geometry import box, shape, mapping

    _ensure_ml_importable()
    from pipeline import process_scene

    with rasterio.open(raster_path) as raster:
        if raster.count < 6:
            raise ValueError("downloaded raster must contain at least six ML bands")
        scene_stack = raster.read(list(range(1, 7))).astype(np.float32)
        qa_mask = _read_qa_mask(raster, source)
        result = process_scene(
            scene_stack,
            qa_mask,
            historical_stack=_read_historical_stack(historical_raster_path),
            min_pixel_area=min_pixel_area,
        )
        _write_derived_rasters(
            raster,
            raster_path,
            scene_stack,
            result["ndvi"],
            result["delta_ndvi"],
        )
        candidates = [
            candidate
            for candidate in result["candidates"]
            if candidate["confidence_score"] >= min_confidence
        ]
        candidates.sort(
            key=lambda candidate: (
                candidate["confidence_score"],
                candidate["hectares_estimate"],
            ),
            reverse=True,
        )
        candidates = candidates[:max_candidates]
        bounds = transform_bounds(raster.crs, "EPSG:4326", *raster.bounds)
        scene_geometry = box(*bounds).wkt
        candidate_geometries = []
        for candidate in candidates:
            r0, c0, r1, c1 = candidate["bbox_row_col"]
            corners = [
                rasterio.transform.xy(raster.transform, r0, c0, offset="ul"),
                rasterio.transform.xy(raster.transform, r0, c1 + 1, offset="ur"),
                rasterio.transform.xy(raster.transform, r1 + 1, c1 + 1, offset="lr"),
                rasterio.transform.xy(raster.transform, r1 + 1, c0, offset="ll"),
            ]
            polygon = box(
                min(x for x, _ in corners),
                min(y for _, y in corners),
                max(x for x, _ in corners),
                max(y for _, y in corners),
            )
            candidate_geometries.append(
                shape(transform_geom(raster.crs, "EPSG:4326", mapping(polygon))).wkt
            )

    return persist_scene_result(
        db,
        capture_date=capture_date,
        source=source,
        cloud_cover_pct=cloud_cover_pct,
        raster_ref=str(raster_path),
        scene_geometry_wkt=scene_geometry,
        candidates=candidates,
        candidate_geometries_wkt=candidate_geometries,
    )


def _read_qa_mask(raster, source: str):
    import numpy as np

    if raster.count < 7:
        return np.zeros((raster.height, raster.width), dtype=bool)
    qa = raster.read(7)
    if source.lower() == "sentinel-2":
        # SCL classes: no-data, saturated, dark/shadow, cloud shadow,
        # water, unclassified, medium/high cloud, cirrus, and snow/ice.
        return np.isin(qa, [0, 1, 2, 3, 6, 7, 8, 9, 10, 11])
    return (
        ((qa & (1 << 1)) != 0)
        | ((qa & (1 << 2)) != 0)
        | ((qa & (1 << 3)) != 0)
        | ((qa & (1 << 4)) != 0)
        | ((qa & (1 << 5)) != 0)
    )


def _read_historical_stack(raster_path: str | None):
    if raster_path is None:
        return None
    import numpy as np
    import rasterio

    with rasterio.open(raster_path) as raster:
        if raster.count < 6:
            raise ValueError("historical raster must contain at least six ML bands")
        return raster.read(list(range(1, 7))).astype(np.float32)


def persist_mock_scene_result(db: Session, *, seed: int = 42) -> NdviScene:
    """Run the local ML pipeline on synthetic data and persist its events.

    This is deterministic so development can verify database wiring before
    GEE credentials and reviewed labels are available.
    """
    from datetime import datetime, timezone

    from shapely.geometry import box

    from ml.pipeline import build_mock_scene, process_scene

    current, historical, qa_mask = build_mock_scene(seed)
    result = process_scene(
        current,
        qa_mask,
        historical_stack=historical,
        min_pixel_area=6,
    )
    geometries = []
    for candidate in result["candidates"]:
        r0, c0, r1, c1 = candidate["bbox_row_col"]
        geometries.append(box(c0 / 32, r0 / 32, (c1 + 1) / 32, (r1 + 1) / 32).wkt)

    return persist_scene_result(
        db,
        capture_date=datetime.now(timezone.utc).replace(tzinfo=None),
        source="mock",
        cloud_cover_pct=0.0,
        raster_ref=f"mock://scene-{seed}",
        scene_geometry_wkt="POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
        candidates=result["candidates"],
        candidate_geometries_wkt=geometries,
    )


def _write_derived_rasters(raster, raster_path: str, scene_stack, ndvi, delta_ndvi) -> None:
    """Persist frontend-ready single-band and RGB GeoTIFF sidecars."""
    import numpy as np
    import rasterio

    profile = raster.profile.copy()
    profile.update(count=1, dtype="float32", nodata=np.nan, compress="deflate")
    with rasterio.open(f"{raster_path}.ndvi.tif", "w", **profile) as output:
        output.write(np.asarray(ndvi, dtype=np.float32), 1)

    rgb_profile = raster.profile.copy()
    rgb_profile.update(count=3, dtype="float32", nodata=None, compress="deflate")
    with rasterio.open(f"{raster_path}.true-color.tif", "w", **rgb_profile) as output:
        output.write(np.asarray(scene_stack[[2, 1, 0]], dtype=np.float32))

    if delta_ndvi is not None:
        with rasterio.open(f"{raster_path}.change-map.tif", "w", **profile) as output:
            output.write(np.asarray(delta_ndvi, dtype=np.float32), 1)


def persist_scene_result(
    db: Session,
    *,
    capture_date: datetime,
    source: str,
    cloud_cover_pct: float,
    raster_ref: str,
    scene_geometry_wkt: str,
    candidates: Iterable[dict] = (),
    candidate_geometries_wkt: Sequence[str] | None = None,
) -> NdviScene:
    """Persist a processed scene and optional detector results.

    ``raster_ref`` points to object/file storage; NDVI pixels are not stuffed
    into a relational row. Candidate geometries must be supplied by the raster
    georeferencing step because row/column bounding boxes alone are not GIS
    polygons.
    """
    existing = (
        db.query(NdviScene)
        .filter(NdviScene.source == source, NdviScene.raster_ref == raster_ref)
        .first()
    )
    if existing is not None:
        return existing

    candidates_list = list(candidates)
    geometries = list(candidate_geometries_wkt or [])
    if geometries and len(geometries) != len(candidates_list):
        raise ValueError("candidate_geometries_wkt must match candidates length")
    if candidates_list and not geometries:
        raise ValueError("georeferenced candidate polygons are required for events")

    try:
        scene = NdviScene(
            capture_date=capture_date,
            source=source,
            cloud_cover_pct=float(cloud_cover_pct),
            geometry=from_shape(wkt.loads(scene_geometry_wkt), srid=4326),
            raster_ref=raster_ref,
            processing_status=ProcessingStatus.COMPLETE,
        )
        db.add(scene)
        db.flush()

        for candidate, geometry_wkt in zip(candidates_list, geometries):
            db.add(DegradationEvent(
                scene_id=scene.id,
                geometry=from_shape(wkt.loads(geometry_wkt), srid=4326),
                hectares_lost=float(candidate["hectares_estimate"]),
                ndvi_delta=float(candidate["delta_ndvi_mean"]),
                detector_layer=DetectorLayer(candidate.get("detector_layer", "rule_based")),
                confidence_score=float(candidate["confidence_score"]),
                status=EventStatus.NEW,
                reviewed=False,
            ))
        db.commit()
        db.refresh(scene)
        return scene
    except Exception:
        db.rollback()
        raise
