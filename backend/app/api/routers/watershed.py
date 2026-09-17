from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.core.deps import get_current_user
from app.models.models import WatershedBoundary, User
from app.schemas.watershed import WatershedBoundaryOut
from geoalchemy2.shape import to_shape

router = APIRouter()

_cache = {"boundary": None}


@router.get("/boundary", response_model=WatershedBoundaryOut)
def get_boundary(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if _cache["boundary"] is None:
        boundary = db.query(WatershedBoundary).first()
        if boundary is None:
            raise HTTPException(status_code=404, detail="Watershed boundary not seeded yet")
        _cache["boundary"] = boundary
    boundary = _cache["boundary"]
    import json
    from shapely.geometry import mapping

    raw_muns = boundary.municipality
    if isinstance(raw_muns, str):
        try:
            raw_muns = json.loads(raw_muns)
        except Exception:
            raw_muns = [raw_muns]

    return WatershedBoundaryOut(
        id=boundary.id,
        geometry=mapping(to_shape(boundary.geometry)),
        proclamation_ref=boundary.proclamation_ref,
        municipality=[
            value.value if hasattr(value, "value") else str(value)
            for value in raw_muns
        ],
    )
