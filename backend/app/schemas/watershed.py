from pydantic import BaseModel
from typing import Any, List


class WatershedBoundaryOut(BaseModel):
    id: int
    geometry: dict[str, Any]
    proclamation_ref: str
    municipality: List[str]

    class Config:
        from_attributes = True
