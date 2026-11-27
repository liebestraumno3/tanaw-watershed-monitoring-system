from pydantic import BaseModel, ConfigDict
from typing import Any, List


class WatershedBoundaryOut(BaseModel):
    id: int
    geometry: dict[str, Any]
    proclamation_ref: str
    municipality: List[str]

    model_config = ConfigDict(from_attributes=True)
