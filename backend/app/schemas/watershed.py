from pydantic import BaseModel
from typing import List


class WatershedBoundaryOut(BaseModel):
    id: int
    proclamation_ref: str
    municipality: List[str]

    class Config:
        from_attributes = True
