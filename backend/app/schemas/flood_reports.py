from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class FloodReportOut(BaseModel):
    id: int
    barangay: str
    municipality: str
    report_date: datetime
    flood_depth_ft: Optional[float] = None
    source_url: str

    class Config:
        from_attributes = True
