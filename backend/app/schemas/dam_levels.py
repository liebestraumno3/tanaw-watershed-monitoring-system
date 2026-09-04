from pydantic import BaseModel
from datetime import datetime


class DamLevelOut(BaseModel):
    id: int
    dam_name: str
    reading_date: datetime
    level_m: float
    source_url: str

    class Config:
        from_attributes = True
