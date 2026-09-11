from pydantic import BaseModel
from typing import List


class DataSourceItem(BaseModel):
    name: str
    description: str
    url: str


class AboutOut(BaseModel):
    title: str
    system_description: str
    version: str
    data_sources: List[DataSourceItem]
    lead_agency: str
    academic_partner: str
    provisional_note: str
