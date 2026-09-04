from pydantic import BaseModel
from datetime import datetime


class NotifyTestRequest(BaseModel):
    channel: str  # "sms" | "email"


class NotifyTestResponse(BaseModel):
    alert_id: int
    channel: str
    notified_at: datetime
    simulated: bool
    message: str
