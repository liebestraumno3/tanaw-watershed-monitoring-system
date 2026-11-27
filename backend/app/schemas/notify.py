from pydantic import BaseModel, ConfigDict
from typing import Optional, Literal
from datetime import datetime


class NotifyTestRequest(BaseModel):
    channel: str  # "sms" | "email"


class NotifyTestResponse(BaseModel):
    alert_id: int
    channel: str
    notified_at: datetime
    simulated: bool
    message: str


class NotificationLogIn(BaseModel):
    event_id: int
    channel: Literal["sms", "email", "in_app"]


class NotificationLogOut(BaseModel):
    id: int
    event_id: int
    channel: str
    content: str
    simulated: bool
    sent_at: datetime
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class NotifySimulateResponse(BaseModel):
    id: int
    event_id: int
    channel: str
    simulated: bool
    sent_at: datetime


class NotifyPreviewOut(BaseModel):
    channel: Literal["sms", "email", "in_app"]
    event_id: int
    subject: Optional[str] = None
    body: str
    recipient_preview: str
    simulated: bool = True
