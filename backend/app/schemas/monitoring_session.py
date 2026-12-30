import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models.monitoring_session import SessionStatus


class MonitoringSessionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    status: SessionStatus
    started_at: datetime
    ended_at: datetime | None


class MonitoringSessionList(BaseModel):
    items: list[MonitoringSessionRead]
    total: int
    limit: int
    offset: int
