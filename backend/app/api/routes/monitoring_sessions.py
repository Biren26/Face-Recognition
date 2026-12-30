import uuid
from typing import Annotated

from fastapi import APIRouter, Query, status

from app.api.deps import CurrentUser, DbSession
from app.models.monitoring_session import MonitoringSession
from app.schemas.common import ErrorResponse
from app.schemas.monitoring_session import MonitoringSessionList, MonitoringSessionRead
from app.services import monitoring_sessions as session_service

router = APIRouter(
    prefix="/monitoring-sessions",
    tags=["monitoring-sessions"],
    responses={401: {"model": ErrorResponse}, 403: {"model": ErrorResponse}},
)

_NOT_FOUND = {404: {"model": ErrorResponse}}


@router.post("", response_model=MonitoringSessionRead, status_code=status.HTTP_201_CREATED)
async def start_monitoring_session(user: CurrentUser, db: DbSession) -> MonitoringSession:
    return await session_service.start_session(db, user.id)


@router.get("", response_model=MonitoringSessionList)
async def list_monitoring_sessions(
    user: CurrentUser,
    db: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> MonitoringSessionList:
    """Return the current user's session history, newest first."""
    sessions, total = await session_service.list_sessions(db, user.id, limit=limit, offset=offset)
    return MonitoringSessionList(
        items=[MonitoringSessionRead.model_validate(session) for session in sessions],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{session_id}", response_model=MonitoringSessionRead, responses=_NOT_FOUND)
async def read_monitoring_session(
    session_id: uuid.UUID, user: CurrentUser, db: DbSession
) -> MonitoringSession:
    return await session_service.get_session(db, user.id, session_id)


@router.post(
    "/{session_id}/end",
    response_model=MonitoringSessionRead,
    responses={**_NOT_FOUND, 409: {"model": ErrorResponse}},
)
async def end_monitoring_session(
    session_id: uuid.UUID, user: CurrentUser, db: DbSession
) -> MonitoringSession:
    return await session_service.end_session(db, user.id, session_id)
