"""Monitoring-session persistence. Every query is scoped to the owning user."""

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConflictError, NotFoundError
from app.models.monitoring_session import MonitoringSession, SessionStatus


async def start_session(db: AsyncSession, user_id: uuid.UUID) -> MonitoringSession:
    session = MonitoringSession(user_id=user_id)
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return session


async def list_sessions(
    db: AsyncSession, user_id: uuid.UUID, *, limit: int, offset: int
) -> tuple[Sequence[MonitoringSession], int]:
    owned = MonitoringSession.user_id == user_id
    total = await db.scalar(select(func.count()).select_from(MonitoringSession).where(owned))
    result = await db.scalars(
        select(MonitoringSession)
        .where(owned)
        .order_by(MonitoringSession.started_at.desc(), MonitoringSession.id)
        .limit(limit)
        .offset(offset)
    )
    return result.all(), total or 0


async def get_session(
    db: AsyncSession, user_id: uuid.UUID, session_id: uuid.UUID
) -> MonitoringSession:
    session = await db.scalar(
        select(MonitoringSession).where(
            MonitoringSession.id == session_id, MonitoringSession.user_id == user_id
        )
    )
    if session is None:
        # 404 rather than 403: do not confirm that another user's session exists.
        raise NotFoundError("Monitoring session not found")
    return session


async def end_session(
    db: AsyncSession, user_id: uuid.UUID, session_id: uuid.UUID
) -> MonitoringSession:
    session = await get_session(db, user_id, session_id)
    if session.status is not SessionStatus.ACTIVE:
        raise ConflictError("Monitoring session has already ended")
    session.status = SessionStatus.COMPLETED
    session.ended_at = datetime.now(UTC)
    await db.commit()
    await db.refresh(session)
    return session
