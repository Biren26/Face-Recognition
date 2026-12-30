import logging

from fastapi import APIRouter
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app import __version__
from app.api.deps import DbSession
from app.core.config import get_settings
from app.core.exceptions import ServiceUnavailableError
from app.schemas.common import DatabaseHealthResponse, ErrorResponse, HealthResponse

logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", response_model=HealthResponse, summary="Liveness check")
async def health() -> HealthResponse:
    """Report that the process is running. Does not touch the database."""
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=__version__,
        environment=settings.environment,
    )


@router.get(
    "/db",
    response_model=DatabaseHealthResponse,
    summary="Database readiness check",
    responses={503: {"model": ErrorResponse}},
)
async def database_health(db: DbSession) -> DatabaseHealthResponse:
    """Run ``SELECT 1`` to confirm the database is reachable."""
    try:
        await db.execute(text("SELECT 1"))
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        logger.error("Database health check failed: %s", type(exc).__name__)
        raise ServiceUnavailableError("Database is unavailable") from exc
    return DatabaseHealthResponse(status="ok", database="reachable")
