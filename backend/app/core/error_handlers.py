"""Convert exceptions into one consistent JSON error envelope.

Every error response has the shape::

    {"error": {"code": "...", "message": "...", "details": ...}}
"""

import logging
import socket
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import AppError, ServiceUnavailableError

logger = logging.getLogger(__name__)

# Raised when the database cannot be reached or has no free connection.
# asyncpg surfaces network failures as built-in exceptions: a refused or dropped
# connection (ConnectionError), a failed DNS lookup (socket.gaierror, e.g. when
# offline) or a connect timeout (TimeoutError).
DATABASE_UNAVAILABLE_ERRORS = (
    ConnectionError,
    socket.gaierror,
    TimeoutError,
    OperationalError,
    InterfaceError,
    PoolTimeoutError,
)


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: Any = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "details": details}},
        headers=headers,
    )


async def _handle_app_error(_: Request, exc: AppError) -> JSONResponse:
    return _error_response(exc.status_code, exc.code, exc.message, exc.details)


async def _handle_http_exception(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = HTTPStatus(exc.status_code).phrase.lower().replace(" ", "_")
    return _error_response(exc.status_code, code, str(exc.detail), headers=exc.headers)


async def _handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    # Deliberately omit the submitted input: it may contain a password.
    details = [
        {
            "field": ".".join(str(part) for part in error["loc"]),
            "message": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]
    return _error_response(422, "validation_error", "Request validation failed", details)


async def _handle_database_unavailable(request: Request, exc: Exception) -> JSONResponse:
    # 503 tells clients the failure is temporary and the request can be retried.
    logger.error(
        "Database unavailable on %s %s: %s", request.method, request.url.path, type(exc).__name__
    )
    return _error_response(503, ServiceUnavailableError.code, ServiceUnavailableError.message)


async def _handle_unexpected_error(_: Request, __: Exception) -> JSONResponse:
    # The traceback is logged by RequestContextMiddleware; never expose it to clients.
    return _error_response(500, AppError.code, AppError.message)


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, _handle_app_error)  # type: ignore[arg-type]
    app.add_exception_handler(StarletteHTTPException, _handle_http_exception)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, _handle_validation_error)  # type: ignore[arg-type]
    for error_type in DATABASE_UNAVAILABLE_ERRORS:
        app.add_exception_handler(error_type, _handle_database_unavailable)
    app.add_exception_handler(Exception, _handle_unexpected_error)
