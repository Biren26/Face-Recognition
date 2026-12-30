"""Shared FastAPI dependencies: database session and the authenticated user."""

import secrets
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import APIKeyCookie, APIKeyHeader
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.exceptions import AuthenticationError, CsrfError
from app.core.security import TokenError, TokenPayload, decode_access_token
from app.db.session import get_db
from app.models.user import User
from app.services import auth as auth_service

settings = get_settings()

# Methods that must not change state, so they need no CSRF token (RFC 9110).
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# auto_error=False: missing credentials are reported through our own error envelope.
_session_cookie = APIKeyCookie(
    name=settings.auth_cookie_name,
    auto_error=False,
    description="HTTP-only session cookie set by POST /auth/login.",
)
_csrf_header = APIKeyHeader(
    name=settings.csrf_header_name,
    auto_error=False,
    description="CSRF token returned by POST /auth/login. Required on POST/PUT/PATCH/DELETE.",
)

DbSession = Annotated[AsyncSession, Depends(get_db)]


async def get_token_payload(
    token: Annotated[str | None, Depends(_session_cookie)],
) -> TokenPayload:
    if not token:
        raise AuthenticationError()
    try:
        return decode_access_token(token)
    except TokenError as exc:
        raise AuthenticationError("Session is invalid or has expired") from exc


async def get_current_user(
    request: Request,
    db: DbSession,
    payload: Annotated[TokenPayload, Depends(get_token_payload)],
    csrf_header: Annotated[str | None, Depends(_csrf_header)],
) -> User:
    """Authenticate the request from its session cookie and enforce CSRF protection."""
    if request.method not in SAFE_METHODS:
        # Browsers attach cookies automatically, even to requests forged by
        # another site. Only our own frontend can read the CSRF token and echo
        # it in a header, so a matching header proves the request is genuine.
        if not csrf_header or not secrets.compare_digest(
            csrf_header.encode(), payload.csrf_token.encode()
        ):
            raise CsrfError()

    user = await auth_service.get_user_by_id(db, payload.user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("Session is invalid or has expired")
    return user


CurrentTokenPayload = Annotated[TokenPayload, Depends(get_token_payload)]
CurrentUser = Annotated[User, Depends(get_current_user)]
