from fastapi import APIRouter, Response, status

from app.api.deps import CurrentTokenPayload, CurrentUser, DbSession
from app.core.config import get_settings
from app.core.security import create_access_token, generate_csrf_token
from app.models.user import User
from app.schemas.auth import CsrfTokenResponse, LoginRequest, LoginResponse, UserCreate, UserRead
from app.schemas.common import ErrorResponse
from app.services import auth as auth_service

settings = get_settings()

router = APIRouter(prefix="/auth", tags=["auth"])

_UNAUTHENTICATED = {401: {"model": ErrorResponse}}


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=settings.auth_cookie_name,
        value=token,
        max_age=settings.access_token_expire_minutes * 60,
        path="/",
        domain=settings.cookie_domain,
        # HttpOnly hides the token from JavaScript, so XSS cannot steal it.
        httponly=True,
        # Secure restricts the cookie to HTTPS (always on in production).
        secure=settings.secure_cookies,
        samesite=settings.cookie_samesite,
    )


def _clear_session_cookie(response: Response) -> None:
    response.delete_cookie(
        key=settings.auth_cookie_name,
        path="/",
        domain=settings.cookie_domain,
        httponly=True,
        secure=settings.secure_cookies,
        samesite=settings.cookie_samesite,
    )


@router.post(
    "/register",
    response_model=UserRead,
    status_code=status.HTTP_201_CREATED,
    responses={409: {"model": ErrorResponse}},
)
async def register(payload: UserCreate, db: DbSession) -> User:
    """Create an account. Log in afterwards to start a session."""
    return await auth_service.register_user(db, payload)


@router.post("/login", response_model=LoginResponse, responses=_UNAUTHENTICATED)
async def login(payload: LoginRequest, response: Response, db: DbSession) -> LoginResponse:
    """Verify credentials, set the session cookie and return the CSRF token."""
    user = await auth_service.authenticate_user(db, payload.email, payload.password)
    csrf_token = generate_csrf_token()
    _set_session_cookie(response, create_access_token(user.id, csrf_token))
    return LoginResponse(user=UserRead.model_validate(user), csrf_token=csrf_token)


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={**_UNAUTHENTICATED, 403: {"model": ErrorResponse}},
)
async def logout(response: Response, _: CurrentUser) -> None:
    """Clear the session cookie."""
    _clear_session_cookie(response)


@router.get("/me", response_model=UserRead, responses=_UNAUTHENTICATED)
async def read_current_user(user: CurrentUser) -> User:
    return user


@router.get("/csrf", response_model=CsrfTokenResponse, responses=_UNAUTHENTICATED)
async def read_csrf_token(payload: CurrentTokenPayload, _: CurrentUser) -> CsrfTokenResponse:
    """Return the CSRF token of the current session, e.g. after a page reload."""
    return CsrfTokenResponse(csrf_token=payload.csrf_token)
