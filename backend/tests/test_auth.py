import uuid
from collections.abc import Callable
from datetime import timedelta

import pytest
from httpx import AsyncClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.security import create_access_token
from app.models.user import User
from tests.utils import API, CSRF_HEADER, PASSWORD, SESSION_COOKIE, login, register, register_and_login

EMAIL = "driver@example.com"


async def test_register_creates_user_without_exposing_password(client: AsyncClient) -> None:
    response = await client.post(
        f"{API}/auth/register",
        json={"email": "  Driver@Example.COM ", "password": PASSWORD, "full_name": "Test Driver"},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["email"] == EMAIL
    assert body["full_name"] == "Test Driver"
    assert body["is_active"] is True
    assert "password" not in response.text


async def test_register_stores_a_hash_not_the_password(
    client: AsyncClient, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    created = await register(client, EMAIL)

    async with session_factory() as session:
        user = await session.get(User, uuid.UUID(created["id"]))

    assert user is not None
    assert user.hashed_password != PASSWORD
    assert user.hashed_password.startswith("$argon2id$")


async def test_register_rejects_duplicate_email_case_insensitively(client: AsyncClient) -> None:
    await register(client, EMAIL)

    response = await client.post(
        f"{API}/auth/register", json={"email": EMAIL.upper(), "password": PASSWORD}
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


@pytest.mark.parametrize(
    "payload",
    [
        {"email": EMAIL, "password": "short1"},
        {"email": EMAIL, "password": "onlyletters"},
        {"email": EMAIL, "password": "1234567890"},
        {"email": EMAIL, "password": "a1" * 65},
        {"email": "not-an-email", "password": PASSWORD},
    ],
    ids=["too-short", "no-number", "no-letter", "too-long", "bad-email"],
)
async def test_register_validates_input_without_echoing_it(
    client: AsyncClient, payload: dict[str, str]
) -> None:
    response = await client.post(f"{API}/auth/register", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert payload["password"] not in response.text


async def test_login_sets_http_only_cookie_and_returns_csrf_token(client: AsyncClient) -> None:
    await register(client, EMAIL)

    response = await client.post(f"{API}/auth/login", json={"email": EMAIL, "password": PASSWORD})

    assert response.status_code == 200
    body = response.json()
    assert body["user"]["email"] == EMAIL
    assert body["csrf_token"]
    set_cookie = response.headers["set-cookie"].lower()
    assert set_cookie.startswith(f"{SESSION_COOKIE}=")
    assert "httponly" in set_cookie
    assert "samesite=lax" in set_cookie
    # The session token itself must never be readable by JavaScript.
    assert response.cookies[SESSION_COOKIE] not in response.text


@pytest.mark.parametrize(
    ("email", "password"),
    [(EMAIL, "wrong-password-1"), ("nobody@example.com", PASSWORD)],
    ids=["wrong-password", "unknown-email"],
)
async def test_login_failures_are_indistinguishable(
    client: AsyncClient, email: str, password: str
) -> None:
    await register(client, EMAIL)

    response = await client.post(f"{API}/auth/login", json={"email": email, "password": password})

    assert response.status_code == 401
    assert response.json()["error"] == {
        "code": "invalid_credentials",
        "message": "Incorrect email or password",
        "details": None,
    }
    assert "set-cookie" not in response.headers


async def test_me_requires_authentication(client: AsyncClient) -> None:
    response = await client.get(f"{API}/auth/me")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "not_authenticated"


async def test_me_returns_logged_in_user(client: AsyncClient) -> None:
    await register_and_login(client, EMAIL)

    response = await client.get(f"{API}/auth/me")

    assert response.status_code == 200
    assert response.json()["email"] == EMAIL


async def test_csrf_endpoint_returns_token_of_current_session(client: AsyncClient) -> None:
    csrf_header = await register_and_login(client, EMAIL)

    response = await client.get(f"{API}/auth/csrf")

    assert response.status_code == 200
    assert response.json() == {"csrf_token": csrf_header[CSRF_HEADER]}


@pytest.mark.parametrize(
    "token_factory",
    [
        lambda: "not-a-jwt",
        lambda: create_access_token(uuid.uuid4(), "csrf", expires_delta=timedelta(seconds=-1)),
        lambda: create_access_token(uuid.uuid4(), "csrf"),
    ],
    ids=["malformed", "expired", "user-does-not-exist"],
)
async def test_invalid_session_cookie_is_rejected(
    client: AsyncClient, token_factory: Callable[[], str]
) -> None:
    client.cookies.set(SESSION_COOKIE, token_factory())

    response = await client.get(f"{API}/auth/me")

    assert response.status_code == 401


async def test_deactivated_user_loses_access(
    client: AsyncClient, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    await register_and_login(client, EMAIL)
    async with session_factory() as session:
        await session.execute(update(User).where(User.email == EMAIL).values(is_active=False))
        await session.commit()

    me = await client.get(f"{API}/auth/me")
    relogin = await client.post(f"{API}/auth/login", json={"email": EMAIL, "password": PASSWORD})

    assert me.status_code == 401
    assert relogin.status_code == 401


@pytest.mark.parametrize("headers", [{}, {CSRF_HEADER: "wrong-token"}], ids=["missing", "wrong"])
async def test_logout_rejects_missing_or_wrong_csrf_token(
    client: AsyncClient, headers: dict[str, str]
) -> None:
    await register_and_login(client, EMAIL)

    response = await client.post(f"{API}/auth/logout", headers=headers)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "csrf_failed"
    assert (await client.get(f"{API}/auth/me")).status_code == 200


async def test_logout_clears_session(client: AsyncClient) -> None:
    csrf_header = await register_and_login(client, EMAIL)

    response = await client.post(f"{API}/auth/logout", headers=csrf_header)

    assert response.status_code == 204
    assert SESSION_COOKIE not in client.cookies
    assert (await client.get(f"{API}/auth/me")).status_code == 401


async def test_csrf_token_of_one_session_does_not_work_for_another(
    make_client: Callable[[], AsyncClient],
) -> None:
    first, second = make_client(), make_client()
    await register(first, EMAIL)
    first_csrf = await login(first, EMAIL)
    await login(second, EMAIL)

    response = await second.post(f"{API}/auth/logout", headers={CSRF_HEADER: first_csrf})

    assert response.status_code == 403
