"""Helpers shared by the API tests."""

from httpx import AsyncClient

API = "/api/v1"
CSRF_HEADER = "X-CSRF-Token"
SESSION_COOKIE = "drivesafe_session"
PASSWORD = "correct-horse-1"


async def register(client: AsyncClient, email: str, password: str = PASSWORD) -> dict:
    response = await client.post(f"{API}/auth/register", json={"email": email, "password": password})
    assert response.status_code == 201, response.text
    return response.json()


async def login(client: AsyncClient, email: str, password: str = PASSWORD) -> str:
    """Log in (the client stores the session cookie) and return the CSRF token."""
    response = await client.post(f"{API}/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    return response.json()["csrf_token"]


async def register_and_login(client: AsyncClient, email: str) -> dict[str, str]:
    """Create an account, log in and return the CSRF header for unsafe requests."""
    await register(client, email)
    return {CSRF_HEADER: await login(client, email)}
