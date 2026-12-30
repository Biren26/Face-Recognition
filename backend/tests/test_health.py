from collections.abc import AsyncIterator

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.error_handlers import register_exception_handlers
from app.core.middleware import RequestContextMiddleware
from app.db.session import get_db
from app.main import app
from tests.utils import API


async def test_health_reports_ok_without_database(client: AsyncClient) -> None:
    response = await client.get(f"{API}/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["environment"] == "test"
    assert response.headers["X-Request-ID"]


async def test_database_health_runs_a_query(client: AsyncClient) -> None:
    response = await client.get(f"{API}/health/db")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "reachable"}


async def test_unknown_route_uses_error_envelope(client: AsyncClient) -> None:
    response = await client.get(f"{API}/does-not-exist")

    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "not_found", "message": "Not Found", "details": None}
    }


async def test_unhandled_exception_returns_generic_500() -> None:
    crashing_app = FastAPI()
    crashing_app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(crashing_app)

    @crashing_app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("database password is hunter2")

    transport = ASGITransport(app=crashing_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as crashing_client:
        response = await crashing_client.get("/boom")

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "hunter2" not in response.text


async def test_database_outage_returns_503(client: AsyncClient) -> None:
    async def unreachable_database() -> AsyncIterator[None]:
        raise ConnectionRefusedError("[Errno 111] Connection refused")
        yield

    app.dependency_overrides[get_db] = unreachable_database

    response = await client.post(
        f"{API}/auth/login", json={"email": "driver@example.com", "password": "any-password-1"}
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"
    assert (await client.get(f"{API}/health")).status_code == 200


async def test_cors_allows_configured_origin_with_credentials(client: AsyncClient) -> None:
    preflight = {"Access-Control-Request-Method": "POST"}

    allowed = await client.options(
        f"{API}/auth/login", headers={"Origin": "http://localhost:3000", **preflight}
    )
    blocked = await client.options(
        f"{API}/auth/login", headers={"Origin": "https://evil.example", **preflight}
    )

    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert allowed.headers["access-control-allow-credentials"] == "true"
    assert "access-control-allow-origin" not in blocked.headers
