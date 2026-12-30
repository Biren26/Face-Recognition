"""Test configuration.

The environment is prepared *before* the application is imported, because the
app reads its settings (and builds its database engine) at import time.
"""

import os
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest
import pytest_asyncio
from dotenv import dotenv_values
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool, StaticPool

from app.core.config import Settings

BACKEND_DIR = Path(__file__).resolve().parents[1]
SQLITE_MEMORY_URL = "sqlite+aiosqlite:///:memory:"


def _resolve_test_database_url() -> str:
    """In-memory SQLite by default; PostgreSQL only when TEST_DATABASE_URL is set."""
    test_url = os.environ.get("TEST_DATABASE_URL")
    if not test_url:
        return SQLITE_MEMORY_URL
    dev_url = os.environ.get("DATABASE_URL") or dotenv_values(BACKEND_DIR / ".env").get(
        "DATABASE_URL"
    )
    if test_url == dev_url:
        raise pytest.UsageError(
            "TEST_DATABASE_URL equals DATABASE_URL. The tests drop every table; "
            "point TEST_DATABASE_URL at a separate throwaway database or Neon branch."
        )
    return test_url


_test_database_url = _resolve_test_database_url()

# Start from defaults: drop any setting inherited from the developer's shell.
for _field_name in Settings.model_fields:
    os.environ.pop(_field_name.upper(), None)
os.environ["ENVIRONMENT"] = "test"  # also makes the app ignore backend/.env
os.environ["DATABASE_URL"] = _test_database_url
os.environ["SECRET_KEY"] = "test-secret-key-never-use-in-production-0123456789"

from app.db.base import Base  # noqa: E402
from app.db.session import get_db, prepare_database_url  # noqa: E402
from app.main import app  # noqa: E402


@pytest_asyncio.fixture
async def db_engine() -> AsyncIterator[AsyncEngine]:
    """A database with a freshly created schema for each test."""
    url, connect_args = prepare_database_url(_test_database_url)
    # StaticPool keeps the single in-memory SQLite connection (and its data) alive.
    pool_class = StaticPool if url.get_backend_name() == "sqlite" else NullPool
    engine = create_async_engine(url, connect_args=connect_args, poolclass=pool_class)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest.fixture
def session_factory(db_engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(db_engine, expire_on_commit=False)


@pytest_asyncio.fixture
async def make_client(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[Callable[[], AsyncClient]]:
    """Factory for HTTP clients. Each client has its own cookie jar (its own "browser")."""

    async def override_get_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    clients: list[AsyncClient] = []

    def _make_client() -> AsyncClient:
        client = AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver")
        clients.append(client)
        return client

    yield _make_client

    for client in clients:
        await client.aclose()
    app.dependency_overrides.clear()


@pytest.fixture
def client(make_client: Callable[[], AsyncClient]) -> AsyncClient:
    return make_client()
