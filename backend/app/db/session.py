"""Async engine, session factory and the ``get_db`` FastAPI dependency."""

from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy import URL, make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import get_settings

settings = get_settings()


def prepare_database_url(raw_url: str) -> tuple[URL, dict[str, Any]]:
    """Turn a provider connection string into an async SQLAlchemy URL.

    Neon hands out libpq-style URLs such as
    ``postgresql://user:pass@host/db?sslmode=require&channel_binding=require``.
    asyncpg understands neither ``sslmode`` nor ``channel_binding`` as connection
    arguments, so the driver is switched to asyncpg, ``sslmode`` is passed as
    asyncpg's ``ssl`` argument and ``channel_binding`` is dropped.
    """
    url = make_url(raw_url)
    connect_args: dict[str, Any] = {}

    if url.drivername.split("+")[0] in {"postgres", "postgresql"}:
        query = dict(url.query)
        sslmode = query.pop("sslmode", None)
        query.pop("channel_binding", None)
        if sslmode:
            connect_args["ssl"] = sslmode
        url = url.set(drivername="postgresql+asyncpg", query=query)

    return url, connect_args


def build_engine(raw_url: str, *, pooled: bool = True) -> AsyncEngine:
    """Create an async engine. Use ``pooled=False`` for one-off jobs such as migrations."""
    url, connect_args = prepare_database_url(raw_url)
    options: dict[str, Any] = {"echo": settings.db_echo, "connect_args": connect_args}

    if not pooled:
        options["poolclass"] = NullPool
    elif url.get_backend_name() == "postgresql":
        options.update(
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            # Neon suspends idle computes and closes their connections. Pre-ping
            # tests a pooled connection before use and replaces it if it is dead.
            pool_pre_ping=True,
            pool_recycle=settings.db_pool_recycle_seconds,
        )

    return create_async_engine(url, **options)


engine = build_engine(settings.database_url.get_secret_value())

# expire_on_commit=False keeps loaded attributes usable after commit; otherwise
# reading them would trigger implicit I/O, which async sessions do not allow.
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


async def get_db() -> AsyncIterator[AsyncSession]:
    """Yield one database session per request and always close it afterwards."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
