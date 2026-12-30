"""Alembic environment: runs migrations through the application's async engine."""

import asyncio
from logging.config import fileConfig

from sqlalchemy.engine import Connection

from alembic import context
from app import models  # noqa: F401  (imports every model so Base.metadata is complete)
from app.core.config import get_settings
from app.db.base import Base
from app.db.session import build_engine, prepare_database_url

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# Autogenerate compares this metadata (the models) with the live database schema.
target_metadata = Base.metadata


def get_database_url() -> str:
    """Use an explicitly configured URL if present, otherwise the app's DATABASE_URL."""
    return config.get_main_option("sqlalchemy.url") or (
        get_settings().database_url.get_secret_value()
    )


def run_migrations_offline() -> None:
    """Emit SQL to stdout instead of executing it: ``alembic upgrade head --sql``."""
    url, _ = prepare_database_url(get_database_url())
    context.configure(
        url=url.render_as_string(hide_password=False),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    # Alembic's migration API is synchronous, so it is driven through
    # run_sync on a connection from the async engine.
    connectable = build_engine(get_database_url(), pooled=False)

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
