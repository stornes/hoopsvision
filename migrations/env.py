"""
Alembic migration environment — async configuration.

This env.py is written for SQLAlchemy 2.0 async engines (asyncpg driver).
It supports both offline (SQL generation) and online (direct DB apply) modes.

Usage:
  alembic revision --autogenerate -m "describe change"
  alembic upgrade head
  alembic downgrade -1
"""

from __future__ import annotations

import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy.ext.asyncio import create_async_engine

# Import the shared metadata so Alembic can detect schema changes.
from hoopsvision.db.models import Base

# ---------------------------------------------------------------------------
# Alembic Config object — provides access to alembic.ini values.
# ---------------------------------------------------------------------------
config = context.config

# Set up Python logging from alembic.ini [loggers] section.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# ---------------------------------------------------------------------------
# Target metadata — used for --autogenerate
# ---------------------------------------------------------------------------
target_metadata = Base.metadata

# ---------------------------------------------------------------------------
# Connection URL — prefer DATABASE_URL env var; fall back to alembic.ini
# ---------------------------------------------------------------------------
_DEFAULT_URL = "postgresql+asyncpg://hoopsvision:hoopsvision@localhost:5432/hoopsvision"


def _get_url() -> str:
    return os.environ.get("DATABASE_URL", _DEFAULT_URL)


# ---------------------------------------------------------------------------
# Offline mode — generate SQL without connecting to the database
# ---------------------------------------------------------------------------


def run_migrations_offline() -> None:
    """
    Emit migration SQL to stdout (or a file) without an active DB connection.

    Useful for generating SQL scripts to review or apply manually.
    """
    url = _get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        # Render server defaults so generated SQL is accurate.
        render_as_batch=False,
        include_schemas=False,
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


# ---------------------------------------------------------------------------
# Online mode — connect to the database and apply migrations
# ---------------------------------------------------------------------------


def do_run_migrations(connection: object) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        # Detect column type changes in autogenerate.
        include_schemas=False,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Create an async engine, obtain a sync connection, and run migrations."""
    connectable = create_async_engine(_get_url(), echo=False)

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Entry point for online migration mode."""
    asyncio.run(run_async_migrations())


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
