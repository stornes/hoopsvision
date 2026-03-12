"""
PostgreSQL async engine and session management for HoopsVision.

Provides:
  - Singleton async engine (get_engine)
  - Async session factory
  - get_session() context manager for dependency injection
  - init_db() to create all schema objects
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from hoopsvision.db.models import Base

# ---------------------------------------------------------------------------
# Default connection URL — override via DATABASE_URL environment variable.
# Format: postgresql+asyncpg://user:password@host:port/dbname
# ---------------------------------------------------------------------------
_DEFAULT_DB_URL = "postgresql+asyncpg://hoopsvision:hoopsvision@localhost:5432/hoopsvision"

# ---------------------------------------------------------------------------
# Module-level engine singleton
# ---------------------------------------------------------------------------
_engine: AsyncEngine | None = None


def get_engine(database_url: str | None = None) -> AsyncEngine:
    """
    Return the shared async engine, creating it on first call.

    Subsequent calls with a different URL are ignored — the existing
    engine is reused.  Call dispose_engine() explicitly if you need to
    reconnect (e.g. between test cases).

    Pool settings:
      pool_size=10   — baseline connections kept open
      max_overflow=20 — burst capacity above pool_size
      pool_pre_ping=True — validate connections before use
    """
    global _engine  # noqa: PLW0603

    if _engine is None:
        url = database_url or os.environ.get("DATABASE_URL", _DEFAULT_DB_URL)
        _engine = create_async_engine(
            url,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,
            echo=False,
        )

    return _engine


async def dispose_engine() -> None:
    """Gracefully close all pooled connections and reset the singleton."""
    global _engine  # noqa: PLW0603

    if _engine is not None:
        await _engine.dispose()
        _engine = None


# ---------------------------------------------------------------------------
# Session factory
# ---------------------------------------------------------------------------


def _make_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Build an async_sessionmaker bound to the given engine."""
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
        autocommit=False,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@asynccontextmanager
async def get_session(
    database_url: str | None = None,
) -> AsyncGenerator[AsyncSession, None]:
    """
    Async context manager that yields a database session.

    Usage::

        async with get_session() as session:
            result = await session.execute(select(Video))
            videos = result.scalars().all()

    The session is committed on clean exit and rolled back on exception.
    """
    engine = get_engine(database_url)
    factory = _make_session_factory(engine)

    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db(database_url: str | None = None) -> None:
    """
    Create all database tables defined in models.py.

    This is idempotent (CREATE TABLE IF NOT EXISTS semantics) and is
    intended for development / test bootstrapping.  In production, use
    Alembic migrations instead.
    """
    engine = get_engine(database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
