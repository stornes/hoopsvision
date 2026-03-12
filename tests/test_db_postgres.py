"""
Tests for postgres.py engine and session factory.

These tests validate the module's public API contract without requiring a live
PostgreSQL instance.  Async-IO path is tested with mocked engine primitives.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hoopsvision.db.postgres import dispose_engine, get_engine, get_session


class TestGetEngine:
    def test_returns_engine_instance(self):
        # Use an explicit URL so the test is hermetic.
        from sqlalchemy.ext.asyncio import AsyncEngine

        with patch("hoopsvision.db.postgres._engine", None):
            engine = get_engine("postgresql+asyncpg://u:p@localhost/test")
            assert isinstance(engine, AsyncEngine)

    def test_singleton_same_object(self):
        with patch("hoopsvision.db.postgres._engine", None):
            e1 = get_engine("postgresql+asyncpg://u:p@localhost/test")
            e2 = get_engine("postgresql+asyncpg://u:p@localhost/OTHER")
            assert e1 is e2  # second call ignored, original returned


class TestDisposeEngine:
    async def test_dispose_resets_singleton(self):
        import hoopsvision.db.postgres as pg_module

        mock_engine = AsyncMock()
        mock_engine.dispose = AsyncMock()
        pg_module._engine = mock_engine

        await dispose_engine()

        mock_engine.dispose.assert_awaited_once()
        assert pg_module._engine is None


class TestGetSession:
    async def test_get_session_yields_session(self):
        """get_session context manager should yield an AsyncSession object."""
        from sqlalchemy.ext.asyncio import AsyncSession

        mock_session = AsyncMock(spec=AsyncSession)
        mock_session.commit = AsyncMock()
        mock_session.rollback = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        mock_factory = MagicMock()
        mock_factory.return_value.__aenter__ = AsyncMock(return_value=mock_session)
        mock_factory.return_value.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("hoopsvision.db.postgres.get_engine") as mock_get_engine,
            patch(
                "hoopsvision.db.postgres._make_session_factory",
                return_value=mock_factory,
            ),
        ):
            mock_get_engine.return_value = MagicMock()
            async with get_session("postgresql+asyncpg://u:p@localhost/test") as s:
                assert s is mock_session

    async def test_get_session_rolls_back_on_exception(self):
        """Session should rollback when an exception is raised inside the block."""
        from sqlalchemy.ext.asyncio import AsyncSession

        mock_session = AsyncMock(spec=AsyncSession)
        mock_session.commit = AsyncMock()
        mock_session.rollback = AsyncMock()

        mock_factory = MagicMock()
        mock_factory.return_value.__aenter__ = AsyncMock(return_value=mock_session)
        mock_factory.return_value.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("hoopsvision.db.postgres.get_engine"),
            patch(
                "hoopsvision.db.postgres._make_session_factory",
                return_value=mock_factory,
            ),
        ):
            with pytest.raises(ValueError):
                async with get_session() as _session:
                    raise ValueError("something broke")

        mock_session.rollback.assert_awaited_once()
        mock_session.commit.assert_not_awaited()
