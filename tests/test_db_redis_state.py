"""
Tests for RedisStateManager.

Uses unittest.mock to avoid requiring a live Redis instance in unit tests.
Integration tests against a real Redis live in tests/integration/.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hoopsvision.db.redis_state import RedisStateManager


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_redis():
    """Provide a mock redis client that replaces redis.asyncio.from_url."""
    client = AsyncMock()
    client.setex = AsyncMock(return_value=True)
    client.set = AsyncMock(return_value=True)
    client.get = AsyncMock(return_value=None)
    client.publish = AsyncMock(return_value=1)
    client.aclose = AsyncMock(return_value=None)
    client.pubsub = MagicMock()
    return client


@pytest.fixture
def manager(mock_redis):
    """RedisStateManager with a mocked Redis client."""
    with patch("hoopsvision.db.redis_state.aioredis.from_url", return_value=mock_redis):
        mgr = RedisStateManager(redis_url="redis://localhost:6379/0")
    return mgr, mock_redis


# ---------------------------------------------------------------------------
# Key naming
# ---------------------------------------------------------------------------


class TestKeyNaming:
    """Verify key naming conventions without a live server."""

    async def test_set_tracking_state_uses_correct_key(self, manager):
        mgr, client = manager
        await mgr.set_tracking_state("video-1", 42, {"player-a": {"x": 1.0}})
        call_args = client.setex.call_args
        assert call_args[0][0] == "hoopsvision:video-1:tracking:42"

    async def test_get_tracking_state_uses_correct_key(self, manager):
        mgr, client = manager
        await mgr.get_tracking_state("video-1", 42)
        call_args = client.get.call_args
        assert call_args[0][0] == "hoopsvision:video-1:tracking:42"

    async def test_progress_key(self, manager):
        mgr, client = manager
        await mgr.set_processing_progress("video-2", 50.0, "tracking")
        call_args = client.set.call_args
        assert call_args[0][0] == "hoopsvision:video-2:progress"


# ---------------------------------------------------------------------------
# Tracking state
# ---------------------------------------------------------------------------


class TestTrackingState:
    async def test_set_tracking_state_serialises_to_json(self, manager):
        mgr, client = manager
        states = {"player-1": {"x": 12.5, "y": 7.1}, "player-2": {"x": 5.0, "y": 3.3}}
        await mgr.set_tracking_state("vid", 10, states)
        stored_payload = client.setex.call_args[0][2]
        assert json.loads(stored_payload) == states

    async def test_set_tracking_state_uses_default_ttl(self, manager):
        mgr, client = manager
        await mgr.set_tracking_state("vid", 1, {})
        ttl = client.setex.call_args[0][1]
        assert ttl == 3600

    async def test_set_tracking_state_respects_custom_ttl(self, manager):
        mgr, client = manager
        await mgr.set_tracking_state("vid", 1, {}, ttl=120)
        ttl = client.setex.call_args[0][1]
        assert ttl == 120

    async def test_get_tracking_state_returns_none_on_miss(self, manager):
        mgr, client = manager
        client.get.return_value = None
        result = await mgr.get_tracking_state("vid", 99)
        assert result is None

    async def test_get_tracking_state_deserialises_json(self, manager):
        mgr, client = manager
        payload = {"player-1": {"x": 1.0}}
        client.get.return_value = json.dumps(payload)
        result = await mgr.get_tracking_state("vid", 5)
        assert result == payload


# ---------------------------------------------------------------------------
# Processing progress
# ---------------------------------------------------------------------------


class TestProcessingProgress:
    async def test_set_progress_stores_both_fields(self, manager):
        mgr, client = manager
        await mgr.set_processing_progress("vid", 75.0, "computing_metrics")
        stored = json.loads(client.set.call_args[0][1])
        assert stored["progress_pct"] == pytest.approx(75.0)
        assert stored["status"] == "computing_metrics"

    async def test_get_progress_returns_none_on_miss(self, manager):
        mgr, client = manager
        client.get.return_value = None
        result = await mgr.get_processing_progress("vid")
        assert result is None

    async def test_get_progress_deserialises(self, manager):
        mgr, client = manager
        payload = {"progress_pct": 100.0, "status": "complete"}
        client.get.return_value = json.dumps(payload)
        result = await mgr.get_processing_progress("vid")
        assert result["status"] == "complete"
        assert result["progress_pct"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Pub/Sub
# ---------------------------------------------------------------------------


class TestPubSub:
    async def test_publish_event_serialises_and_returns_count(self, manager):
        mgr, client = manager
        client.publish.return_value = 3
        event = {"type": "shot", "player_id": "abc", "frame": 42}
        result = await mgr.publish_event("hoopsvision:game-1", event)
        assert result == 3
        published_payload = client.publish.call_args[0][1]
        assert json.loads(published_payload) == event

    async def test_publish_event_uses_correct_channel(self, manager):
        mgr, client = manager
        await mgr.publish_event("my-channel", {"x": 1})
        channel = client.publish.call_args[0][0]
        assert channel == "my-channel"


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


class TestLifecycle:
    async def test_close_calls_aclose(self, manager):
        mgr, client = manager
        await mgr.close()
        client.aclose.assert_awaited_once()

    def test_from_env_constructs_instance(self):
        with patch(
            "hoopsvision.db.redis_state.aioredis.from_url", return_value=AsyncMock()
        ):
            mgr = RedisStateManager.from_env()
        assert isinstance(mgr, RedisStateManager)
