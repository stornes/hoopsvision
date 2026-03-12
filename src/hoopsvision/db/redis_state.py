"""
Redis state management for HoopsVision real-time tracking and UI progress.

All keys are namespaced under `hoopsvision:{video_id}:{key_type}` to avoid
collisions with other applications sharing the same Redis instance.

Default TTL for transient tracking state is 1 hour (3600 seconds).
"""

from __future__ import annotations

import json
import os
from typing import Any, AsyncGenerator

import redis.asyncio as aioredis
from redis.asyncio.client import PubSub

# ---------------------------------------------------------------------------
# Key schema
# ---------------------------------------------------------------------------
# hoopsvision:{video_id}:tracking:{frame_number}  → JSON player states
# hoopsvision:{video_id}:progress                → JSON {progress_pct, status}
# ---------------------------------------------------------------------------

_DEFAULT_REDIS_URL = "redis://localhost:6379/0"
_DEFAULT_TTL_SECONDS = 3600  # 1 hour


def _tracking_key(video_id: str, frame_number: int) -> str:
    return f"hoopsvision:{video_id}:tracking:{frame_number}"


def _progress_key(video_id: str) -> str:
    return f"hoopsvision:{video_id}:progress"


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


class RedisStateManager:
    """
    Async Redis client wrapper for HoopsVision state management.

    Handles:
      - Per-frame tracking state (TTL-bounded)
      - Video processing progress for UI feedback
      - Pub/Sub for real-time event streaming

    Instantiate once per application lifecycle and share the instance.
    Alternatively, use RedisStateManager.from_env() to read the URL from
    the REDIS_URL environment variable.
    """

    def __init__(
        self,
        redis_url: str | None = None,
        default_ttl: int = _DEFAULT_TTL_SECONDS,
    ) -> None:
        url = redis_url or os.environ.get("REDIS_URL", _DEFAULT_REDIS_URL)
        self._client: aioredis.Redis = aioredis.from_url(
            url,
            encoding="utf-8",
            decode_responses=True,
        )
        self._default_ttl = default_ttl

    @classmethod
    def from_env(cls) -> "RedisStateManager":
        """Construct using REDIS_URL and REDIS_TTL_SECONDS env vars."""
        ttl = int(os.environ.get("REDIS_TTL_SECONDS", str(_DEFAULT_TTL_SECONDS)))
        return cls(default_ttl=ttl)

    async def close(self) -> None:
        """Release all Redis connections."""
        await self._client.aclose()

    # ------------------------------------------------------------------
    # Tracking state
    # ------------------------------------------------------------------

    async def set_tracking_state(
        self,
        video_id: str,
        frame_number: int,
        player_states: dict[str, Any],
        ttl: int | None = None,
    ) -> None:
        """
        Persist the per-frame player tracking state as JSON.

        player_states keys are player IDs (strings); values are arbitrary
        dicts produced by the tracking pipeline (position, velocity, etc.).

        The record expires after `ttl` seconds (default: 1 hour), keeping
        Redis memory bounded during long processing runs.
        """
        key = _tracking_key(video_id, frame_number)
        payload = json.dumps(player_states)
        effective_ttl = ttl if ttl is not None else self._default_ttl
        await self._client.setex(key, effective_ttl, payload)

    async def get_tracking_state(
        self,
        video_id: str,
        frame_number: int,
    ) -> dict[str, Any] | None:
        """
        Retrieve the tracking state for a specific video frame.

        Returns None if the key has expired or was never set.
        """
        key = _tracking_key(video_id, frame_number)
        raw = await self._client.get(key)
        if raw is None:
            return None
        return json.loads(raw)  # type: ignore[no-any-return]

    # ------------------------------------------------------------------
    # Processing progress
    # ------------------------------------------------------------------

    async def set_processing_progress(
        self,
        video_id: str,
        progress_pct: float,
        status: str,
    ) -> None:
        """
        Record the current processing progress for a video.

        progress_pct should be in the range [0.0, 100.0].
        status is a human-readable label (e.g. "detecting", "tracking",
        "computing_metrics", "complete", "failed").

        Progress records do not expire automatically — they represent the
        last known state until overwritten or the video record is deleted.
        """
        key = _progress_key(video_id)
        payload = json.dumps({"progress_pct": progress_pct, "status": status})
        await self._client.set(key, payload)

    async def get_processing_progress(
        self,
        video_id: str,
    ) -> dict[str, Any] | None:
        """
        Return current processing progress for a video.

        Returns a dict with keys ``progress_pct`` (float) and ``status``
        (str), or None if no progress has been recorded.
        """
        key = _progress_key(video_id)
        raw = await self._client.get(key)
        if raw is None:
            return None
        return json.loads(raw)  # type: ignore[no-any-return]

    # ------------------------------------------------------------------
    # Pub/Sub
    # ------------------------------------------------------------------

    async def publish_event(
        self,
        channel: str,
        event_data: dict[str, Any],
    ) -> int:
        """
        Publish a JSON-serialised event to a Redis pub/sub channel.

        Returns the number of clients that received the message (may be 0
        if no subscribers are active).
        """
        payload = json.dumps(event_data)
        return await self._client.publish(channel, payload)  # type: ignore[return-value]

    async def subscribe_events(
        self,
        channel: str,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """
        Async generator that yields parsed events from a pub/sub channel.

        The generator blocks waiting for new messages and yields each event
        as a Python dict.  It runs indefinitely until the caller breaks out
        of the loop or cancels the task.

        Usage::

            async for event in manager.subscribe_events("hoopsvision:game-1"):
                await handle_event(event)

        Note: Each call creates a fresh PubSub connection.  For production
        use, reuse the PubSub object and manage its lifecycle explicitly.
        """
        pubsub: PubSub = self._client.pubsub()
        await pubsub.subscribe(channel)

        try:
            async for message in pubsub.listen():
                if message["type"] == "message":
                    yield json.loads(message["data"])
        finally:
            await pubsub.unsubscribe(channel)
            await pubsub.aclose()
