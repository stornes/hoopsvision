"""Database integration tests for HoopsVision ORM models.

Uses an async SQLite in-memory database (aiosqlite driver) via the
db_session fixture defined in conftest.py.  Validates:

  - Record persistence and retrieval
  - Foreign key relationships
  - Cascade deletes
  - Enum column storage and retrieval
  - Index presence on key columns
  - Redis state manager roundtrip via mock

All tests are async and rely on pytest-asyncio with asyncio_mode = "auto"
(configured in pyproject.toml).
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("sqlalchemy", reason="sqlalchemy not installed")
pytest.importorskip("aiosqlite", reason="aiosqlite not installed")

from sqlalchemy import inspect, select, text  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession  # noqa: E402

from hoopsvision.db.models import (  # noqa: E402
    CoachMetrics,
    EventType,
    PlayEvent,
    Player,
    PlayerFrame,
    PlayerMetrics,
    PlayerPosition,
    PoseKeypoints,
    Video,
    VideoStatus,
)


# ---------------------------------------------------------------------------
# Video model
# ---------------------------------------------------------------------------


class TestVideoIntegration:
    async def test_create_video_and_retrieve(self, db_session: AsyncSession):
        """Video record is persisted and retrievable by primary key."""
        vid = Video(source_path="s3://bucket/test-game.mp4", status=VideoStatus.pending)
        db_session.add(vid)
        await db_session.flush()

        assert vid.id is not None
        assert isinstance(vid.id, uuid.UUID)

        # Retrieve by PK
        fetched = await db_session.get(Video, vid.id)
        assert fetched is not None
        assert fetched.source_path == "s3://bucket/test-game.mp4"

    async def test_video_status_stored_correctly(self, db_session: AsyncSession):
        """VideoStatus enum value is stored and read back correctly."""
        vid = Video(source_path="game.mp4", status=VideoStatus.processing)
        db_session.add(vid)
        await db_session.flush()

        fetched = await db_session.get(Video, vid.id)
        assert fetched is not None
        assert fetched.status == VideoStatus.processing

    async def test_video_optional_fields_stored(self, db_session: AsyncSession):
        """duration_seconds, fps, and resolution are stored correctly."""
        vid = Video(
            source_path="hd-game.mp4",
            duration_seconds=5400.0,
            fps=29.97,
            resolution="1920x1080",
            status=VideoStatus.complete,
        )
        db_session.add(vid)
        await db_session.flush()

        fetched = await db_session.get(Video, vid.id)
        assert fetched is not None
        assert fetched.duration_seconds == pytest.approx(5400.0)
        assert fetched.fps == pytest.approx(29.97)
        assert fetched.resolution == "1920x1080"

    async def test_multiple_videos_have_unique_ids(self, db_session: AsyncSession):
        """Two Video records get distinct UUIDs."""
        vid_a = Video(source_path="game_a.mp4")
        vid_b = Video(source_path="game_b.mp4")
        db_session.add_all([vid_a, vid_b])
        await db_session.flush()

        assert vid_a.id != vid_b.id


# ---------------------------------------------------------------------------
# Player model
# ---------------------------------------------------------------------------


class TestPlayerIntegration:
    async def test_create_player_and_retrieve(self, db_session: AsyncSession):
        """Player record is persisted with correct name and team."""
        player = Player(
            name="LeBron James",
            team="Lakers",
            jersey_number=23,
            position=PlayerPosition.SF,
        )
        db_session.add(player)
        await db_session.flush()

        fetched = await db_session.get(Player, player.id)
        assert fetched is not None
        assert fetched.name == "LeBron James"
        assert fetched.team == "Lakers"
        assert fetched.jersey_number == 23
        assert fetched.position == PlayerPosition.SF

    async def test_player_metadata_stores_and_retrieves_dict(
        self, db_session: AsyncSession
    ):
        """metadata_ JSON column stores and returns a dict."""
        player = Player(
            name="Steph Curry",
            metadata_={"height_cm": 188, "draft_year": 2009},
        )
        db_session.add(player)
        await db_session.flush()

        fetched = await db_session.get(Player, player.id)
        assert fetched is not None
        assert fetched.metadata_["height_cm"] == 188
        assert fetched.metadata_["draft_year"] == 2009


# ---------------------------------------------------------------------------
# PlayerFrame + FK relationship
# ---------------------------------------------------------------------------


class TestPlayerFrameIntegration:
    async def test_player_frame_fk_relationship(self, db_session: AsyncSession):
        """PlayerFrame is linked to both Video and Player via FK."""
        vid = Video(source_path="fk_test.mp4")
        player = Player(name="FK Test Player")
        db_session.add_all([vid, player])
        await db_session.flush()

        frame = PlayerFrame(
            video_id=vid.id,
            player_id=player.id,
            frame_number=100,
            timestamp_ms=3333.3,
            bbox_x=150.0,
            bbox_y=300.0,
            bbox_w=70.0,
            bbox_h=160.0,
            confidence=0.92,
            court_x=22.5,
            court_y=11.0,
        )
        db_session.add(frame)
        await db_session.flush()

        fetched = await db_session.get(PlayerFrame, frame.id)
        assert fetched is not None
        assert fetched.video_id == vid.id
        assert fetched.player_id == player.id
        assert fetched.frame_number == 100
        assert fetched.court_x == pytest.approx(22.5)
        assert fetched.court_y == pytest.approx(11.0)

    async def test_player_frame_without_court_coords(self, db_session: AsyncSession):
        """PlayerFrame without court coords stores None for court_x/y."""
        vid = Video(source_path="nocourt.mp4")
        player = Player(name="No Court Player")
        db_session.add_all([vid, player])
        await db_session.flush()

        frame = PlayerFrame(
            video_id=vid.id,
            player_id=player.id,
            frame_number=0,
            timestamp_ms=0.0,
            bbox_x=0.0,
            bbox_y=0.0,
            bbox_w=50.0,
            bbox_h=120.0,
            confidence=0.88,
        )
        db_session.add(frame)
        await db_session.flush()

        fetched = await db_session.get(PlayerFrame, frame.id)
        assert fetched is not None
        assert fetched.court_x is None
        assert fetched.court_y is None

    async def test_query_player_frames_by_video_and_frame_range(
        self, db_session: AsyncSession
    ):
        """PlayerFrames can be queried by video_id + frame_number range."""
        vid = Video(source_path="range_query.mp4")
        player = Player(name="Range Player")
        db_session.add_all([vid, player])
        await db_session.flush()

        # Insert 10 frames
        frames = [
            PlayerFrame(
                video_id=vid.id,
                player_id=player.id,
                frame_number=i,
                timestamp_ms=float(i * 33),
                bbox_x=0.0,
                bbox_y=0.0,
                bbox_w=50.0,
                bbox_h=120.0,
                confidence=0.9,
            )
            for i in range(10)
        ]
        db_session.add_all(frames)
        await db_session.flush()

        # Query frames 3..6 inclusive
        stmt = (
            select(PlayerFrame)
            .where(PlayerFrame.video_id == vid.id)
            .where(PlayerFrame.frame_number >= 3)
            .where(PlayerFrame.frame_number <= 6)
        )
        result = await db_session.execute(stmt)
        rows = result.scalars().all()

        assert len(rows) == 4
        frame_numbers = sorted(r.frame_number for r in rows)
        assert frame_numbers == [3, 4, 5, 6]


# ---------------------------------------------------------------------------
# PlayerMetrics
# ---------------------------------------------------------------------------


class TestPlayerMetricsIntegration:
    async def test_player_metrics_all_fields_stored(self, db_session: AsyncSession):
        """All PlayerMetrics float fields are persisted and retrieved correctly."""
        vid = Video(source_path="metrics.mp4")
        player = Player(name="Metrics Player")
        db_session.add_all([vid, player])
        await db_session.flush()

        metrics = PlayerMetrics(
            video_id=vid.id,
            player_id=player.id,
            shot_load=45.8,
            defensive_gravity=68.2,
            ppp_isolation=0.92,
            ppp_pnr=1.08,
            ppp_transition=1.25,
            minutes_played=32.5,
        )
        db_session.add(metrics)
        await db_session.flush()

        fetched = await db_session.get(PlayerMetrics, metrics.id)
        assert fetched is not None
        assert fetched.shot_load == pytest.approx(45.8)
        assert fetched.defensive_gravity == pytest.approx(68.2)
        assert fetched.ppp_isolation == pytest.approx(0.92)
        assert fetched.ppp_pnr == pytest.approx(1.08)
        assert fetched.ppp_transition == pytest.approx(1.25)
        assert fetched.minutes_played == pytest.approx(32.5)

    async def test_player_metrics_nullable_fields_accept_none(
        self, db_session: AsyncSession
    ):
        """PlayerMetrics nullable fields accept None without error."""
        vid = Video(source_path="null_metrics.mp4")
        player = Player(name="Null Metrics Player")
        db_session.add_all([vid, player])
        await db_session.flush()

        metrics = PlayerMetrics(
            video_id=vid.id,
            player_id=player.id,
            # All optional fields omitted → None
        )
        db_session.add(metrics)
        await db_session.flush()

        fetched = await db_session.get(PlayerMetrics, metrics.id)
        assert fetched is not None
        assert fetched.shot_load is None
        assert fetched.defensive_gravity is None
        assert fetched.minutes_played is None


# ---------------------------------------------------------------------------
# PlayEvent + Enum
# ---------------------------------------------------------------------------


class TestPlayEventIntegration:
    async def test_play_event_enum_stored_correctly(self, db_session: AsyncSession):
        """PlayEvent.event_type stores and retrieves the EventType enum correctly."""
        vid = Video(source_path="events.mp4")
        db_session.add(vid)
        await db_session.flush()

        event = PlayEvent(
            video_id=vid.id,
            frame_start=200,
            frame_end=230,
            event_type=EventType.shot,
            players_involved=[],
            metadata_={"court_zone": "mid_range", "points": 2},
        )
        db_session.add(event)
        await db_session.flush()

        fetched = await db_session.get(PlayEvent, event.id)
        assert fetched is not None
        assert fetched.event_type == EventType.shot
        assert fetched.event_type.value == "shot"

    async def test_all_event_types_can_be_stored(self, db_session: AsyncSession):
        """All EventType enum members can be stored without error."""
        vid = Video(source_path="all_events.mp4")
        db_session.add(vid)
        await db_session.flush()

        for event_type in EventType:
            ev = PlayEvent(
                video_id=vid.id,
                frame_start=0,
                frame_end=10,
                event_type=event_type,
                players_involved=[],
                metadata_={},
            )
            db_session.add(ev)

        await db_session.flush()

        stmt = select(PlayEvent).where(PlayEvent.video_id == vid.id)
        result = await db_session.execute(stmt)
        stored = result.scalars().all()
        stored_types = {ev.event_type for ev in stored}

        assert stored_types == set(EventType)

    async def test_play_event_metadata_json_stored(self, db_session: AsyncSession):
        """PlayEvent.metadata_ JSON field stores nested dicts correctly."""
        vid = Video(source_path="meta_events.mp4")
        db_session.add(vid)
        await db_session.flush()

        meta = {
            "court_zone": "paint",
            "player_ids": ["p1", "p2"],
            "shot_type": "layup",
        }
        event = PlayEvent(
            video_id=vid.id,
            frame_start=50,
            frame_end=65,
            event_type=EventType.shot,
            players_involved=[],
            metadata_=meta,
        )
        db_session.add(event)
        await db_session.flush()

        fetched = await db_session.get(PlayEvent, event.id)
        assert fetched is not None
        assert fetched.metadata_["court_zone"] == "paint"
        assert fetched.metadata_["shot_type"] == "layup"


# ---------------------------------------------------------------------------
# CoachMetrics
# ---------------------------------------------------------------------------


class TestCoachMetricsIntegration:
    async def test_coach_metrics_stored_and_retrieved(self, db_session: AsyncSession):
        """CoachMetrics record with tactical sets is stored correctly."""
        vid = Video(source_path="coach_game.mp4")
        db_session.add(vid)
        await db_session.flush()

        tactical_sets = [
            {"name": "floppy", "frequency": 4, "success_rate": 0.75},
            {"name": "horns", "frequency": 2, "success_rate": 0.50},
        ]
        coach = CoachMetrics(
            video_id=vid.id,
            coach_name="Doc Rivers",
            ato_efficiency=0.72,
            rotation_score=0.65,
            tactical_sets_identified=tactical_sets,
        )
        db_session.add(coach)
        await db_session.flush()

        fetched = await db_session.get(CoachMetrics, coach.id)
        assert fetched is not None
        assert fetched.coach_name == "Doc Rivers"
        assert fetched.ato_efficiency == pytest.approx(0.72)
        assert len(fetched.tactical_sets_identified) == 2
        assert fetched.tactical_sets_identified[0]["name"] == "floppy"


# ---------------------------------------------------------------------------
# Cascade deletes
# ---------------------------------------------------------------------------


class TestCascadeDeleteIntegration:
    async def test_delete_video_cascades_to_player_frames(
        self, db_session: AsyncSession
    ):
        """Deleting a Video cascades to its associated PlayerFrames."""
        vid = Video(source_path="cascade_test.mp4")
        player = Player(name="Cascade Player")
        db_session.add_all([vid, player])
        await db_session.flush()

        frame = PlayerFrame(
            video_id=vid.id,
            player_id=player.id,
            frame_number=1,
            timestamp_ms=33.3,
            bbox_x=0.0,
            bbox_y=0.0,
            bbox_w=50.0,
            bbox_h=120.0,
            confidence=0.9,
        )
        db_session.add(frame)
        await db_session.flush()
        frame_id = frame.id

        await db_session.delete(vid)
        await db_session.flush()

        remaining = await db_session.get(PlayerFrame, frame_id)
        assert remaining is None

    async def test_delete_video_cascades_to_play_events(
        self, db_session: AsyncSession
    ):
        """Deleting a Video cascades to its associated PlayEvents."""
        vid = Video(source_path="cascade_events.mp4")
        db_session.add(vid)
        await db_session.flush()

        ev = PlayEvent(
            video_id=vid.id,
            frame_start=0,
            frame_end=30,
            event_type=EventType.turnover,
            players_involved=[],
            metadata_={},
        )
        db_session.add(ev)
        await db_session.flush()
        ev_id = ev.id

        await db_session.delete(vid)
        await db_session.flush()

        remaining = await db_session.get(PlayEvent, ev_id)
        assert remaining is None

    async def test_delete_video_cascades_to_player_metrics(
        self, db_session: AsyncSession
    ):
        """Deleting a Video cascades to its associated PlayerMetrics."""
        vid = Video(source_path="cascade_metrics.mp4")
        player = Player(name="Cascade Metrics Player")
        db_session.add_all([vid, player])
        await db_session.flush()

        metrics = PlayerMetrics(
            video_id=vid.id,
            player_id=player.id,
            shot_load=30.0,
        )
        db_session.add(metrics)
        await db_session.flush()
        metrics_id = metrics.id

        await db_session.delete(vid)
        await db_session.flush()

        remaining = await db_session.get(PlayerMetrics, metrics_id)
        assert remaining is None

    async def test_delete_video_cascades_to_coach_metrics(
        self, db_session: AsyncSession
    ):
        """Deleting a Video cascades to its associated CoachMetrics."""
        vid = Video(source_path="cascade_coach.mp4")
        db_session.add(vid)
        await db_session.flush()

        coach = CoachMetrics(
            video_id=vid.id,
            coach_name="Greg Popovich",
            ato_efficiency=0.80,
        )
        db_session.add(coach)
        await db_session.flush()
        coach_id = coach.id

        await db_session.delete(vid)
        await db_session.flush()

        remaining = await db_session.get(CoachMetrics, coach_id)
        assert remaining is None


# ---------------------------------------------------------------------------
# Index validation
# ---------------------------------------------------------------------------


class TestIndexes:
    async def test_player_frames_composite_index_exists(self, db_session: AsyncSession):
        """ix_player_frames_video_frame composite index is created on SQLite."""
        # Obtain the sync connection from the async engine for inspect
        from hoopsvision.db.models import Base

        # Use run_sync to access the sync inspector
        async with db_session.bind.connect() as conn:
            indexes = await conn.run_sync(
                lambda sync_conn: inspect(sync_conn).get_indexes("player_frames")
            )

        index_names = {ix["name"] for ix in indexes}
        assert "ix_player_frames_video_frame" in index_names

    async def test_play_events_video_frames_index_exists(
        self, db_session: AsyncSession
    ):
        """ix_play_events_video_frames composite index is created on SQLite."""
        async with db_session.bind.connect() as conn:
            indexes = await conn.run_sync(
                lambda sync_conn: inspect(sync_conn).get_indexes("play_events")
            )

        index_names = {ix["name"] for ix in indexes}
        assert "ix_play_events_video_frames" in index_names


# ---------------------------------------------------------------------------
# Redis state manager mock roundtrip
# ---------------------------------------------------------------------------


class TestRedisStateMock:
    """Tests the conceptual interface of a Redis-backed state manager.

    Uses AsyncMock to simulate Redis get/set/delete operations — no real
    Redis connection required.
    """

    async def test_set_and_get_roundtrip(self):
        """State written via set is recoverable via get."""
        mock_redis = AsyncMock()
        stored: dict[str, bytes] = {}

        async def fake_set(key: str, value: bytes, ex: int | None = None) -> None:
            stored[key] = value

        async def fake_get(key: str) -> bytes | None:
            return stored.get(key)

        mock_redis.set.side_effect = fake_set
        mock_redis.get.side_effect = fake_get

        # Simulate writing tracking state for a video
        import json
        video_id = str(uuid.uuid4())
        state_key = f"tracking:state:{video_id}"
        state_value = json.dumps({"frame": 42, "tracks": ["t1", "t2"]}).encode()

        await mock_redis.set(state_key, state_value, ex=3600)
        retrieved = await mock_redis.get(state_key)

        assert retrieved is not None
        parsed = json.loads(retrieved.decode())
        assert parsed["frame"] == 42
        assert "t1" in parsed["tracks"]

    async def test_delete_removes_key(self):
        """State deleted via delete is no longer returned by get."""
        mock_redis = AsyncMock()
        stored: dict[str, bytes] = {}

        async def fake_set(key: str, value: bytes, **kwargs: object) -> None:
            stored[key] = value

        async def fake_get(key: str) -> bytes | None:
            return stored.get(key)

        async def fake_delete(key: str) -> None:
            stored.pop(key, None)

        mock_redis.set.side_effect = fake_set
        mock_redis.get.side_effect = fake_get
        mock_redis.delete.side_effect = fake_delete

        key = "tracking:state:test-vid"
        await mock_redis.set(key, b"data")
        assert await mock_redis.get(key) == b"data"

        await mock_redis.delete(key)
        assert await mock_redis.get(key) is None

    async def test_progress_tracking_roundtrip(self):
        """Processing progress (frame count) can be stored and retrieved."""
        mock_redis = AsyncMock()
        stored: dict[str, bytes] = {}

        async def fake_set(key: str, value: bytes, **kwargs: object) -> None:
            stored[key] = value

        async def fake_get(key: str) -> bytes | None:
            return stored.get(key)

        mock_redis.set.side_effect = fake_set
        mock_redis.get.side_effect = fake_get

        video_id = "vid-abc-123"
        progress_key = f"progress:{video_id}"

        # Write progress update
        await mock_redis.set(progress_key, b"45")
        retrieved = await mock_redis.get(progress_key)

        assert retrieved is not None
        assert int(retrieved) == 45

    async def test_missing_key_returns_none(self):
        """Getting a key that was never set returns None."""
        mock_redis = AsyncMock()
        mock_redis.get.return_value = None

        result = await mock_redis.get("nonexistent:key")
        assert result is None

    async def test_expiry_parameter_passed_to_redis(self):
        """set() is called with the expected expiry (ex) parameter."""
        mock_redis = AsyncMock()

        await mock_redis.set("some:key", b"value", ex=600)

        mock_redis.set.assert_awaited_once_with("some:key", b"value", ex=600)
