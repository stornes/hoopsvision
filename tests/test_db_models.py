"""
Tests for HoopsVision ORM models.

These tests validate model construction, relationship wiring, enum membership,
and the presence of required indexes — without requiring a live database.

Strategy: SQLite in-memory with the synchronous SQLAlchemy interface so that
model tests run in CI without PostgreSQL.  Integration tests (Postgres-specific
types like UUID, JSON) live in tests/integration/.

NOTE: Skipped until hoopsvision.db.models is implemented and the `db` optional
dependency group is installed.
"""

from __future__ import annotations

import uuid

import pytest

# Skip the entire module if sqlalchemy is not installed (dev install without [db]).
pytest.importorskip("sqlalchemy", reason="sqlalchemy not installed — install with pip install -e '.[db]'")

from sqlalchemy import create_engine, inspect, text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from hoopsvision.db.models import (
    Base,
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
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def engine():
    """In-memory SQLite engine for model shape tests."""
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    # SQLite does not support PostgreSQL UUID natively; patch for testing.
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def session(engine):
    with Session(engine) as s:
        yield s
        s.rollback()


# ---------------------------------------------------------------------------
# Enum tests
# ---------------------------------------------------------------------------


class TestEnums:
    def test_video_status_values(self):
        assert set(VideoStatus) == {
            VideoStatus.pending,
            VideoStatus.processing,
            VideoStatus.complete,
            VideoStatus.failed,
        }

    def test_player_position_values(self):
        assert set(PlayerPosition) == {
            PlayerPosition.PG,
            PlayerPosition.SG,
            PlayerPosition.SF,
            PlayerPosition.PF,
            PlayerPosition.C,
        }

    def test_event_type_values(self):
        assert set(EventType) == {
            EventType.shot,
            EventType.turnover,
            EventType.foul,
            EventType.timeout,
            EventType.substitution,
            EventType.fast_break,
        }


# ---------------------------------------------------------------------------
# Model construction tests
# ---------------------------------------------------------------------------


class TestVideoModel:
    def test_create_minimal_video(self, session):
        vid = Video(source_path="s3://bucket/game.mp4", status=VideoStatus.pending)
        session.add(vid)
        session.flush()
        assert vid.id is not None

    def test_video_status_defaults_after_flush(self, session):
        # SA 2.0 ColumnDefault is applied at INSERT time (flush), not on
        # bare Python construction.  This is correct SQLAlchemy behaviour.
        vid = Video(source_path="local/file.mp4")
        session.add(vid)
        session.flush()
        assert vid.status == VideoStatus.pending

    def test_video_repr(self):
        vid = Video(source_path="test.mp4", status=VideoStatus.complete)
        assert "complete" in repr(vid)

    def test_video_optional_fields(self, session):
        vid = Video(
            source_path="test.mp4",
            duration_seconds=5400.0,
            fps=29.97,
            resolution="1920x1080",
            status=VideoStatus.processing,
        )
        session.add(vid)
        session.flush()
        assert vid.duration_seconds == pytest.approx(5400.0)
        assert vid.fps == pytest.approx(29.97)
        assert vid.resolution == "1920x1080"


class TestPlayerModel:
    def test_create_player(self, session):
        p = Player(name="LeBron James", team="Lakers", position=PlayerPosition.SF)
        session.add(p)
        session.flush()
        assert p.id is not None

    def test_player_metadata_defaults_to_empty_dict_after_flush(self, session):
        # SA 2.0: factory defaults (`default=dict`) fire at INSERT time.
        p = Player(name="Steph Curry")
        session.add(p)
        session.flush()
        assert p.metadata_ == {}

    def test_player_repr(self):
        p = Player(name="Kevin Durant", team="Suns")
        assert "Kevin Durant" in repr(p)


class TestPlayerFrameModel:
    def test_create_player_frame(self, session):
        vid = Video(source_path="game.mp4")
        player = Player(name="Test Player")
        session.add_all([vid, player])
        session.flush()

        frame = PlayerFrame(
            video_id=vid.id,
            player_id=player.id,
            frame_number=42,
            timestamp_ms=1400.0,
            bbox_x=100.0,
            bbox_y=200.0,
            bbox_w=80.0,
            bbox_h=180.0,
            confidence=0.94,
        )
        session.add(frame)
        session.flush()
        assert frame.id is not None
        assert frame.court_x is None
        assert frame.court_y is None

    def test_player_frame_with_court_coords(self, session):
        vid = Video(source_path="game2.mp4")
        player = Player(name="Another Player")
        session.add_all([vid, player])
        session.flush()

        frame = PlayerFrame(
            video_id=vid.id,
            player_id=player.id,
            frame_number=1,
            timestamp_ms=33.3,
            bbox_x=0.0,
            bbox_y=0.0,
            bbox_w=50.0,
            bbox_h=120.0,
            confidence=0.87,
            court_x=14.0,
            court_y=7.5,
        )
        session.add(frame)
        session.flush()
        assert frame.court_x == pytest.approx(14.0)
        assert frame.court_y == pytest.approx(7.5)


class TestPoseKeypointsModel:
    def test_create_pose_keypoints(self, session):
        vid = Video(source_path="pose_test.mp4")
        player = Player(name="Pose Test Player")
        session.add_all([vid, player])
        session.flush()

        pf = PlayerFrame(
            video_id=vid.id,
            player_id=player.id,
            frame_number=10,
            timestamp_ms=333.3,
            bbox_x=0.0,
            bbox_y=0.0,
            bbox_w=60.0,
            bbox_h=150.0,
            confidence=0.91,
        )
        session.add(pf)
        session.flush()

        kps = PoseKeypoints(
            player_frame_id=pf.id,
            keypoints=[
                {"name": "left_knee", "x": 0.42, "y": 0.71, "confidence": 0.93}
            ],
            pose_type="jump_shot",
        )
        session.add(kps)
        session.flush()
        assert kps.id is not None
        assert kps.pose_type == "jump_shot"


class TestPlayerMetricsModel:
    def test_create_player_metrics(self, session):
        vid = Video(source_path="metrics.mp4")
        player = Player(name="Metrics Player")
        session.add_all([vid, player])
        session.flush()

        m = PlayerMetrics(
            video_id=vid.id,
            player_id=player.id,
            shot_load=0.28,
            defensive_gravity=0.72,
            ppp_isolation=1.02,
            ppp_pnr=0.91,
            ppp_transition=1.15,
            minutes_played=34.5,
        )
        session.add(m)
        session.flush()
        assert m.id is not None
        assert m.ppp_isolation == pytest.approx(1.02)


class TestCoachMetricsModel:
    def test_create_coach_metrics(self, session):
        vid = Video(source_path="coach.mp4")
        session.add(vid)
        session.flush()

        cm = CoachMetrics(
            video_id=vid.id,
            coach_name="Erik Spoelstra",
            ato_efficiency=1.08,
            rotation_score=0.77,
            tactical_sets_identified=[{"name": "floppy", "count": 3}],
        )
        session.add(cm)
        session.flush()
        assert cm.id is not None
        assert cm.coach_name == "Erik Spoelstra"


class TestPlayEventModel:
    def test_create_play_event(self, session):
        vid = Video(source_path="events.mp4")
        session.add(vid)
        session.flush()

        ev = PlayEvent(
            video_id=vid.id,
            frame_start=100,
            frame_end=115,
            event_type=EventType.shot,
            players_involved=[],
            metadata_={"court_zone": "mid_range"},
        )
        session.add(ev)
        session.flush()
        assert ev.id is not None
        assert ev.event_type == EventType.shot


# ---------------------------------------------------------------------------
# Cascade delete tests
# ---------------------------------------------------------------------------


class TestCascadeDeletes:
    def test_delete_video_cascades_to_player_frames(self, session):
        vid = Video(source_path="cascade.mp4")
        player = Player(name="Cascade Player")
        session.add_all([vid, player])
        session.flush()

        pf = PlayerFrame(
            video_id=vid.id,
            player_id=player.id,
            frame_number=5,
            timestamp_ms=166.6,
            bbox_x=0.0,
            bbox_y=0.0,
            bbox_w=50.0,
            bbox_h=120.0,
            confidence=0.85,
        )
        session.add(pf)
        session.flush()
        frame_id = pf.id

        session.delete(vid)
        session.flush()

        remaining = session.get(PlayerFrame, frame_id)
        assert remaining is None

    def test_delete_video_cascades_to_play_events(self, session):
        vid = Video(source_path="cascade_events.mp4")
        session.add(vid)
        session.flush()

        ev = PlayEvent(
            video_id=vid.id,
            frame_start=0,
            frame_end=10,
            event_type=EventType.fast_break,
            players_involved=[],
            metadata_={},
        )
        session.add(ev)
        session.flush()
        ev_id = ev.id

        session.delete(vid)
        session.flush()

        remaining = session.get(PlayEvent, ev_id)
        assert remaining is None


# ---------------------------------------------------------------------------
# Index presence tests
# ---------------------------------------------------------------------------


class TestIndexes:
    def test_player_frames_composite_index_exists(self, engine):
        inspector = inspect(engine)
        indexes = {ix["name"] for ix in inspector.get_indexes("player_frames")}
        assert "ix_player_frames_video_frame" in indexes

    def test_player_frames_player_video_index_exists(self, engine):
        inspector = inspect(engine)
        indexes = {ix["name"] for ix in inspector.get_indexes("player_frames")}
        assert "ix_player_frames_player_video" in indexes

    def test_play_events_video_frames_index_exists(self, engine):
        inspector = inspect(engine)
        indexes = {ix["name"] for ix in inspector.get_indexes("play_events")}
        assert "ix_play_events_video_frames" in indexes
