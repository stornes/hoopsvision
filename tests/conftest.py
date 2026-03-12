"""Shared pytest fixtures for HoopsVision integration and unit tests.

Provides synthetic data fixtures so integration tests run without GPU,
ML models, PostgreSQL, or Redis.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import AsyncGenerator

import numpy as np
import pytest
import pytest_asyncio

from hoopsvision.analytics.coach import LineupUnit, TimeoutPlay
from hoopsvision.analytics.player import PlayType, PossessionResult
from hoopsvision.vision.detector import Detection
from hoopsvision.vision.pose import COCO_KEYPOINTS, Keypoint, PoseResult
from hoopsvision.vision.tracker import TrackedPlayer, TrackState


# ---------------------------------------------------------------------------
# Frame fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_frame() -> np.ndarray:
    """1920x1080 black BGR frame with white rectangles simulating players.

    Five tall white rectangles (player silhouettes) and one small square
    (ball) are drawn at realistic positions to give detectors and trackers
    something to work with.
    """
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # Five player rectangles spread across the court
    player_boxes = [
        (200, 400, 280, 580),   # (x1, y1, x2, y2)
        (450, 350, 530, 560),
        (800, 420, 880, 630),
        (1200, 390, 1280, 600),
        (1600, 440, 1680, 650),
    ]
    for x1, y1, x2, y2 in player_boxes:
        frame[y1:y2, x1:x2] = 255  # white fill

    # Ball rectangle (smaller, round proxy)
    ball_cx, ball_cy, ball_r = 960, 540, 18
    frame[ball_cy - ball_r : ball_cy + ball_r, ball_cx - ball_r : ball_cx + ball_r] = 200

    return frame


# ---------------------------------------------------------------------------
# Test video fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_video_path(tmp_path: Path) -> Path:
    """Create a 10-frame, 30fps synthetic MP4 test video and return its path.

    Uses OpenCV VideoWriter with the mp4v codec.  Each frame is a black
    1920x1080 BGR image so the video is valid but minimal.
    """
    try:
        import cv2  # type: ignore[import-untyped]
    except ImportError:
        pytest.skip("opencv-python-headless not installed")

    video_path = tmp_path / "test_clip.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    width, height, fps, n_frames = 1920, 1080, 30, 10

    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        # Fallback: try XVID in AVI container which is universally available
        video_path = tmp_path / "test_clip.avi"
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

    blank = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(n_frames):
        # Vary each frame slightly so the video isn't trivially zero
        frame = blank.copy()
        frame[i * 10 : i * 10 + 50, :] = 50  # horizontal stripe
        writer.write(frame)

    writer.release()
    assert video_path.exists(), f"VideoWriter failed to create {video_path}"
    return video_path


# ---------------------------------------------------------------------------
# Detection fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_detections() -> list[Detection]:
    """Five player detections and one ball detection at realistic positions."""
    players = [
        Detection(
            bbox=(200.0 + i * 300, 400.0, 80.0, 180.0),
            confidence=0.90 - i * 0.02,
            class_name="player",
            class_id=0,
        )
        for i in range(5)
    ]
    ball = Detection(
        bbox=(950.0, 530.0, 36.0, 36.0),
        confidence=0.88,
        class_name="ball",
        class_id=1,
    )
    return [*players, ball]


# ---------------------------------------------------------------------------
# Tracking fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_tracks() -> list[TrackedPlayer]:
    """Five confirmed TrackedPlayer objects with realistic bboxes and velocities."""
    return [
        TrackedPlayer(
            track_id=i + 1,
            bbox=(200.0 + i * 300, 400.0, 80.0, 180.0),
            velocity=(float(i - 2) * 0.5, 0.2),
            age=15,
            hits=12,
            class_name="player",
            state=TrackState.CONFIRMED,
            embedding=None,
        )
        for i in range(5)
    ]


# ---------------------------------------------------------------------------
# Pose fixtures
# ---------------------------------------------------------------------------


def _make_pose_result(
    track_id: int,
    bbox: tuple[float, float, float, float],
) -> PoseResult:
    """Create a PoseResult with realistic 17 COCO keypoints."""
    bx, by, bw, bh = bbox
    keypoints = []
    # Distribute keypoints roughly over the bounding box
    y_fractions = {
        "nose": 0.05, "left_eye": 0.04, "right_eye": 0.04,
        "left_ear": 0.06, "right_ear": 0.06,
        "left_shoulder": 0.20, "right_shoulder": 0.20,
        "left_elbow": 0.38, "right_elbow": 0.38,
        "left_wrist": 0.55, "right_wrist": 0.55,
        "left_hip": 0.52, "right_hip": 0.52,
        "left_knee": 0.72, "right_knee": 0.72,
        "left_ankle": 0.92, "right_ankle": 0.92,
    }
    x_offsets = {
        "nose": 0.5, "left_eye": 0.40, "right_eye": 0.60,
        "left_ear": 0.30, "right_ear": 0.70,
        "left_shoulder": 0.30, "right_shoulder": 0.70,
        "left_elbow": 0.20, "right_elbow": 0.80,
        "left_wrist": 0.15, "right_wrist": 0.85,
        "left_hip": 0.38, "right_hip": 0.62,
        "left_knee": 0.36, "right_knee": 0.64,
        "left_ankle": 0.34, "right_ankle": 0.66,
    }
    for name in COCO_KEYPOINTS:
        kp_x = bx + x_offsets.get(name, 0.5) * bw
        kp_y = by + y_fractions.get(name, 0.5) * bh
        keypoints.append(
            Keypoint(name=name, x=kp_x, y=kp_y, confidence=0.85)
        )
    return PoseResult(
        keypoints=keypoints,
        bbox=bbox,
        confidence=0.85,
        person_id=track_id,
    )


@pytest.fixture()
def sample_poses() -> list[PoseResult]:
    """Five PoseResult objects — one per simulated player, with 17 keypoints each."""
    bboxes = [
        (200.0 + i * 300, 400.0, 80.0, 180.0)
        for i in range(5)
    ]
    return [_make_pose_result(i + 1, bbox) for i, bbox in enumerate(bboxes)]


# ---------------------------------------------------------------------------
# Analytics fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_possessions() -> list[PossessionResult]:
    """Mix of possession outcomes across four play types."""
    play_types_and_scores = [
        (PlayType.ISOLATION, 0),
        (PlayType.ISOLATION, 2),
        (PlayType.PICK_AND_ROLL, 2),
        (PlayType.PICK_AND_ROLL, 2),
        (PlayType.PICK_AND_ROLL, 0),
        (PlayType.TRANSITION, 3),
        (PlayType.TRANSITION, 2),
        (PlayType.SPOT_UP, 0),
        (PlayType.SPOT_UP, 2),
        (PlayType.SPOT_UP, 3),
    ]
    return [
        PossessionResult(
            play_type=pt,
            points_scored=pts,
            player_id="player_001",
            timestamp_ms=float(i * 30_000),  # 30-second possessions
        )
        for i, (pt, pts) in enumerate(play_types_and_scores)
    ]


@pytest.fixture()
def sample_timeout_plays() -> list[TimeoutPlay]:
    """Six after-timeout possessions — varied success."""
    scores = [2, 0, 3, 0, 2, 0]
    return [
        TimeoutPlay(
            timeout_frame=i * 900,
            play_start_frame=i * 900 + 10,
            play_end_frame=i * 900 + 90,
            points_scored=pts,
            play_type=PlayType.ISOLATION,
        )
        for i, pts in enumerate(scores)
    ]


@pytest.fixture()
def sample_lineups() -> list[LineupUnit]:
    """Three five-player lineup units with different performance profiles."""
    return [
        LineupUnit(
            player_ids=("p1", "p2", "p3", "p4", "p5"),
            minutes_together=14.5,
            plus_minus=8.0,
            offensive_rating=115.0,
            defensive_rating=105.0,
        ),
        LineupUnit(
            player_ids=("p1", "p2", "p3", "p6", "p7"),
            minutes_together=9.0,
            plus_minus=-3.0,
            offensive_rating=104.0,
            defensive_rating=112.0,
        ),
        LineupUnit(
            player_ids=("p1", "p4", "p5", "p6", "p7"),
            minutes_together=6.5,
            plus_minus=2.0,
            offensive_rating=109.0,
            defensive_rating=107.0,
        ),
    ]


# ---------------------------------------------------------------------------
# Database fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture()
async def db_session() -> AsyncGenerator:
    """Async SQLite in-memory session with all HoopsVision tables created.

    Uses aiosqlite driver (sqlite+aiosqlite).  The session is rolled back
    after each test to keep tests isolated.
    """
    pytest.importorskip(
        "aiosqlite",
        reason="aiosqlite not installed — install with: pip install aiosqlite",
    )
    pytest.importorskip(
        "sqlalchemy",
        reason="sqlalchemy not installed — install with: pip install sqlalchemy",
    )

    from sqlalchemy.ext.asyncio import (
        AsyncSession,
        async_sessionmaker,
        create_async_engine,
    )

    from hoopsvision.db.models import Base

    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
        future=True,
        connect_args={"check_same_thread": False},
    )

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with session_factory() as session:
        yield session
        await session.rollback()

    await engine.dispose()
