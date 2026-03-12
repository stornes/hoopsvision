"""
SQLAlchemy 2.0 async ORM models for HoopsVision.

All tables use UUIDs as primary keys and include proper indexes,
relationships, and cascading delete behaviour.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSON, UUID
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class VideoStatus(str, enum.Enum):
    pending = "pending"
    processing = "processing"
    complete = "complete"
    failed = "failed"


class PlayerPosition(str, enum.Enum):
    PG = "PG"
    SG = "SG"
    SF = "SF"
    PF = "PF"
    C = "C"


class EventType(str, enum.Enum):
    shot = "shot"
    turnover = "turnover"
    foul = "foul"
    timeout = "timeout"
    substitution = "substitution"
    fast_break = "fast_break"


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------


class Base(DeclarativeBase):
    """Common declarative base for all HoopsVision models."""

    type_annotation_map = {
        dict[str, Any]: JSON,
        list[dict[str, Any]]: JSON,
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class Video(Base):
    """
    A single ingested video clip or game recording.

    source_path may be a local filesystem path, an S3 URI, or any
    other scheme the ingest pipeline understands.
    """

    __tablename__ = "videos"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    resolution: Mapped[str | None] = mapped_column(String(32), nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    status: Mapped[VideoStatus] = mapped_column(
        Enum(VideoStatus, name="video_status"),
        nullable=False,
        default=VideoStatus.pending,
    )

    # Relationships
    player_frames: Mapped[list[PlayerFrame]] = relationship(
        "PlayerFrame", back_populates="video", cascade="all, delete-orphan"
    )
    player_metrics: Mapped[list[PlayerMetrics]] = relationship(
        "PlayerMetrics", back_populates="video", cascade="all, delete-orphan"
    )
    coach_metrics: Mapped[list[CoachMetrics]] = relationship(
        "CoachMetrics", back_populates="video", cascade="all, delete-orphan"
    )
    play_events: Mapped[list[PlayEvent]] = relationship(
        "PlayEvent", back_populates="video", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Video id={self.id} status={self.status} path={self.source_path!r}>"


class Player(Base):
    """
    A named player with team affiliation and positional identity.

    metadata holds arbitrary scouting or external-system data (height,
    weight, contract year, etc.) without requiring schema migrations.
    """

    __tablename__ = "players"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    team: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    jersey_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    position: Mapped[PlayerPosition | None] = mapped_column(
        Enum(PlayerPosition, name="player_position"), nullable=True
    )
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSON, nullable=False, default=dict
    )

    # Relationships
    player_frames: Mapped[list[PlayerFrame]] = relationship(
        "PlayerFrame", back_populates="player", cascade="all, delete-orphan"
    )
    player_metrics: Mapped[list[PlayerMetrics]] = relationship(
        "PlayerMetrics", back_populates="player", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Player id={self.id} name={self.name!r} team={self.team!r}>"


class PlayerFrame(Base):
    """
    A single detection of a player in a specific video frame.

    bbox_* are pixel coordinates in the original frame coordinate space.
    court_x / court_y are optional top-down court coordinates (0-28m × 0-15m
    for a standard half-court) produced by the homography pipeline.
    """

    __tablename__ = "player_frames"
    __table_args__ = (
        Index("ix_player_frames_video_frame", "video_id", "frame_number"),
        Index("ix_player_frames_player_video", "player_id", "video_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("videos.id", ondelete="CASCADE"),
        nullable=False,
    )
    player_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("players.id", ondelete="CASCADE"),
        nullable=False,
    )
    frame_number: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_ms: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_w: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_h: Mapped[float] = mapped_column(Float, nullable=False)
    court_x: Mapped[float | None] = mapped_column(Float, nullable=True)
    court_y: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)

    # Relationships
    video: Mapped[Video] = relationship("Video", back_populates="player_frames")
    player: Mapped[Player] = relationship("Player", back_populates="player_frames")
    pose_keypoints: Mapped[list[PoseKeypoints]] = relationship(
        "PoseKeypoints", back_populates="player_frame", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return (
            f"<PlayerFrame id={self.id} "
            f"video={self.video_id} frame={self.frame_number}>"
        )


class PoseKeypoints(Base):
    """
    Body keypoints for a player detection.

    keypoints is a JSON array of objects:
        [{"name": "left_knee", "x": 0.42, "y": 0.71, "confidence": 0.93}, ...]

    Coordinates are normalised to [0, 1] within the bounding box.
    pose_type is an optional classifier label (e.g. "jump_shot", "defending").
    """

    __tablename__ = "pose_keypoints"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_frame_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("player_frames.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    keypoints: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    pose_type: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # Relationships
    player_frame: Mapped[PlayerFrame] = relationship(
        "PlayerFrame", back_populates="pose_keypoints"
    )

    def __repr__(self) -> str:
        return f"<PoseKeypoints id={self.id} frame={self.player_frame_id}>"


class PlayerMetrics(Base):
    """
    Aggregate performance metrics computed for a player across a full video.

    All PPP (points-per-possession) columns are floating-point efficiency
    scores derived by the analytics pipeline.
    """

    __tablename__ = "player_metrics"
    __table_args__ = (
        Index("ix_player_metrics_video_player", "video_id", "player_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("videos.id", ondelete="CASCADE"),
        nullable=False,
    )
    player_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("players.id", ondelete="CASCADE"),
        nullable=False,
    )
    shot_load: Mapped[float | None] = mapped_column(Float, nullable=True)
    defensive_gravity: Mapped[float | None] = mapped_column(Float, nullable=True)
    ppp_isolation: Mapped[float | None] = mapped_column(Float, nullable=True)
    ppp_pnr: Mapped[float | None] = mapped_column(Float, nullable=True)
    ppp_transition: Mapped[float | None] = mapped_column(Float, nullable=True)
    minutes_played: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Relationships
    video: Mapped[Video] = relationship("Video", back_populates="player_metrics")
    player: Mapped[Player] = relationship("Player", back_populates="player_metrics")

    def __repr__(self) -> str:
        return (
            f"<PlayerMetrics id={self.id} "
            f"video={self.video_id} player={self.player_id}>"
        )


class CoachMetrics(Base):
    """
    Aggregate tactical metrics attributed to a coaching staff member.

    tactical_sets_identified is a JSON array of labelled set-play objects
    recognised during this video.
    """

    __tablename__ = "coach_metrics"
    __table_args__ = (Index("ix_coach_metrics_video", "video_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("videos.id", ondelete="CASCADE"),
        nullable=False,
    )
    coach_name: Mapped[str] = mapped_column(String(255), nullable=False)
    ato_efficiency: Mapped[float | None] = mapped_column(Float, nullable=True)
    rotation_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    tactical_sets_identified: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list, server_default="[]"
    )

    # Relationships
    video: Mapped[Video] = relationship("Video", back_populates="coach_metrics")

    def __repr__(self) -> str:
        return f"<CoachMetrics id={self.id} coach={self.coach_name!r}>"


class PlayEvent(Base):
    """
    A discrete basketball event spanning a contiguous frame range.

    players_involved is a JSON array of player UUIDs (as strings).
    metadata holds event-specific details (shot location, foul type, etc.).
    """

    __tablename__ = "play_events"
    __table_args__ = (
        Index("ix_play_events_video_frames", "video_id", "frame_start", "frame_end"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("videos.id", ondelete="CASCADE"),
        nullable=False,
    )
    frame_start: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_end: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[EventType] = mapped_column(
        Enum(EventType, name="event_type"), nullable=False
    )
    players_involved: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list, server_default="[]"
    )
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSON, nullable=False, default=dict, server_default="{}"
    )

    # Relationships
    video: Mapped[Video] = relationship("Video", back_populates="play_events")

    def __repr__(self) -> str:
        return (
            f"<PlayEvent id={self.id} "
            f"type={self.event_type} frames={self.frame_start}-{self.frame_end}>"
        )
