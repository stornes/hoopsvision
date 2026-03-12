"""
HoopsVision database layer.

Public surface:
  - models     : SQLAlchemy 2.0 ORM models
  - postgres   : async engine, session factory, init_db
  - redis_state: RedisStateManager for tracking state and pub/sub
"""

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
from hoopsvision.db.postgres import (
    dispose_engine,
    get_engine,
    get_session,
    init_db,
)
from hoopsvision.db.redis_state import RedisStateManager

__all__ = [
    # Models
    "Base",
    "Video",
    "VideoStatus",
    "Player",
    "PlayerPosition",
    "PlayerFrame",
    "PoseKeypoints",
    "PlayerMetrics",
    "CoachMetrics",
    "PlayEvent",
    "EventType",
    # Postgres
    "get_engine",
    "dispose_engine",
    "get_session",
    "init_db",
    # Redis
    "RedisStateManager",
]
