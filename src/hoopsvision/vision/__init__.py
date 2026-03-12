"""HoopsVision vision engine — detection, tracking, and spatial mapping."""

from hoopsvision.vision.detector import Detection, PlayerDetector
from hoopsvision.vision.homography import CourtMapper, CourtZone, NBA_COURT
from hoopsvision.vision.pipeline import FrameResult, ProcessingResult, VisionPipeline
from hoopsvision.vision.tracker import PlayerTracker, TrackedPlayer, TrackState

__all__ = [
    "Detection",
    "PlayerDetector",
    "CourtMapper",
    "CourtZone",
    "NBA_COURT",
    "FrameResult",
    "ProcessingResult",
    "VisionPipeline",
    "PlayerTracker",
    "TrackedPlayer",
    "TrackState",
]
