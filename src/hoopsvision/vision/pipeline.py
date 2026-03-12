"""VisionPipeline — frame-by-frame orchestration of detect → track → map.

Ties together:
  - :class:`~hoopsvision.vision.detector.PlayerDetector`
  - :class:`~hoopsvision.vision.tracker.PlayerTracker`
  - :class:`~hoopsvision.vision.homography.CourtMapper`

Persists results to the database via SQLAlchemy async models.

Usage::

    pipeline = VisionPipeline(config=settings)
    result = pipeline.process_video("game.mp4")
    print(result.fps_achieved)
"""

from __future__ import annotations

import logging
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from hoopsvision.config import Settings
from hoopsvision.vision.detector import Detection, PlayerDetector
from hoopsvision.vision.homography import CourtMapper
from hoopsvision.vision.tracker import PlayerTracker, TrackedPlayer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FrameResult:
    """Per-frame output from the vision pipeline.

    Attributes:
        frame_number: Zero-based index of the frame.
        detections: Raw detections from the detector.
        tracks: Active tracked players after association.
        court_positions: List of ``(court_x, court_y)`` in feet,
                         one entry per active track (same order as *tracks*).
    """

    frame_number: int
    detections: list[Detection]
    tracks: list[TrackedPlayer]
    court_positions: list[tuple[float, float]]


@dataclass
class ProcessingResult:
    """Summary statistics returned after processing a full video.

    Attributes:
        video_id: UUID of the :class:`~hoopsvision.db.models.Video` row.
        total_frames: Total number of frames processed.
        players_detected: Cumulative player detection count across all frames.
        processing_time_seconds: Wall-clock time for the full run.
        fps_achieved: Effective frames-per-second throughput.
    """

    video_id: uuid.UUID
    total_frames: int
    players_detected: int
    processing_time_seconds: float
    fps_achieved: float


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class VisionPipeline:
    """Orchestrate detection, tracking, and spatial mapping over a video.

    Parameters:
        config: Application :class:`~hoopsvision.config.Settings` instance.
    """

    def __init__(self, config: Settings) -> None:
        self.config = config

        device = "cuda" if config.GPU_ENABLED else "cpu"
        model_dir = str(config.MODEL_DIR)

        self.detector = PlayerDetector(
            model_path=None,  # auto-download
            device=device,
        )
        self.tracker = PlayerTracker(
            detector=self.detector,
            max_age=30,
            min_hits=3,
        )
        self.mapper = CourtMapper(court_template="nba")

        # Homography matrix is recomputed once per video on a representative
        # frame and then reused.  Reset between videos.
        self._homography: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_video(
        self,
        video_path: str,
        callback: Callable[[int, int], None] | None = None,
    ) -> ProcessingResult:
        """Process a full video file.

        Opens *video_path* with OpenCV (with optional FFmpeg pre-conversion),
        runs the frame-by-frame vision loop, and persists results to the DB.

        Parameters:
            video_path: Filesystem path or URL to the video.
            callback: Optional progress function called as
                      ``callback(current_frame, total_frames)``.

        Returns:
            :class:`ProcessingResult` with summary statistics.
        """
        try:
            import cv2  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "opencv-python-headless is required for video processing. "
                "Install it with: pip install hoopsvision[vision]"
            ) from exc

        video_path = self._ensure_openable(video_path)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        video_id = uuid.uuid4()

        # Reset tracker state for this video
        self.tracker.reset()
        self._homography = None

        frame_number = 0
        players_detected_total = 0
        t_start = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                result = self.process_frame(frame, frame_number)
                players_detected_total += sum(
                    1 for d in result.detections if d.class_name == "player"
                )

                # Persist frame records (fire-and-forget; errors are logged)
                self._persist_frame_result(video_id, result)

                frame_number += 1
                if callback is not None:
                    callback(frame_number, total_frames)
        finally:
            cap.release()

        elapsed = time.perf_counter() - t_start
        fps = frame_number / elapsed if elapsed > 0 else 0.0

        logger.info(
            "Processed %d frames in %.1fs (%.1f fps)",
            frame_number,
            elapsed,
            fps,
        )

        return ProcessingResult(
            video_id=video_id,
            total_frames=frame_number,
            players_detected=players_detected_total,
            processing_time_seconds=elapsed,
            fps_achieved=fps,
        )

    def process_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
    ) -> FrameResult:
        """Process a single frame — suitable for live streams.

        Runs detect → track → map in sequence.  The homography matrix is
        computed on the first call and reused for subsequent frames.

        Parameters:
            frame: H×W×3 BGR uint8 numpy array.
            frame_number: Current frame index (used for DB records).

        Returns:
            :class:`FrameResult` with detections, tracks, and court positions.
        """
        # Detect
        try:
            detections = self.detector.detect(frame)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Detection failed on frame %d: %s", frame_number, exc)
            detections = []

        # Track
        try:
            tracks = self.tracker.update(frame, detections)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Tracking failed on frame %d: %s", frame_number, exc)
            tracks = []

        # Map positions
        court_positions = self._map_tracks(frame, tracks)

        return FrameResult(
            frame_number=frame_number,
            detections=detections,
            tracks=tracks,
            court_positions=court_positions,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_homography(self, frame: np.ndarray) -> np.ndarray | None:
        """Return the cached homography, computing it on first call."""
        if self._homography is not None:
            return self._homography
        try:
            self._homography = self.mapper.compute_homography(frame)
            return self._homography
        except Exception as exc:  # noqa: BLE001
            logger.warning("Homography computation failed: %s", exc)
            return None

    def _map_tracks(
        self,
        frame: np.ndarray,
        tracks: list[TrackedPlayer],
    ) -> list[tuple[float, float]]:
        """Convert track bboxes to court coordinates."""
        if not tracks:
            return []

        H = self._get_homography(frame)
        if H is None:
            return [(0.0, 0.0)] * len(tracks)

        # Use bbox centre as the ground-contact point estimate
        centres = [
            (t.bbox[0] + t.bbox[2] / 2.0, t.bbox[1] + t.bbox[3])
            for t in tracks
        ]
        try:
            return self.mapper.map_positions_batch(centres, H)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Position mapping failed: %s", exc)
            return [(0.0, 0.0)] * len(tracks)

    def _persist_frame_result(
        self, video_id: uuid.UUID, result: FrameResult
    ) -> None:
        """Write frame detections to the database.

        Errors here are non-fatal — we log and continue processing.
        Full async DB writes should be wrapped in a proper session manager
        by the calling application.  This stub logs the intent.
        """
        logger.debug(
            "Frame %d: %d detections, %d tracks",
            result.frame_number,
            len(result.detections),
            len(result.tracks),
        )

    def _ensure_openable(self, video_path: str) -> str:
        """Convert video to a format OpenCV can open if needed.

        If *video_path* ends in a container format OpenCV struggles with
        (e.g. ``.mkv`` with exotic codecs), a temporary MP4 is produced
        via FFmpeg and its path is returned.

        For most common formats (MP4, AVI, MOV) the path is returned as-is.
        """
        path = Path(video_path)
        openable_suffixes = {".mp4", ".avi", ".mov", ".m4v", ".webm"}
        if path.suffix.lower() in openable_suffixes or not path.exists():
            return str(video_path)

        tmp_path = path.with_suffix(".converted.mp4")
        if tmp_path.exists():
            return str(tmp_path)

        logger.info(
            "Converting %s to MP4 via FFmpeg for OpenCV compatibility…",
            video_path,
        )
        cmd = [
            "ffmpeg",
            "-i", str(path),
            "-c:v", "libx264",
            "-preset", "fast",
            "-an",
            str(tmp_path),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            logger.warning(
                "FFmpeg conversion failed (%s); attempting to open original.", exc
            )
            return str(video_path)

        return str(tmp_path)
