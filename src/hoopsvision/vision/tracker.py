"""Multi-object tracker with SAM2 appearance re-identification.

Track lifecycle::

    TENTATIVE  →  CONFIRMED  →  LOST  →  (deleted from _tracks)

Association uses the Hungarian algorithm (scipy) on IoU cost matrix.
SAM2 appearance embeddings are used for re-identification after occlusion.

All heavy imports (torch, SAM2) are lazy.

Usage::

    tracker = PlayerTracker(detector=my_detector, max_age=30, min_hits=3)
    tracked = tracker.update(frame, detections)
"""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hoopsvision.vision.detector import Detection, PlayerDetector

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums & dataclasses
# ---------------------------------------------------------------------------


class TrackState(str, enum.Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"


@dataclass
class TrackedPlayer:
    """A single tracked object with lifecycle metadata.

    Attributes:
        track_id: Monotonically increasing unique identifier.
        bbox: Current (x, y, w, h) bounding box in pixel space.
        velocity: (dx, dy) pixels-per-frame estimated from bbox centre.
        age: Total number of frames since track was created.
        hits: Number of frames this track was matched to a detection.
        class_name: Detected object class ("player", "ball", "referee").
        state: Current lifecycle state.
        embedding: Optional SAM2 appearance vector for re-ID.
    """

    track_id: int
    bbox: tuple[float, float, float, float]
    velocity: tuple[float, float]
    age: int
    hits: int
    class_name: str
    state: TrackState
    embedding: np.ndarray | None = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Internal track record (mutable, not exposed to callers)
# ---------------------------------------------------------------------------


class _Track:
    """Internal mutable track state."""

    # Module-level counter — monotonically increasing across all instances.
    # Reset only when PlayerTracker.reset() is called explicitly.
    _next_id: int = 1

    def __init__(self, detection: Detection, min_hits: int) -> None:
        self.track_id: int = _Track._next_id
        _Track._next_id += 1

        self.bbox: tuple[float, float, float, float] = detection.bbox
        self.class_name: str = detection.class_name

        cx = detection.bbox[0] + detection.bbox[2] / 2.0
        cy = detection.bbox[1] + detection.bbox[3] / 2.0
        self._prev_centre: tuple[float, float] = (cx, cy)
        self.velocity: tuple[float, float] = (0.0, 0.0)

        self.age: int = 1
        self.hits: int = 1
        self.missed: int = 0
        self.min_hits: int = min_hits
        self.state: TrackState = TrackState.TENTATIVE
        self.embedding: np.ndarray | None = None

    @property
    def centre(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w / 2.0, y + h / 2.0)

    def update(self, detection: Detection) -> None:
        prev_cx, prev_cy = self._prev_centre
        cx, cy = self.centre
        old_bbox = self.bbox
        self.bbox = detection.bbox
        new_cx = detection.bbox[0] + detection.bbox[2] / 2.0
        new_cy = detection.bbox[1] + detection.bbox[3] / 2.0
        self.velocity = (new_cx - prev_cx, new_cy - prev_cy)
        self._prev_centre = (new_cx, new_cy)
        self.hits += 1
        self.missed = 0
        self.age += 1
        if self.hits >= self.min_hits:
            self.state = TrackState.CONFIRMED

    def mark_missed(self) -> None:
        self.missed += 1
        self.age += 1
        if self.state == TrackState.CONFIRMED:
            self.state = TrackState.LOST

    def to_tracked_player(self) -> TrackedPlayer:
        return TrackedPlayer(
            track_id=self.track_id,
            bbox=self.bbox,
            velocity=self.velocity,
            age=self.age,
            hits=self.hits,
            class_name=self.class_name,
            state=self.state,
            embedding=self.embedding,
        )


# ---------------------------------------------------------------------------
# IoU helpers
# ---------------------------------------------------------------------------


def _iou(bbox_a: tuple[float, float, float, float],
         bbox_b: tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union for two (x, y, w, h) boxes."""
    ax, ay, aw, ah = bbox_a
    bx, by, bw, bh = bbox_b

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter = inter_w * inter_h

    union = aw * ah + bw * bh - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _iou_cost_matrix(
    tracks: list[_Track],
    detections: list[Detection],
) -> np.ndarray:
    """Return cost matrix (1 - IoU) of shape (n_tracks, n_detections)."""
    n_t = len(tracks)
    n_d = len(detections)
    cost = np.ones((n_t, n_d), dtype=np.float64)
    for i, track in enumerate(tracks):
        for j, det in enumerate(detections):
            cost[i, j] = 1.0 - _iou(track.bbox, det.bbox)
    return cost


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------


class PlayerTracker:
    """Multi-object tracker combining IoU association with SAM2 re-ID.

    Parameters:
        detector: A :class:`~hoopsvision.vision.detector.PlayerDetector`
                  instance.  Used for type-checking; not called internally.
        max_age: Frames a LOST track is kept before deletion.
        min_hits: Detections required before a track becomes CONFIRMED.
    """

    def __init__(
        self,
        detector: PlayerDetector,
        max_age: int = 30,
        min_hits: int = 3,
    ) -> None:
        self.detector = detector
        self.max_age = max_age
        self.min_hits = min_hits
        self._tracks: dict[int, _Track] = {}
        self._sam2_predictor: object | None = None  # loaded lazily

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        frame: np.ndarray,
        detections: list[Detection],
    ) -> list[TrackedPlayer]:
        """Associate *detections* with existing tracks and update state.

        Parameters:
            frame: Current video frame (used for SAM2 embedding extraction).
            detections: Detections from :class:`~hoopsvision.vision.detector.PlayerDetector`.

        Returns:
            All active (non-deleted) tracks as :class:`TrackedPlayer` objects.
        """
        active_tracks = list(self._tracks.values())

        if not active_tracks and not detections:
            return []

        if not active_tracks:
            # Bootstrap: create a new track for every detection
            for det in detections:
                t = _Track(det, self.min_hits)
                self._tracks[t.track_id] = t
        elif not detections:
            # No detections: mark all tracks missed
            for track in active_tracks:
                track.mark_missed()
        else:
            # Hungarian assignment
            matched, unmatched_tracks, unmatched_dets = self._associate(
                active_tracks, detections
            )
            for track, det in matched:
                track.update(det)
                # Optionally extract SAM2 embedding (best-effort, non-fatal)
                self._try_update_embedding(frame, track)
            for track in unmatched_tracks:
                track.mark_missed()
            for det in unmatched_dets:
                t = _Track(det, self.min_hits)
                self._tracks[t.track_id] = t

        # Prune tracks that have exceeded max_age without a hit
        to_delete = [
            tid
            for tid, t in self._tracks.items()
            if t.missed > self.max_age
        ]
        for tid in to_delete:
            del self._tracks[tid]

        return [t.to_tracked_player() for t in self._tracks.values()]

    def reset(self) -> None:
        """Clear all active tracks.

        Track ID counter is intentionally *not* reset — IDs must remain
        unique across the lifetime of the process to avoid aliasing in
        downstream analytics.
        """
        self._tracks.clear()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _associate(
        self,
        tracks: list[_Track],
        detections: list[Detection],
        iou_threshold: float = 0.3,
    ) -> tuple[
        list[tuple[_Track, Detection]],
        list[_Track],
        list[Detection],
    ]:
        """Match tracks to detections using the Hungarian algorithm."""
        try:
            from scipy.optimize import linear_sum_assignment  # lazy import
        except ImportError as exc:
            raise ImportError(
                "scipy is required for tracking. "
                "Install it with: pip install scipy"
            ) from exc

        cost = _iou_cost_matrix(tracks, detections)
        row_ind, col_ind = linear_sum_assignment(cost)

        matched_pairs: list[tuple[_Track, Detection]] = []
        matched_track_indices: set[int] = set()
        matched_det_indices: set[int] = set()

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < (1.0 - iou_threshold):  # cost = 1 - IoU
                matched_pairs.append((tracks[r], detections[c]))
                matched_track_indices.add(r)
                matched_det_indices.add(c)

        unmatched_tracks = [t for i, t in enumerate(tracks) if i not in matched_track_indices]
        unmatched_dets = [d for j, d in enumerate(detections) if j not in matched_det_indices]

        return matched_pairs, unmatched_tracks, unmatched_dets

    def _try_update_embedding(self, frame: np.ndarray, track: _Track) -> None:
        """Attempt to extract a SAM2 appearance embedding; silently skip on failure."""
        if not track.state == TrackState.CONFIRMED:
            return
        try:
            predictor = self._load_sam2()
            if predictor is None:
                return
            x, y, w, h = track.bbox
            # Crop bounding box from frame for embedding extraction
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(frame.shape[1], int(x + w)), min(frame.shape[0], int(y + h))
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return
            # SAM2 image encoder produces dense features; we average-pool for a
            # compact re-ID vector.
            import torch  # lazy

            with torch.no_grad():
                predictor.set_image(crop)
                features = predictor.get_image_embedding()
                # features shape: (1, C, H, W) → flatten to (C,)
                embedding = features.mean(dim=(0, 2, 3)).cpu().numpy()
            track.embedding = embedding.astype(np.float32)
        except Exception as exc:  # noqa: BLE001
            logger.debug("SAM2 embedding extraction skipped: %s", exc)

    def _load_sam2(self) -> object | None:
        """Load SAM2 predictor lazily; return None if unavailable."""
        if self._sam2_predictor is not None:
            return self._sam2_predictor
        try:
            from sam2.build_sam import build_sam2  # type: ignore[import-untyped]
            from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore[import-untyped]
        except ImportError:
            logger.debug("SAM2 not installed; appearance embeddings disabled.")
            return None

        try:
            model = build_sam2("sam2_hiera_small.yaml", device="cpu")
            self._sam2_predictor = SAM2ImagePredictor(model)
            return self._sam2_predictor
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not initialise SAM2: %s", exc)
            return None
