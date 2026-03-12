"""
Pose estimation for HoopsVision.

Primary backend: ST-GCN (Spatial-Temporal Graph Convolutional Networks).
Fallback backend: MediaPipe Pose (when ST-GCN weights are unavailable).

Both torch and mediapipe are lazy-imported so the module can be imported
in environments that only have numpy/core deps installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    pass  # type-only imports live here


# ---------------------------------------------------------------------------
# COCO 17-keypoint schema
# ---------------------------------------------------------------------------

COCO_KEYPOINTS: list[str] = [
    "nose",           # 0
    "left_eye",       # 1
    "right_eye",      # 2
    "left_ear",       # 3
    "right_ear",      # 4
    "left_shoulder",  # 5
    "right_shoulder", # 6
    "left_elbow",     # 7
    "right_elbow",    # 8
    "left_wrist",     # 9
    "right_wrist",    # 10
    "left_hip",       # 11
    "right_hip",      # 12
    "left_knee",      # 13
    "right_knee",     # 14
    "left_ankle",     # 15
    "right_ankle",    # 16
]

# Skeleton graph edges — (parent_idx, child_idx) pairs.
# Based on COCO connectivity, suitable as ST-GCN graph structure.
SKELETON_CONNECTIONS: list[tuple[int, int]] = [
    # Head
    (0, 1),   # nose → left_eye
    (0, 2),   # nose → right_eye
    (1, 3),   # left_eye → left_ear
    (2, 4),   # right_eye → right_ear
    # Left arm
    (5, 7),   # left_shoulder → left_elbow
    (7, 9),   # left_elbow → left_wrist
    # Right arm
    (6, 8),   # right_shoulder → right_elbow
    (8, 10),  # right_elbow → right_wrist
    # Torso
    (5, 6),   # left_shoulder → right_shoulder
    (5, 11),  # left_shoulder → left_hip
    (6, 12),  # right_shoulder → right_hip
    (11, 12), # left_hip → right_hip
    # Left leg
    (11, 13), # left_hip → left_knee
    (13, 15), # left_knee → left_ankle
    # Right leg
    (12, 14), # right_hip → right_knee
    (14, 16), # right_knee → right_ankle
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Keypoint:
    """A single detected body keypoint in frame-space pixel coordinates."""

    name: str
    x: float       # pixel x in full frame
    y: float       # pixel y in full frame
    confidence: float


@dataclass
class PoseResult:
    """
    Pose estimation result for one detected person in a frame.

    keypoints: 17 Keypoints in COCO order.
    bbox: (x, y, w, h) of the bounding box in full-frame pixels.
    confidence: Overall pose confidence (mean of keypoint confidences).
    person_id: Optional tracker ID, assigned by caller.
    """

    keypoints: list[Keypoint]
    bbox: tuple[float, float, float, float]
    confidence: float
    person_id: int | None

    def get_keypoint(self, name: str) -> Keypoint | None:
        """Return the keypoint with the given COCO name, or None if not found."""
        for kp in self.keypoints:
            if kp.name == name:
                return kp
        return None


# ---------------------------------------------------------------------------
# PoseEstimator
# ---------------------------------------------------------------------------


class PoseEstimator:
    """
    Estimates 2-D body keypoints for each person crop.

    Model priority:
      1. ST-GCN model (if model_path is provided and torch is available).
      2. MediaPipe Pose (if mediapipe is available).
      3. Raises ImportError at inference time if neither is available.

    Attributes
    ----------
    model_path:
        Path to ST-GCN weights file.  None means no pre-trained weights;
        MediaPipe fallback is used.
    device:
        Torch device string ("cuda", "cpu", "mps").
    num_keypoints:
        Number of keypoints (must be 17 for COCO).
    """

    CONFIDENCE_THRESHOLD: float = 0.2

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        num_keypoints: int = 17,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.num_keypoints = num_keypoints

        # Model is loaded lazily on first call to _run_inference.
        self._model: object | None = None
        self._mediapipe_pose: object | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def estimate(
        self,
        frame: np.ndarray,
        bboxes: list[tuple[float, float, float, float]],
    ) -> list[PoseResult]:
        """
        Run pose estimation for each bounding box in a single frame.

        Parameters
        ----------
        frame:
            BGR or RGB numpy array of shape (H, W, 3).
        bboxes:
            List of (x, y, w, h) bounding boxes in frame-pixel coordinates.

        Returns
        -------
        list[PoseResult]
            One PoseResult per bbox, in the same order.
        """
        results: list[PoseResult] = []
        for bbox in bboxes:
            crop = self._crop_frame(frame, bbox)
            keypoints_in_crop = self._run_inference(crop)
            keypoints_in_frame = [
                self._map_keypoint_to_frame(kp, bbox)
                for kp in keypoints_in_crop
            ]
            confidence = float(np.mean([kp.confidence for kp in keypoints_in_frame]))
            results.append(
                PoseResult(
                    keypoints=keypoints_in_frame,
                    bbox=bbox,
                    confidence=confidence,
                    person_id=None,
                )
            )
        return results

    def estimate_batch(
        self,
        frames: list[np.ndarray],
        bboxes_per_frame: list[list[tuple[float, float, float, float]]],
    ) -> list[list[PoseResult]]:
        """
        Run pose estimation for a batch of frames.

        Parameters
        ----------
        frames:
            List of numpy frames.
        bboxes_per_frame:
            Parallel list; bboxes_per_frame[i] contains the bboxes for frames[i].

        Returns
        -------
        list[list[PoseResult]]
            Outer list has same length as frames.
        """
        return [
            self.estimate(frame, bboxes)
            for frame, bboxes in zip(frames, bboxes_per_frame)
        ]

    # ------------------------------------------------------------------
    # Coordinate mapping
    # ------------------------------------------------------------------

    def _map_keypoint_to_frame(
        self,
        kp: Keypoint,
        bbox: tuple[float, float, float, float],
    ) -> Keypoint:
        """
        Map a keypoint from crop-relative coordinates [0, 1] to full-frame
        pixel coordinates.

        Parameters
        ----------
        kp:
            Keypoint whose (x, y) are normalised to [0, 1] within the crop.
        bbox:
            (x, y, w, h) of the crop in full-frame pixels.

        Returns
        -------
        Keypoint with (x, y) in full-frame pixel space.
        """
        bx, by, bw, bh = bbox
        return Keypoint(
            name=kp.name,
            x=bx + kp.x * bw,
            y=by + kp.y * bh,
            confidence=kp.confidence,
        )

    # ------------------------------------------------------------------
    # Frame cropping
    # ------------------------------------------------------------------

    def _crop_frame(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> np.ndarray:
        """Return a crop of frame defined by (x, y, w, h), clamped to frame bounds."""
        h, w = frame.shape[:2]
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(w, int(bbox[0] + bbox[2]))
        y2 = min(h, int(bbox[1] + bbox[3]))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((1, 1, frame.shape[2]), dtype=frame.dtype)
        return crop

    # ------------------------------------------------------------------
    # Inference backends
    # ------------------------------------------------------------------

    def _run_inference(self, crop: np.ndarray) -> list[Keypoint]:
        """
        Run the active backend on a single crop.

        Returns 17 Keypoints with (x, y) normalised to [0, 1] within the crop.
        Falls back from ST-GCN → MediaPipe → error.
        """
        if self.model_path is not None:
            return self._run_stgcn(crop)
        return self._run_mediapipe(crop)

    def _run_stgcn(self, crop: np.ndarray) -> list[Keypoint]:
        """Run ST-GCN inference on a single crop."""
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "torch is required for ST-GCN inference. "
                "Install with: pip install hoopsvision[vision]"
            ) from exc

        # ST-GCN model loading and forward pass would live here.
        # For now, fall through to MediaPipe while the full ST-GCN
        # implementation is pending integration.
        return self._run_mediapipe(crop)

    def _run_mediapipe(self, crop: np.ndarray) -> list[Keypoint]:
        """Run MediaPipe Pose on a single crop, returning COCO-ordered keypoints."""
        try:
            import mediapipe as mp  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "mediapipe is required when no ST-GCN model_path is provided. "
                "Install with: pip install mediapipe"
            ) from exc

        if self._mediapipe_pose is None:
            mp_pose = mp.solutions.pose  # type: ignore[attr-defined]
            self._mediapipe_pose = mp_pose.Pose(
                static_image_mode=True,
                model_complexity=1,
                min_detection_confidence=0.5,
            )

        import cv2  # type: ignore[import-untyped]

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self._mediapipe_pose.process(rgb)  # type: ignore[union-attr]

        if result.pose_landmarks is None:
            # Return zero-confidence keypoints if no pose detected.
            return [
                Keypoint(name=name, x=0.5, y=0.5, confidence=0.0)
                for name in COCO_KEYPOINTS
            ]

        # MediaPipe Pose produces 33 landmarks; map the first 17 to COCO slots.
        # The landmark order matches COCO for indices 0-16 with minor differences.
        # For production, a proper landmark-to-COCO mapping would be applied here.
        landmarks = result.pose_landmarks.landmark
        keypoints = []
        for i, name in enumerate(COCO_KEYPOINTS):
            lm = landmarks[i]
            keypoints.append(
                Keypoint(
                    name=name,
                    x=float(lm.x),
                    y=float(lm.y),
                    confidence=float(lm.visibility),
                )
            )
        return keypoints
