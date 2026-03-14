"""Player, ball and referee detection via YOLOv10 (ultralytics).

All heavy ML imports (ultralytics, torch) are lazy — loaded only when
a model is first used — so the module is importable without the vision
extras installed.

Usage::

    detector = PlayerDetector(model_path="/weights/yolov10n.pt", device="cuda")
    detections = detector.detect(frame)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    pass  # kept for future typing imports that stay at module level

logger = logging.getLogger(__name__)

# Default YOLO model to download when no model_path is supplied.
_DEFAULT_MODEL = "yolov10n.pt"

# Class-ID mapping used by the fine-tuned basketball YOLO weights.
# The detector still returns raw class_id so callers can interpret as needed.
_CLASS_NAMES: dict[int, str] = {
    0: "ball",
    1: "hoop",
    2: "period",
    3: "player",
    4: "referee",  # The dataset has it as "Ref", but we map it to "referee" for consistency with existing code
    5: "shot_clock",
    6: "team_name",
    7: "team_points",
    8: "time_remaining",
}


@dataclass(frozen=True)
class Detection:
    """A single object detection result.

    Attributes:
        bbox: (x, y, w, h) in pixel coordinates of the source frame.
              x, y are the top-left corner; w, h are width and height.
        confidence: Detection confidence in [0, 1].
        class_name: Human-readable label (e.g. "player", "ball", "referee").
        class_id: Integer class index from the model.
    """

    bbox: tuple[float, float, float, float]
    confidence: float
    class_name: str
    class_id: int


class PlayerDetector:
    """Detect players, the ball, and referees in basketball video frames.

    Parameters:
        model_path: Path to YOLO weights file.  If *None* the model is
                    auto-downloaded via ultralytics to ``~/.hoopsvision/models``.
        device: Torch device string.  Falls back to ``"cpu"`` automatically if
                CUDA is unavailable.
        confidence_threshold: Detections below this score are discarded.
    """

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        confidence_threshold: float = 0.5,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self._model_path = model_path
        self._device = self._resolve_device(device)
        self._model: object | None = None  # loaded lazily

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run detection on a single BGR frame.

        Parameters:
            frame: H×W×3 uint8 numpy array (OpenCV BGR).

        Returns:
            List of :class:`Detection` objects above the confidence threshold.
        """
        model = self._load_model()
        results = model(frame, verbose=False)  # type: ignore[operator]
        return self._parse_results(results)

    def detect_batch(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        """Run detection on a batch of frames.

        Parameters:
            frames: List of H×W×3 uint8 numpy arrays.

        Returns:
            One list of :class:`Detection` objects per input frame,
            in the same order as *frames*.
        """
        if not frames:
            return []
        model = self._load_model()
        results = model(frames, verbose=False)  # type: ignore[operator]
        return [self._parse_results([r]) for r in results]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_device(self, requested: str) -> str:
        """Return *requested* if CUDA is available, otherwise ``"cpu"``."""
        if requested == "cpu":
            return "cpu"
        try:
            import torch  # lazy import

            if torch.cuda.is_available():
                return requested
            logger.warning(
                "CUDA unavailable — falling back to CPU for detection."
            )
            return "cpu"
        except ImportError:
            logger.warning(
                "torch not installed — falling back to CPU for detection."
            )
            return "cpu"

    def _load_model(self) -> object:
        """Return the cached model, loading it on first call."""
        if self._model is not None:
            return self._model

        try:
            from ultralytics import YOLO  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for player detection. "
                "Install it with: pip install hoopsvision[vision]"
            ) from exc

        model_path = self._resolve_model_path()
        logger.info("Loading YOLO model from %s on device %s", model_path, self._device)
        model = YOLO(str(model_path))
        model.to(self._device)
        self._model = model
        return self._model

    def _resolve_model_path(self) -> Path:
        """Return a :class:`Path` to the weights file.

        If *model_path* was supplied at construction time, use it directly.
        Otherwise fall back to ``~/.hoopsvision/models/<default>``.  YOLO
        will download the file automatically on first use if absent.
        """
        if self._model_path:
            return Path(self._model_path)
        default_dir = Path.home() / ".hoopsvision" / "models"
        default_dir.mkdir(parents=True, exist_ok=True)
        return default_dir / _DEFAULT_MODEL

    def _parse_results(self, results: object) -> list[Detection]:
        """Convert ultralytics result objects to :class:`Detection` list."""
        detections: list[Detection] = []
        # ``results`` is an iterable of ultralytics Results objects.
        for result in results:  # type: ignore[union-attr]
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                conf = float(box.conf[0])
                if conf < self.confidence_threshold:
                    continue
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                w = x2 - x1
                h = y2 - y1
                detections.append(
                    Detection(
                        bbox=(float(x1), float(y1), float(w), float(h)),
                        confidence=conf,
                        class_name=_CLASS_NAMES.get(cls_id, f"class_{cls_id}"),
                        class_id=cls_id,
                    )
                )
        return detections
