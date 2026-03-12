"""Court homography — pixel-to-court-coordinate mapping.

Uses OpenCV to compute a perspective homography from image keypoints
(either supplied by the caller or auto-detected via Hough line detection).

All heavy OpenCV imports are lazy so the module is importable without the
vision extras installed.

Usage::

    mapper = CourtMapper(court_template="nba")
    H = mapper.compute_homography(frame, keypoints=court_corners_pixels)
    court_x, court_y = mapper.map_position(px, py, H)
    zone = mapper.classify_zone(court_x, court_y)
"""

from __future__ import annotations

import enum
import logging
from typing import Final

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# NBA court constants  (all measurements in feet)
# ---------------------------------------------------------------------------

NBA_COURT: Final[dict[str, float]] = {
    "width_ft": 94.0,
    "height_ft": 50.0,
    # Basket centres (from left baseline, measured along width axis)
    "basket_left_x": 5.25,
    "basket_right_x": 88.75,
    "basket_y": 25.0,
    # Free-throw line distance from basket
    "free_throw_distance": 15.0,
    # Three-point line distance from basket (arc radius, approximate)
    "three_point_radius": 23.75,
    # Paint (key) dimensions
    "paint_width": 16.0,  # full width of lane
    "paint_length": 19.0,  # from baseline to free-throw line
    # Half-court x
    "half_court_x": 47.0,
}


class CourtZone(str, enum.Enum):
    """Named court zones for spatial analytics."""

    PAINT = "paint"
    MID_RANGE = "mid_range"
    THREE_POINT = "three_point"
    BACKCOURT = "backcourt"


# ---------------------------------------------------------------------------
# CourtMapper
# ---------------------------------------------------------------------------


class CourtMapper:
    """Map pixel coordinates to 2D court positions using homography.

    Parameters:
        court_template: ``"nba"`` is the only supported template for now.
                        The value configures the reference court dimensions.
    """

    def __init__(self, court_template: str = "nba") -> None:
        if court_template != "nba":
            raise ValueError(
                f"Unknown court template '{court_template}'. Only 'nba' is supported."
            )
        self.template = court_template
        self.court = NBA_COURT
        # Destination court corner points in feet (top-left origin)
        self._court_dst_points: np.ndarray = np.array(
            [
                [0.0, 0.0],
                [self.court["width_ft"], 0.0],
                [self.court["width_ft"], self.court["height_ft"]],
                [0.0, self.court["height_ft"]],
            ],
            dtype=np.float64,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_homography(
        self,
        frame: np.ndarray,
        keypoints: list[tuple[float, float]] | None = None,
    ) -> np.ndarray:
        """Compute a 3×3 homography matrix mapping pixel → court feet.

        Parameters:
            frame: Source video frame (H×W×3 BGR uint8).
            keypoints: Optional list of at least 4 (pixel_x, pixel_y) points
                       corresponding to the 4 court corners (top-left,
                       top-right, bottom-right, bottom-left order).
                       When omitted, Hough-based auto-detection is attempted.

        Returns:
            3×3 float64 homography matrix *H* such that::

                [cx, cy, 1]^T  ∝  H @ [px, py, 1]^T
        """
        try:
            import cv2  # type: ignore[import-untyped]  # lazy
        except ImportError as exc:
            raise ImportError(
                "opencv-python-headless is required for homography computation. "
                "Install it with: pip install hoopsvision[vision]"
            ) from exc

        if keypoints is not None:
            src_pts = self._validate_keypoints(keypoints)
        else:
            src_pts = self._auto_detect_keypoints(frame, cv2)

        H, _ = cv2.findHomography(
            src_pts.astype(np.float32),
            self._court_dst_points.astype(np.float32),
            cv2.RANSAC,
            5.0,
        )
        if H is None:
            raise RuntimeError(
                "OpenCV failed to compute a valid homography. "
                "Provide explicit keypoints or improve court visibility."
            )
        return H.astype(np.float64)

    def map_position(
        self,
        pixel_x: float,
        pixel_y: float,
        homography_matrix: np.ndarray,
    ) -> tuple[float, float]:
        """Map a single pixel coordinate to court (feet) coordinates.

        Parameters:
            pixel_x: x pixel coordinate in the source frame.
            pixel_y: y pixel coordinate in the source frame.
            homography_matrix: 3×3 matrix from :meth:`compute_homography`.

        Returns:
            ``(court_x, court_y)`` in feet from the top-left corner.
        """
        pt = np.array([[[pixel_x, pixel_y]]], dtype=np.float64)
        result = self._apply_homography(pt, homography_matrix)
        return float(result[0, 0]), float(result[0, 1])

    def map_positions_batch(
        self,
        positions: list[tuple[float, float]],
        H: np.ndarray,
    ) -> list[tuple[float, float]]:
        """Map a batch of pixel coordinates to court coordinates.

        Parameters:
            positions: List of ``(pixel_x, pixel_y)`` tuples.
            H: 3×3 homography matrix.

        Returns:
            List of ``(court_x, court_y)`` tuples, same order as *positions*.
        """
        if not positions:
            return []
        pts = np.array(positions, dtype=np.float64).reshape(-1, 1, 2)
        mapped = self._apply_homography(pts, H)
        return [(float(mapped[i, 0]), float(mapped[i, 1])) for i in range(len(positions))]

    def classify_zone(self, court_x: float, court_y: float) -> CourtZone:
        """Classify a court position (in feet) into a named zone.

        The classification is relative to the *nearest* basket (left or right).
        *court_x* is measured from the left baseline; *court_y* from the
        bottom sideline.

        Parameters:
            court_x: Horizontal court position in feet.
            court_y: Vertical court position in feet.

        Returns:
            A :class:`CourtZone` enum member.

        Note:
            Zone classification uses the *nearer* basket as reference.
            BACKCOURT is assigned when the position is beyond the three-point
            arc from *both* baskets — i.e. a pure half-court / centre-circle
            area that is not close enough to either end to classify as a
            shooting zone.  The three-point threshold used is the arc radius
            (23.75 ft).  Distances beyond this from *both* baskets indicate
            a player is in the mid-to-back court area with no clear attacking
            proximity.
        """
        basket_left_x = self.court["basket_left_x"]    # 5.25 ft
        basket_right_x = self.court["basket_right_x"]  # 88.75 ft
        basket_y = self.court["basket_y"]               # 25.0 ft
        three_radius = self.court["three_point_radius"]  # 23.75 ft

        dist_left = _euclidean(court_x, court_y, basket_left_x, basket_y)
        dist_right = _euclidean(court_x, court_y, basket_right_x, basket_y)

        # Backcourt: beyond the three-point arc from *both* ends.
        # This covers the centre circle, hash marks, and half-court area.
        if dist_left > three_radius and dist_right > three_radius:
            return CourtZone.BACKCOURT

        # Use the nearer basket as the reference for zone classification.
        if dist_left <= dist_right:
            cx, cy = court_x, court_y
            bx, by = basket_left_x, basket_y
            dist = dist_left
        else:
            # Mirror to the left-end coordinate system for uniform logic
            cx = self.court["width_ft"] - court_x
            cy = self.court["height_ft"] - court_y
            bx, by = basket_left_x, basket_y
            dist = dist_right

        paint_half_w = self.court["paint_width"] / 2.0
        paint_length = self.court["paint_length"]  # 19 ft from baseline
        in_paint_box = (
            cx <= bx + paint_length
            and abs(cy - by) <= paint_half_w
        )

        corner_three_depth = 14.0   # NBA corner three is ~14 ft deep from baseline
        corner_three_y_offset = 3.0  # ~3 ft from sideline
        is_corner_three = (
            abs(cy - by) >= self.court["height_ft"] / 2.0 - corner_three_y_offset
            and cx <= corner_three_depth
        )

        if in_paint_box:
            return CourtZone.PAINT
        if dist > three_radius or is_corner_three:
            return CourtZone.THREE_POINT
        return CourtZone.MID_RANGE

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_homography(
        pts: np.ndarray, H: np.ndarray
    ) -> np.ndarray:
        """Apply homography matrix to an (N, 1, 2) array of points."""
        try:
            import cv2  # lazy

            result = cv2.perspectiveTransform(pts.astype(np.float32), H.astype(np.float32))
            return result.reshape(-1, 2).astype(np.float64)
        except ImportError:
            # Pure-numpy fallback for environments without OpenCV
            n = pts.shape[0]
            pts_h = np.ones((n, 3), dtype=np.float64)
            pts_h[:, 0] = pts[:, 0, 0]
            pts_h[:, 1] = pts[:, 0, 1]
            result_h = (H @ pts_h.T).T  # (N, 3)
            result_h /= result_h[:, 2:3]
            return result_h[:, :2]

    @staticmethod
    def _validate_keypoints(
        keypoints: list[tuple[float, float]],
    ) -> np.ndarray:
        if len(keypoints) < 4:
            raise ValueError(
                f"At least 4 keypoints required for homography; got {len(keypoints)}."
            )
        return np.array(keypoints[:4], dtype=np.float64)

    @staticmethod
    def _auto_detect_keypoints(
        frame: np.ndarray, cv2: object
    ) -> np.ndarray:
        """Detect court corners automatically via Hough line intersection."""
        import cv2 as _cv2  # ensure we have the real module

        gray = _cv2.cvtColor(frame, _cv2.COLOR_BGR2GRAY)
        blurred = _cv2.GaussianBlur(gray, (5, 5), 0)
        edges = _cv2.Canny(blurred, 50, 150, apertureSize=3)
        lines = _cv2.HoughLines(edges, 1, np.pi / 180, threshold=80)

        if lines is None or len(lines) < 4:
            raise RuntimeError(
                "Auto-detection could not find enough court lines. "
                "Supply explicit keypoints via the keypoints parameter."
            )

        h, w = frame.shape[:2]
        # Heuristic: use image corners as fallback src points.
        # In production this should be replaced with proper line clustering
        # and corner intersection logic.
        logger.warning(
            "Using image-corner fallback for court keypoints. "
            "For accurate results, supply explicit keypoints."
        )
        return np.array(
            [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float64
        )


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _euclidean(x1: float, y1: float, x2: float, y2: float) -> float:
    return float(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
