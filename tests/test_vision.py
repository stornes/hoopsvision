"""Tests for the HoopsVision vision engine.

Covers Detection, TrackedPlayer dataclasses, tracker logic, homography
coordinate mapping, court zone classification, and pipeline initialisation.

All ML models (ultralytics, SAM2) are mocked — no weights required.
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from hoopsvision.vision.detector import Detection
from hoopsvision.vision.tracker import TrackedPlayer, TrackState
from hoopsvision.vision.homography import CourtMapper, CourtZone
from hoopsvision.vision.pipeline import (
    FrameResult,
    ProcessingResult,
    VisionPipeline,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def blank_frame(h: int = 480, w: int = 640) -> np.ndarray:
    """Return a black BGR frame of given dimensions."""
    return np.zeros((h, w, 3), dtype=np.uint8)


def make_detection(
    x: float = 100.0,
    y: float = 200.0,
    w: float = 50.0,
    h: float = 120.0,
    confidence: float = 0.85,
    class_name: str = "player",
    class_id: int = 0,
) -> Detection:
    return Detection(
        bbox=(x, y, w, h),
        confidence=confidence,
        class_name=class_name,
        class_id=class_id,
    )


# ---------------------------------------------------------------------------
# Detection dataclass
# ---------------------------------------------------------------------------


class TestDetection:
    def test_fields_stored_correctly(self) -> None:
        det = make_detection()
        assert det.bbox == (100.0, 200.0, 50.0, 120.0)
        assert det.confidence == pytest.approx(0.85)
        assert det.class_name == "player"
        assert det.class_id == 0

    def test_ball_class(self) -> None:
        det = make_detection(class_name="ball", class_id=1)
        assert det.class_name == "ball"
        assert det.class_id == 1

    def test_referee_class(self) -> None:
        det = make_detection(class_name="referee", class_id=2)
        assert det.class_name == "referee"

    def test_bbox_is_tuple_of_four(self) -> None:
        det = make_detection()
        assert len(det.bbox) == 4

    def test_confidence_range(self) -> None:
        det = make_detection(confidence=0.0)
        assert det.confidence == pytest.approx(0.0)
        det_max = make_detection(confidence=1.0)
        assert det_max.confidence == pytest.approx(1.0)

    def test_detection_equality(self) -> None:
        d1 = make_detection()
        d2 = make_detection()
        assert d1 == d2

    def test_detection_inequality_on_confidence(self) -> None:
        d1 = make_detection(confidence=0.5)
        d2 = make_detection(confidence=0.9)
        assert d1 != d2


# ---------------------------------------------------------------------------
# TrackedPlayer dataclass
# ---------------------------------------------------------------------------


class TestTrackedPlayer:
    def _make_tracked(self, track_id: int = 1) -> TrackedPlayer:
        return TrackedPlayer(
            track_id=track_id,
            bbox=(100.0, 200.0, 50.0, 120.0),
            velocity=(1.5, -0.5),
            age=3,
            hits=2,
            class_name="player",
            state=TrackState.TENTATIVE,
            embedding=None,
        )

    def test_track_id_stored(self) -> None:
        tp = self._make_tracked(track_id=42)
        assert tp.track_id == 42

    def test_velocity_stored(self) -> None:
        tp = self._make_tracked()
        assert tp.velocity == (1.5, -0.5)

    def test_state_tentative(self) -> None:
        tp = self._make_tracked()
        assert tp.state == TrackState.TENTATIVE

    def test_embedding_none_by_default(self) -> None:
        tp = self._make_tracked()
        assert tp.embedding is None

    def test_embedding_numpy_array(self) -> None:
        emb = np.random.rand(256).astype(np.float32)
        tp = TrackedPlayer(
            track_id=1,
            bbox=(0.0, 0.0, 10.0, 20.0),
            velocity=(0.0, 0.0),
            age=1,
            hits=1,
            class_name="player",
            state=TrackState.CONFIRMED,
            embedding=emb,
        )
        assert tp.embedding is not None
        assert tp.embedding.shape == (256,)

    def test_age_and_hits(self) -> None:
        tp = self._make_tracked()
        assert tp.age == 3
        assert tp.hits == 2


# ---------------------------------------------------------------------------
# PlayerTracker — update logic (mocked detector & SAM2)
# ---------------------------------------------------------------------------


class TestPlayerTrackerUpdate:
    @pytest.fixture()
    def tracker(self) -> Any:
        """Return a PlayerTracker with a mocked detector."""
        from hoopsvision.vision.detector import PlayerDetector
        from hoopsvision.vision.tracker import PlayerTracker

        mock_detector = MagicMock(spec=PlayerDetector)
        return PlayerTracker(detector=mock_detector, max_age=5, min_hits=2)

    def test_empty_frame_returns_empty_list(self, tracker: Any) -> None:
        frame = blank_frame()
        result = tracker.update(frame, detections=[])
        assert result == []

    def test_single_detection_creates_tentative_track(self, tracker: Any) -> None:
        frame = blank_frame()
        det = make_detection()
        result = tracker.update(frame, detections=[det])
        assert len(result) == 1
        assert result[0].state == TrackState.TENTATIVE

    def test_track_confirmed_after_min_hits(self, tracker: Any) -> None:
        frame = blank_frame()
        det = make_detection()
        # First two updates: tentative -> confirmed on 2nd hit (min_hits=2)
        tracker.update(frame, detections=[det])
        result = tracker.update(frame, detections=[det])
        confirmed = [t for t in result if t.state == TrackState.CONFIRMED]
        assert len(confirmed) == 1

    def test_track_goes_lost_when_undetected(self, tracker: Any) -> None:
        frame = blank_frame()
        det = make_detection()
        # Establish a confirmed track
        for _ in range(3):
            tracker.update(frame, detections=[det])
        # No detection — track should become LOST eventually
        for _ in range(3):
            tracker.update(frame, detections=[])
        all_states = [t.state for t in tracker._tracks.values()]
        assert TrackState.LOST in all_states or len(tracker._tracks) == 0

    def test_track_deleted_after_max_age(self, tracker: Any) -> None:
        frame = blank_frame()
        det = make_detection()
        tracker.update(frame, detections=[det])
        # Skip max_age+1 frames with no detections
        for _ in range(tracker.max_age + 2):
            tracker.update(frame, detections=[])
        assert len(tracker._tracks) == 0

    def test_reset_clears_all_tracks(self, tracker: Any) -> None:
        frame = blank_frame()
        det = make_detection()
        tracker.update(frame, detections=[det])
        assert len(tracker._tracks) > 0
        tracker.reset()
        assert len(tracker._tracks) == 0

    def test_reset_does_not_reuse_track_ids(self, tracker: Any) -> None:
        """After reset, new tracks must not reuse prior IDs."""
        frame = blank_frame()
        det = make_detection()
        first_result = tracker.update(frame, detections=[det])
        first_id = first_result[0].track_id
        tracker.reset()
        second_result = tracker.update(frame, detections=[det])
        second_id = second_result[0].track_id
        # IDs are monotonically increasing; second must be strictly greater.
        assert second_id > first_id

    def test_two_distinct_detections_create_two_tracks(self, tracker: Any) -> None:
        frame = blank_frame()
        det_a = make_detection(x=50.0, y=50.0)
        det_b = make_detection(x=400.0, y=300.0)
        result = tracker.update(frame, detections=[det_a, det_b])
        assert len(result) == 2
        ids = {t.track_id for t in result}
        assert len(ids) == 2

    def test_track_ids_are_unique_across_updates(self, tracker: Any) -> None:
        """Each distinct detection that creates a new track gets a unique ID."""
        frame = blank_frame()
        # Two non-overlapping detections in the same frame → two tracks with distinct IDs
        det_a = make_detection(x=0.0, y=0.0)
        det_b = make_detection(x=500.0, y=400.0)
        result = tracker.update(frame, detections=[det_a, det_b])
        ids = [t.track_id for t in result]
        assert len(ids) == len(set(ids)), "Track IDs must be unique"


# ---------------------------------------------------------------------------
# CourtMapper — homography & zone classification
# ---------------------------------------------------------------------------


class TestCourtMapper:
    @pytest.fixture()
    def mapper(self) -> CourtMapper:
        return CourtMapper(court_template="nba")

    def test_nba_court_constant_present(self) -> None:
        from hoopsvision.vision.homography import NBA_COURT

        assert "width_ft" in NBA_COURT
        assert "height_ft" in NBA_COURT
        assert NBA_COURT["width_ft"] == pytest.approx(94.0)
        assert NBA_COURT["height_ft"] == pytest.approx(50.0)

    def test_identity_homography_maps_origin(self, mapper: CourtMapper) -> None:
        H = np.eye(3, dtype=np.float64)
        cx, cy = mapper.map_position(0.0, 0.0, H)
        assert cx == pytest.approx(0.0)
        assert cy == pytest.approx(0.0)

    def test_identity_homography_maps_point(self, mapper: CourtMapper) -> None:
        H = np.eye(3, dtype=np.float64)
        cx, cy = mapper.map_position(10.0, 20.0, H)
        assert cx == pytest.approx(10.0)
        assert cy == pytest.approx(20.0)

    def test_translation_homography(self, mapper: CourtMapper) -> None:
        H = np.eye(3, dtype=np.float64)
        H[0, 2] = 5.0   # tx = 5
        H[1, 2] = -3.0  # ty = -3
        cx, cy = mapper.map_position(0.0, 0.0, H)
        assert cx == pytest.approx(5.0)
        assert cy == pytest.approx(-3.0)

    def test_batch_mapping_consistency(self, mapper: CourtMapper) -> None:
        H = np.eye(3, dtype=np.float64)
        points = [(0.0, 0.0), (10.0, 5.0), (47.0, 25.0)]
        batch = mapper.map_positions_batch(points, H)
        assert len(batch) == 3
        for (px, py), (cx, cy) in zip(points, batch):
            assert cx == pytest.approx(px)
            assert cy == pytest.approx(py)

    def test_batch_empty_input(self, mapper: CourtMapper) -> None:
        H = np.eye(3, dtype=np.float64)
        result = mapper.map_positions_batch([], H)
        assert result == []

    def test_compute_homography_with_explicit_keypoints(
        self, mapper: CourtMapper
    ) -> None:
        """compute_homography with 4 corner keypoints returns 3x3 matrix."""
        frame = blank_frame(720, 1280)
        # Supply the four frame corners as keypoints mapping to court corners
        src = [(0.0, 0.0), (1280.0, 0.0), (1280.0, 720.0), (0.0, 720.0)]
        H = mapper.compute_homography(frame, keypoints=src)
        assert H.shape == (3, 3)

    def test_compute_homography_returns_float64(
        self, mapper: CourtMapper
    ) -> None:
        frame = blank_frame()
        src = [(0.0, 0.0), (640.0, 0.0), (640.0, 480.0), (0.0, 480.0)]
        H = mapper.compute_homography(frame, keypoints=src)
        assert H.dtype == np.float64


class TestCourtZoneClassification:
    @pytest.fixture()
    def mapper(self) -> CourtMapper:
        return CourtMapper(court_template="nba")

    def test_paint_zone_near_basket(self, mapper: CourtMapper) -> None:
        # Near the basket (left side): x~4, y~25 (centre lane)
        zone = mapper.classify_zone(4.0, 25.0)
        assert zone == CourtZone.PAINT

    def test_backcourt_zone(self, mapper: CourtMapper) -> None:
        # The centre circle (47, 25) is ~41.75 ft from both baskets —
        # beyond the three-point arc (23.75 ft) from each end → BACKCOURT.
        zone = mapper.classify_zone(47.0, 25.0)
        assert zone == CourtZone.BACKCOURT

    def test_three_point_zone(self, mapper: CourtMapper) -> None:
        # Corner three: x~5, y~3
        zone = mapper.classify_zone(5.0, 3.0)
        assert zone == CourtZone.THREE_POINT

    def test_zone_enum_members_exist(self) -> None:
        assert CourtZone.PAINT
        assert CourtZone.MID_RANGE
        assert CourtZone.THREE_POINT
        assert CourtZone.BACKCOURT


# ---------------------------------------------------------------------------
# VisionPipeline — initialisation
# ---------------------------------------------------------------------------


class TestVisionPipelineInit:
    @pytest.fixture()
    def mock_settings(self) -> Any:
        from hoopsvision.config import Settings

        return Settings(
            DATABASE_URL="postgresql+asyncpg://localhost/test",
            REDIS_URL="redis://localhost:6379/0",
            GPU_ENABLED=False,
        )

    def test_pipeline_initialises_without_error(self, mock_settings: Any) -> None:
        with (
            patch("hoopsvision.vision.detector.PlayerDetector.__init__", return_value=None),
            patch("hoopsvision.vision.tracker.PlayerTracker.__init__", return_value=None),
            patch("hoopsvision.vision.homography.CourtMapper.__init__", return_value=None),
        ):
            pipeline = VisionPipeline(config=mock_settings)
            assert pipeline is not None

    def test_pipeline_has_detector_attribute(self, mock_settings: Any) -> None:
        with (
            patch("hoopsvision.vision.detector.PlayerDetector.__init__", return_value=None),
            patch("hoopsvision.vision.tracker.PlayerTracker.__init__", return_value=None),
            patch("hoopsvision.vision.homography.CourtMapper.__init__", return_value=None),
        ):
            pipeline = VisionPipeline(config=mock_settings)
            assert hasattr(pipeline, "detector")

    def test_pipeline_has_tracker_attribute(self, mock_settings: Any) -> None:
        with (
            patch("hoopsvision.vision.detector.PlayerDetector.__init__", return_value=None),
            patch("hoopsvision.vision.tracker.PlayerTracker.__init__", return_value=None),
            patch("hoopsvision.vision.homography.CourtMapper.__init__", return_value=None),
        ):
            pipeline = VisionPipeline(config=mock_settings)
            assert hasattr(pipeline, "tracker")

    def test_pipeline_has_mapper_attribute(self, mock_settings: Any) -> None:
        with (
            patch("hoopsvision.vision.detector.PlayerDetector.__init__", return_value=None),
            patch("hoopsvision.vision.tracker.PlayerTracker.__init__", return_value=None),
            patch("hoopsvision.vision.homography.CourtMapper.__init__", return_value=None),
        ):
            pipeline = VisionPipeline(config=mock_settings)
            assert hasattr(pipeline, "mapper")


# ---------------------------------------------------------------------------
# ProcessingResult & FrameResult dataclasses
# ---------------------------------------------------------------------------


class TestResultDataclasses:
    def test_processing_result_fields(self) -> None:
        video_id = uuid.uuid4()
        result = ProcessingResult(
            video_id=video_id,
            total_frames=1000,
            players_detected=12,
            processing_time_seconds=45.2,
            fps_achieved=22.1,
        )
        assert result.video_id == video_id
        assert result.total_frames == 1000
        assert result.players_detected == 12
        assert result.processing_time_seconds == pytest.approx(45.2)
        assert result.fps_achieved == pytest.approx(22.1)

    def test_frame_result_fields(self) -> None:
        det = make_detection()
        fr = FrameResult(
            frame_number=42,
            detections=[det],
            tracks=[],
            court_positions=[],
        )
        assert fr.frame_number == 42
        assert len(fr.detections) == 1
        assert fr.tracks == []
        assert fr.court_positions == []
