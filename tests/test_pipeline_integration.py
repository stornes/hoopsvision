"""Integration tests for the HoopsVision vision and analytics pipelines.

Tests data flow between real module instances with mocked ML inference,
verifying that each component correctly consumes the output of the previous one.

No GPU, ML models, PostgreSQL, or Redis required.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from hoopsvision.analytics.coach import CoachAnalytics, LineupUnit, TimeoutPlay
from hoopsvision.analytics.player import (
    PlayType,
    PlayerAnalytics,
    PossessionResult,
)
from hoopsvision.reports.json_export import ExportData, JSONExporter
from hoopsvision.reports.scout import ScoutComparison
from hoopsvision.vision.detector import Detection
from hoopsvision.vision.homography import CourtMapper
from hoopsvision.vision.pose import COCO_KEYPOINTS, Keypoint, PoseResult
from hoopsvision.vision.tracker import PlayerTracker, TrackedPlayer, TrackState


# ---------------------------------------------------------------------------
# Helper: build a mock Settings object
# ---------------------------------------------------------------------------


def _mock_settings() -> Any:
    from hoopsvision.config import Settings

    return Settings(
        DATABASE_URL="postgresql+asyncpg://localhost/test",
        REDIS_URL="redis://localhost:6379/0",
        GPU_ENABLED=False,
    )


# ---------------------------------------------------------------------------
# Test 1: Full frame processing chain
# ---------------------------------------------------------------------------


class TestFullFrameProcessingChain:
    """Verifies the detect → track → map data flow on a single synthetic frame."""

    def test_detections_flow_into_tracker(self, sample_frame, sample_detections):
        """Tracker creates a track for each detection passed to it."""
        mock_detector = MagicMock()
        tracker = PlayerTracker(detector=mock_detector, max_age=30, min_hits=1)

        player_dets = [d for d in sample_detections if d.class_name == "player"]
        tracks = tracker.update(sample_frame, detections=player_dets)

        assert len(tracks) == len(player_dets)
        assert all(isinstance(t, TrackedPlayer) for t in tracks)

    def test_tracks_produce_court_positions_via_homography(
        self, sample_frame, sample_tracks
    ):
        """Homography mapper converts track bbox centres to court coordinates."""
        mapper = CourtMapper(court_template="nba")

        # Explicit keypoints: use frame corners mapping to court corners
        h, w = sample_frame.shape[:2]
        keypoints = [
            (0.0, 0.0), (float(w), 0.0),
            (float(w), float(h)), (0.0, float(h)),
        ]
        H = mapper.compute_homography(sample_frame, keypoints=keypoints)
        assert H.shape == (3, 3)

        # Compute court positions for each track's foot point
        centres = [
            (t.bbox[0] + t.bbox[2] / 2.0, t.bbox[1] + t.bbox[3])
            for t in sample_tracks
        ]
        court_positions = mapper.map_positions_batch(centres, H)

        assert len(court_positions) == len(sample_tracks)
        assert all(len(pos) == 2 for pos in court_positions)
        assert all(isinstance(pos[0], float) for pos in court_positions)

    def test_pose_estimator_receives_track_bboxes(self, sample_frame, sample_tracks):
        """PoseEstimator.estimate is called with bboxes derived from tracks."""
        from hoopsvision.vision.pose import PoseEstimator

        estimator = PoseEstimator(model_path=None)

        bboxes = [t.bbox for t in sample_tracks]
        mock_kps = [
            Keypoint(name=name, x=0.5, y=0.5, confidence=0.7)
            for name in COCO_KEYPOINTS
        ]
        mock_pose = PoseResult(
            keypoints=mock_kps,
            bbox=(0.0, 0.0, 80.0, 180.0),
            confidence=0.7,
            person_id=None,
        )

        with patch.object(estimator, "_run_inference", return_value=mock_kps):
            poses = estimator.estimate(sample_frame, bboxes)

        assert len(poses) == len(sample_tracks)
        assert all(isinstance(p, PoseResult) for p in poses)
        assert all(len(p.keypoints) == 17 for p in poses)

    def test_frame_chain_runs_without_exception(
        self, sample_frame, sample_detections, sample_tracks
    ):
        """Full detect → track → map chain raises no exceptions."""
        mock_detector = MagicMock()
        tracker = PlayerTracker(detector=mock_detector, max_age=30, min_hits=1)
        mapper = CourtMapper(court_template="nba")

        player_dets = [d for d in sample_detections if d.class_name == "player"]

        # Track
        tracks = tracker.update(sample_frame, detections=player_dets)
        assert tracks  # at least one track

        # Map (use identity H to avoid needing real court keypoints)
        H = np.eye(3, dtype=np.float64)
        centres = [
            (t.bbox[0] + t.bbox[2] / 2.0, t.bbox[1] + t.bbox[3])
            for t in tracks
        ]
        court_positions = mapper.map_positions_batch(centres, H)

        assert len(court_positions) == len(tracks)

    def test_detection_class_names_preserved_through_tracker(
        self, sample_frame, sample_detections
    ):
        """TrackedPlayer.class_name matches the source Detection.class_name."""
        mock_detector = MagicMock()
        tracker = PlayerTracker(detector=mock_detector, max_age=30, min_hits=1)

        player_dets = [d for d in sample_detections if d.class_name == "player"]
        tracks = tracker.update(sample_frame, detections=player_dets)

        for track in tracks:
            assert track.class_name == "player"


# ---------------------------------------------------------------------------
# Test 2: Video processing pipeline
# ---------------------------------------------------------------------------


class TestVideoProcessingPipeline:
    """Verifies VisionPipeline.process_video() processes frames and reports stats."""

    def _make_pipeline(self) -> Any:
        from hoopsvision.vision.pipeline import VisionPipeline

        settings = _mock_settings()
        with (
            patch("hoopsvision.vision.detector.PlayerDetector.__init__", return_value=None),
            patch("hoopsvision.vision.tracker.PlayerTracker.__init__", return_value=None),
            patch("hoopsvision.vision.homography.CourtMapper.__init__", return_value=None),
        ):
            pipeline = VisionPipeline(config=settings)

        # Attach real-ish mock components
        pipeline.detector = MagicMock()
        pipeline.detector.detect.return_value = [
            Detection(bbox=(100.0, 200.0, 60.0, 150.0), confidence=0.9,
                      class_name="player", class_id=0)
        ]

        pipeline.tracker = MagicMock()
        pipeline.tracker.reset.return_value = None
        pipeline.tracker.update.return_value = [
            TrackedPlayer(
                track_id=1, bbox=(100.0, 200.0, 60.0, 150.0),
                velocity=(0.0, 0.0), age=1, hits=1,
                class_name="player", state=TrackState.CONFIRMED,
            )
        ]

        pipeline.mapper = MagicMock()
        pipeline.mapper.compute_homography.return_value = np.eye(3, dtype=np.float64)
        pipeline.mapper.map_positions_batch.return_value = [(47.0, 25.0)]

        pipeline._homography = None
        return pipeline

    def test_process_video_returns_processing_result(self, sample_video_path):
        """process_video() returns a ProcessingResult with non-zero frame count."""
        from hoopsvision.vision.pipeline import ProcessingResult

        pipeline = self._make_pipeline()
        result = pipeline.process_video(str(sample_video_path))

        assert isinstance(result, ProcessingResult)
        assert result.total_frames > 0

    def test_process_video_frame_count_matches_video(self, sample_video_path):
        """ProcessingResult.total_frames equals the number of frames written."""
        pipeline = self._make_pipeline()
        result = pipeline.process_video(str(sample_video_path))

        # The test video has 10 frames; some codecs may drop one
        assert 9 <= result.total_frames <= 11

    def test_process_video_invokes_callback(self, sample_video_path):
        """Progress callback is invoked at least once during processing."""
        pipeline = self._make_pipeline()

        callback_calls: list[tuple[int, int]] = []

        def progress_cb(current: int, total: int) -> None:
            callback_calls.append((current, total))

        pipeline.process_video(str(sample_video_path), callback=progress_cb)

        assert len(callback_calls) > 0

    def test_process_video_callback_counts_increase(self, sample_video_path):
        """Callback current frame count increases monotonically."""
        pipeline = self._make_pipeline()
        frame_counts: list[int] = []

        def progress_cb(current: int, total: int) -> None:
            frame_counts.append(current)

        pipeline.process_video(str(sample_video_path), callback=progress_cb)

        assert frame_counts == sorted(frame_counts)

    def test_process_video_detector_called_per_frame(self, sample_video_path):
        """detector.detect is called once per frame."""
        pipeline = self._make_pipeline()
        result = pipeline.process_video(str(sample_video_path))

        # One detect call per frame
        assert pipeline.detector.detect.call_count == result.total_frames

    def test_process_video_fps_achieved_is_positive(self, sample_video_path):
        """fps_achieved in ProcessingResult is a positive float."""
        pipeline = self._make_pipeline()
        result = pipeline.process_video(str(sample_video_path))

        assert result.fps_achieved > 0.0

    def test_process_frame_returns_frame_result(self, sample_frame):
        """process_frame() returns a FrameResult with matching frame_number."""
        from hoopsvision.vision.pipeline import FrameResult

        pipeline = self._make_pipeline()
        pipeline._homography = np.eye(3, dtype=np.float64)

        result = pipeline.process_frame(sample_frame, frame_number=42)

        assert isinstance(result, FrameResult)
        assert result.frame_number == 42


# ---------------------------------------------------------------------------
# Test 3: Analytics pipeline
# ---------------------------------------------------------------------------


class TestAnalyticsPipeline:
    """Verifies PlayerAnalytics and CoachAnalytics produce correct outputs
    when fed tracking data and play events."""

    def test_shot_load_from_tracking_data(self, sample_tracks):
        """Shot load computed from court positions stays in [0, 100]."""
        analytics = PlayerAnalytics(fps=30)

        # Simulate 90 frames of tracking data (3 seconds at 30fps)
        n = 90
        positions = [(10.0 + i * 0.5, 25.0) for i in range(n)]
        timestamps = [i * 33.3 for i in range(n)]

        load = analytics.calculate_shot_load(
            positions, timestamps, shot_frame=n - 1, window_seconds=3.0
        )

        assert isinstance(load, float)
        assert 0.0 <= load <= 100.0

    def test_defensive_gravity_with_multiple_defenders(self):
        """Defensive gravity computed from 5 defender positions stays in [0, 100]."""
        analytics = PlayerAnalytics(fps=30)

        player_positions = [(25.0, 25.0)] * 20
        # Mix of close and far defenders
        defender_positions = [
            [(30.0, 28.0), (32.0, 22.0), (28.0, 27.0), (35.0, 25.0), (40.0, 20.0)]
        ] * 20

        gravity = analytics.calculate_defensive_gravity(
            player_positions, defender_positions
        )

        assert isinstance(gravity, float)
        assert 0.0 <= gravity <= 100.0

    def test_ppp_by_play_type_populated(self, sample_possessions):
        """PPP dict contains entries for all play types present in sample_possessions."""
        analytics = PlayerAnalytics(fps=30)
        ppp = analytics.calculate_ppp(sample_possessions)

        # sample_possessions contains ISO, PNR, TRANSITION, SPOT_UP
        assert PlayType.ISOLATION in ppp
        assert PlayType.PICK_AND_ROLL in ppp
        assert PlayType.TRANSITION in ppp
        assert PlayType.SPOT_UP in ppp

    def test_ppp_values_are_non_negative_floats(self, sample_possessions):
        """All PPP values are >= 0 floats."""
        analytics = PlayerAnalytics(fps=30)
        ppp = analytics.calculate_ppp(sample_possessions)

        for play_type, value in ppp.items():
            assert isinstance(value, float), f"PPP for {play_type} is not float"
            assert value >= 0.0, f"PPP for {play_type} is negative"

    def test_ato_efficiency_in_valid_range(self, sample_timeout_plays):
        """ATO efficiency is in [0.0, 1.0]."""
        analytics = CoachAnalytics()
        efficiency = analytics.calculate_ato_efficiency(sample_timeout_plays)

        assert isinstance(efficiency, float)
        assert 0.0 <= efficiency <= 1.0

    def test_ato_ppp_matches_manual_calculation(self, sample_timeout_plays):
        """ATO PPP equals sum(points) / count(plays)."""
        analytics = CoachAnalytics()
        ppp = analytics.calculate_ato_ppp(sample_timeout_plays)

        total_points = sum(tp.points_scored for tp in sample_timeout_plays)
        expected = total_points / len(sample_timeout_plays)

        assert ppp == pytest.approx(expected, rel=1e-6)

    def test_optimal_lineups_sorted_by_plus_minus(self, sample_lineups):
        """find_optimal_lineups returns lineups in descending adjusted plus-minus order."""
        analytics = CoachAnalytics()
        optimal = analytics.find_optimal_lineups(sample_lineups, min_minutes=5.0)

        apm = analytics.calculate_adjusted_plus_minus(optimal)
        apm_values = [apm[lu.player_ids] for lu in optimal]

        assert apm_values == sorted(apm_values, reverse=True)

    def test_coach_summary_structure(self, sample_timeout_plays, sample_lineups):
        """CoachSummary contains all expected fields with valid types."""
        analytics = CoachAnalytics()
        play_events = [
            {"event_type": "transition", "points": 2},
            {"event_type": "isolation", "points": 0},
            {"event_type": "pick_and_roll", "points": 2},
        ]

        summary = analytics.generate_summary(
            "Test Coach", sample_timeout_plays, sample_lineups, play_events
        )

        assert summary.coach_name == "Test Coach"
        assert 0.0 <= summary.ato_efficiency <= 1.0
        assert summary.ato_ppp >= 0.0
        assert isinstance(summary.best_lineups, list)
        assert isinstance(summary.offensive_sets, list)
        assert isinstance(summary.defensive_schemes, list)


# ---------------------------------------------------------------------------
# Test 4: Report generation pipeline
# ---------------------------------------------------------------------------


class TestReportGenerationPipeline:
    """Verifies that PDF and JSON reports are generated from synthetic data."""

    def _make_report_data(self) -> Any:
        from hoopsvision.reports.pdf import ReportData

        return ReportData(
            title="Integration Test Report",
            date="2026-03-12",
            video_info={
                "source": "test_clip.mp4",
                "duration": "10s",
                "fps": 30,
                "resolution": "1920x1080",
            },
            player_summaries=[
                {
                    "name": "Player A",
                    "minutes_played": 24.5,
                    "shot_load_avg": 42.0,
                    "defensive_gravity": 55.0,
                    "ppp_overall": 1.12,
                    "shots": [
                        {"x": 5.0, "y": 7.0, "made": True},
                        {"x": 8.0, "y": 3.0, "made": False},
                    ],
                },
                {
                    "name": "Player B",
                    "minutes_played": 31.0,
                    "shot_load_avg": 38.0,
                    "defensive_gravity": 71.0,
                    "ppp_overall": 0.98,
                    "shots": [
                        {"x": 12.0, "y": 10.0, "made": False},
                    ],
                },
            ],
            coach_summary={
                "ato_efficiency": 0.67,
                "ato_ppp": 1.33,
                "best_lineup": "P1+P2+P3+P4+P5",
            },
            play_events=[
                {"timestamp": 12.5, "event_type": "shot", "players_involved": ["Player A"]},
                {"timestamp": 45.2, "event_type": "turnover", "players_involved": ["Player B"]},
                {"timestamp": 78.1, "event_type": "fast_break", "players_involved": []},
            ],
            metadata={"generated_by": "integration_test", "version": "0.1.0"},
        )

    def test_pdf_report_file_created(self, tmp_path: Path):
        """PDFReportGenerator.generate() writes a PDF file to the output path."""
        from hoopsvision.reports.pdf import PDFReportGenerator

        output_path = str(tmp_path / "test_report.pdf")
        generator = PDFReportGenerator(
            output_dir=str(tmp_path), template="default"
        )
        data = self._make_report_data()

        result_path = generator.generate(data, output_path=output_path)

        assert Path(result_path).exists()
        assert Path(result_path).stat().st_size > 0

    def test_pdf_report_is_valid_pdf_bytes(self, tmp_path: Path):
        """Generated PDF starts with the %PDF- magic bytes."""
        from hoopsvision.reports.pdf import PDFReportGenerator

        output_path = str(tmp_path / "test_report.pdf")
        generator = PDFReportGenerator(output_dir=str(tmp_path))
        data = self._make_report_data()
        generator.generate(data, output_path=output_path)

        with open(output_path, "rb") as f:
            header = f.read(5)
        assert header == b"%PDF-"

    def test_json_export_file_created(self, tmp_path: Path):
        """JSONExporter.export() writes a file to the output path."""
        exporter = JSONExporter(pretty=True)
        export_data = ExportData(
            video_id=str(uuid.uuid4()),
            source="test_clip.mp4",
            duration=10.0,
            frames_processed=10,
            fps=30.0,
            players=[{"player_id": "p1", "name": "Player A"}],
            events=[{"timestamp_ms": 1000.0, "event_type": "shot"}],
            coach_metrics={"ato_efficiency": 0.67},
            model_versions={"detector": "yolov10n", "tracker": "iou+sam2"},
        )

        output_path = str(tmp_path / "export.json")
        result_path = exporter.export(export_data, output_path=output_path)

        assert Path(result_path).exists()
        assert Path(result_path).stat().st_size > 0

    def test_json_export_is_valid_json(self, tmp_path: Path):
        """JSON output parses without error."""
        exporter = JSONExporter(pretty=True)
        export_data = ExportData(
            video_id=str(uuid.uuid4()),
            source="test_clip.mp4",
            duration=10.0,
            frames_processed=10,
            fps=30.0,
            players=[],
            events=[],
            coach_metrics=None,
            model_versions={},
        )

        output_path = str(tmp_path / "export.json")
        exporter.export(export_data, output_path=output_path)

        with open(output_path, encoding="utf-8") as f:
            parsed = json.load(f)

        assert isinstance(parsed, dict)

    def test_json_export_contains_required_keys(self, tmp_path: Path):
        """Exported JSON contains video_id, players, and events keys."""
        exporter = JSONExporter(pretty=True)
        export_data = ExportData(
            video_id="vid-001",
            source="test.mp4",
            duration=5.0,
            frames_processed=5,
            fps=30.0,
            players=[{"player_id": "p1"}],
            events=[{"event_type": "shot"}],
            coach_metrics=None,
            model_versions={},
        )

        output_path = str(tmp_path / "export.json")
        exporter.export(export_data, output_path=output_path)

        with open(output_path, encoding="utf-8") as f:
            parsed = json.load(f)

        assert "video_id" in parsed
        assert "players" in parsed
        assert "events" in parsed

    def test_json_exporter_handles_numpy_types(self, tmp_path: Path):
        """HoopsVisionJSONEncoder serialises numpy scalars and arrays."""
        from hoopsvision.reports.json_export import HoopsVisionJSONEncoder

        data = {
            "array": np.array([1.0, 2.0, 3.0]),
            "int_val": np.int64(42),
            "float_val": np.float32(3.14),
            "uuid_val": uuid.uuid4(),
        }

        serialised = json.dumps(data, cls=HoopsVisionJSONEncoder)
        parsed = json.loads(serialised)

        assert parsed["array"] == [1.0, 2.0, 3.0]
        assert parsed["int_val"] == 42
        assert abs(parsed["float_val"] - 3.14) < 0.01
        assert isinstance(parsed["uuid_val"], str)

    def test_scout_comparison_produces_result(self):
        """ScoutComparison.compare_players returns a ComparisonResult."""
        from hoopsvision.reports.scout import ComparisonResult

        scout = ScoutComparison()
        players = [
            {
                "name": "Player A",
                "minutes_played": 32.0,
                "points": 24.0,
                "shot_load_avg": 45.0,
                "defensive_gravity": 60.0,
                "ppp_overall": 1.15,
            },
            {
                "name": "Player B",
                "minutes_played": 28.0,
                "points": 18.0,
                "shot_load_avg": 38.0,
                "defensive_gravity": 72.0,
                "ppp_overall": 0.98,
            },
        ]

        result = scout.compare_players(players)

        assert isinstance(result, ComparisonResult)
        assert len(result.entities) == 2
        assert len(result.metrics) > 0
        assert len(result.values) > 0
        assert len(result.advantages) > 0
        assert isinstance(result.summary, str)
        assert len(result.summary) > 0

    def test_scout_comparison_advantages_correct(self):
        """Advantage index points to the entity with the higher metric value."""
        scout = ScoutComparison()
        players = [
            {"name": "A", "ppp_overall": 1.5},
            {"name": "B", "ppp_overall": 0.8},
        ]

        result = scout.compare_players(players, metrics=["ppp_overall"])

        # Player A has higher ppp_overall → advantage index = 0
        assert result.advantages["ppp_overall"] == 0


# ---------------------------------------------------------------------------
# Test 5: Full end-to-end pipeline
# ---------------------------------------------------------------------------


class TestFullEndToEndPipeline:
    """Simulates the complete HoopsVision workflow from video through reports."""

    def test_full_pipeline_produces_pdf_and_json(
        self, tmp_path: Path, sample_possessions, sample_timeout_plays, sample_lineups
    ):
        """Mock video processing output → analytics → PDF + JSON reports all succeed."""
        from hoopsvision.reports.json_export import ExportData, JSONExporter
        from hoopsvision.reports.pdf import PDFReportGenerator, ReportData

        # Step 1: Simulate processing result (normally from VisionPipeline)
        video_id = str(uuid.uuid4())
        mock_processing = {
            "video_id": video_id,
            "total_frames": 300,
            "fps": 30.0,
            "duration": 10.0,
        }

        # Step 2: Run analytics
        player_analytics = PlayerAnalytics(fps=30)
        coach_analytics = CoachAnalytics()

        positions = [(10.0 + i * 0.3, 25.0 + i * 0.1) for i in range(300)]
        timestamps = [i * 33.3 for i in range(300)]

        shot_load = player_analytics.calculate_shot_load(
            positions, timestamps, shot_frame=299, window_seconds=5.0
        )
        ppp = player_analytics.calculate_ppp(sample_possessions)
        ato_efficiency = coach_analytics.calculate_ato_efficiency(sample_timeout_plays)

        # Step 3: Assemble report data
        player_summary = {
            "name": "Test Player",
            "minutes_played": 24.0,
            "shot_load_avg": float(shot_load),
            "defensive_gravity": 55.0,
            "ppp_overall": float(list(ppp.values())[0]) if ppp else 0.0,
        }

        # Step 4a: Generate PDF
        pdf_path = str(tmp_path / "final_report.pdf")
        report_data = ReportData(
            title="E2E Test Game Report",
            date="2026-03-12",
            video_info=mock_processing,
            player_summaries=[player_summary],
            coach_summary={"ato_efficiency": ato_efficiency},
            play_events=[
                {"timestamp": 5.0, "event_type": "shot"},
            ],
        )
        pdf_gen = PDFReportGenerator(output_dir=str(tmp_path))
        pdf_gen.generate(report_data, output_path=pdf_path)

        assert Path(pdf_path).exists()
        assert Path(pdf_path).stat().st_size > 100

        # Step 4b: Generate JSON
        json_path = str(tmp_path / "final_export.json")
        export_data = ExportData(
            video_id=video_id,
            source="test.mp4",
            duration=mock_processing["duration"],
            frames_processed=mock_processing["total_frames"],
            fps=mock_processing["fps"],
            players=[player_summary],
            events=[{"timestamp_ms": 5000.0, "event_type": "shot"}],
            coach_metrics={"ato_efficiency": ato_efficiency},
            model_versions={"detector": "yolov10n"},
        )
        JSONExporter().export(export_data, output_path=json_path)

        assert Path(json_path).exists()
        assert Path(json_path).stat().st_size > 10

        # Step 5: Verify JSON chain integrity
        with open(json_path, encoding="utf-8") as f:
            exported = json.load(f)

        assert exported["video_id"] == video_id
        assert len(exported["players"]) == 1
        assert exported["players"][0]["name"] == "Test Player"

    def test_analytics_values_are_consistent_with_inputs(self, sample_possessions):
        """PPP values computed from sample_possessions are arithmetically correct."""
        analytics = PlayerAnalytics(fps=30)
        ppp = analytics.calculate_ppp(sample_possessions)

        # Verify TRANSITION PPP manually:
        # sample_possessions has TRANSITION: [3, 2] → PPP = 5/2 = 2.5
        assert ppp[PlayType.TRANSITION] == pytest.approx(2.5, rel=1e-4)

        # Verify ISOLATION PPP: [0, 2] → PPP = 2/2 = 1.0
        assert ppp[PlayType.ISOLATION] == pytest.approx(1.0, rel=1e-4)

    def test_total_points_consistency(self, sample_possessions):
        """Total points from all possessions equals sum of individual scores."""
        analytics = PlayerAnalytics(fps=30)

        mock_metrics = MagicMock()
        mock_metrics.shot_load = 30.0
        mock_metrics.defensive_gravity = 50.0
        mock_metrics.minutes_played = 25.0
        mock_metrics.ppp_isolation = None
        mock_metrics.ppp_pnr = None
        mock_metrics.ppp_transition = None

        summary = analytics.generate_summary(
            "p1", "Test Player", mock_metrics, sample_possessions
        )

        expected_total = sum(p.points_scored for p in sample_possessions)
        assert summary.total_points == expected_total
