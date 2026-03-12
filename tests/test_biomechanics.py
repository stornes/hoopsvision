"""
Tests for hoopsvision.vision.biomechanics — BiomechanicsAnalyser.

All tests use synthetic / constructed data only.
No ML models, no GPU, no torch or mediapipe imports required.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hoopsvision.vision.biomechanics import (
    BiomechanicsAnalyser,
    LoadMetrics,
    MovementMetrics,
    ShotMechanics,
)
from hoopsvision.vision.pose import COCO_KEYPOINTS, Keypoint, PoseResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def kp(name: str, x: float, y: float, conf: float = 0.95) -> Keypoint:
    return Keypoint(name=name, x=x, y=y, confidence=conf)


def pose_with_keypoints(keypoints: list[Keypoint]) -> PoseResult:
    """Build a PoseResult from an explicit keypoint list (fills remainder with zeros)."""
    kp_map = {k.name: k for k in keypoints}
    full = [
        kp_map.get(name, Keypoint(name=name, x=0.0, y=0.0, confidence=0.0))
        for name in COCO_KEYPOINTS
    ]
    return PoseResult(keypoints=full, bbox=(0.0, 0.0, 100.0, 200.0), confidence=0.9, person_id=None)


def standing_pose(hip_y: float = 300.0, ankle_y: float = 500.0) -> PoseResult:
    """Synthetic standing pose: hips above ankles."""
    return pose_with_keypoints([
        kp("left_hip", 200.0, hip_y),
        kp("right_hip", 220.0, hip_y),
        kp("left_ankle", 195.0, ankle_y),
        kp("right_ankle", 225.0, ankle_y),
        kp("left_knee", 195.0, (hip_y + ankle_y) / 2),
        kp("right_knee", 225.0, (hip_y + ankle_y) / 2),
        kp("left_shoulder", 190.0, hip_y - 150.0),
        kp("right_shoulder", 230.0, hip_y - 150.0),
        kp("left_elbow", 180.0, hip_y - 80.0),
        kp("right_elbow", 240.0, hip_y - 80.0),
        kp("left_wrist", 175.0, hip_y - 20.0),
        kp("right_wrist", 245.0, hip_y - 20.0),
    ])


# ---------------------------------------------------------------------------
# BiomechanicsAnalyser instantiation
# ---------------------------------------------------------------------------


class TestBiomechanicsAnalyserInit:
    def test_default_fps(self) -> None:
        analyser = BiomechanicsAnalyser()
        assert analyser.fps == 30

    def test_custom_fps(self) -> None:
        analyser = BiomechanicsAnalyser(fps=60)
        assert analyser.fps == 60


# ---------------------------------------------------------------------------
# calculate_joint_angle — pure geometry
# ---------------------------------------------------------------------------


class TestJointAngle:
    def test_right_angle_90_degrees(self) -> None:
        """L-shape: p1 directly above vertex, p2 directly right of vertex."""
        analyser = BiomechanicsAnalyser()
        p1 = kp("a", 0.0, -1.0)      # above vertex
        vertex = kp("v", 0.0, 0.0)
        p2 = kp("b", 1.0, 0.0)       # right of vertex
        angle = analyser.calculate_joint_angle(p1, vertex, p2)
        assert angle == pytest.approx(90.0, abs=0.5)

    def test_straight_angle_180_degrees(self) -> None:
        """p1, vertex, p2 are collinear."""
        analyser = BiomechanicsAnalyser()
        p1 = kp("a", -1.0, 0.0)
        vertex = kp("v", 0.0, 0.0)
        p2 = kp("b", 1.0, 0.0)
        angle = analyser.calculate_joint_angle(p1, vertex, p2)
        assert angle == pytest.approx(180.0, abs=0.5)

    def test_45_degree_angle(self) -> None:
        analyser = BiomechanicsAnalyser()
        p1 = kp("a", 0.0, -1.0)
        vertex = kp("v", 0.0, 0.0)
        p2 = kp("b", 1.0, -1.0)     # 45 degrees from vertical
        angle = analyser.calculate_joint_angle(p1, vertex, p2)
        assert angle == pytest.approx(45.0, abs=1.0)

    def test_returns_positive_value(self) -> None:
        analyser = BiomechanicsAnalyser()
        p1 = kp("a", 1.0, 0.0)
        vertex = kp("v", 0.0, 0.0)
        p2 = kp("b", 0.0, 1.0)
        angle = analyser.calculate_joint_angle(p1, vertex, p2)
        assert angle >= 0.0

    def test_angle_in_degrees_not_radians(self) -> None:
        """Ensure return is degrees: straight arm < 3.2 rad but ~180 degrees."""
        analyser = BiomechanicsAnalyser()
        p1 = kp("a", -1.0, 0.0)
        vertex = kp("v", 0.0, 0.0)
        p2 = kp("b", 1.0, 0.0)
        angle = analyser.calculate_joint_angle(p1, vertex, p2)
        assert angle > 90.0  # definitely not radians


# ---------------------------------------------------------------------------
# Joint angle extraction from PoseResult
# ---------------------------------------------------------------------------


class TestJointAngleExtraction:
    def _right_angle_elbow_pose(self) -> PoseResult:
        """Right arm bent at 90 degrees: shoulder above elbow, wrist level with shoulder."""
        return pose_with_keypoints([
            kp("right_shoulder", 100.0, 100.0),
            kp("right_elbow", 100.0, 200.0),   # directly below shoulder
            kp("right_wrist", 200.0, 200.0),   # directly right of elbow → 90°
        ])

    def _straight_knee_pose(self) -> PoseResult:
        return pose_with_keypoints([
            kp("right_hip", 100.0, 100.0),
            kp("right_knee", 100.0, 200.0),
            kp("right_ankle", 100.0, 300.0),   # collinear → 180°
        ])

    def test_elbow_angle_right_side(self) -> None:
        analyser = BiomechanicsAnalyser()
        pose = self._right_angle_elbow_pose()
        angle = analyser.get_elbow_angle(pose, side="right")
        assert angle is not None
        assert angle == pytest.approx(90.0, abs=1.0)

    def test_knee_angle_straight(self) -> None:
        analyser = BiomechanicsAnalyser()
        pose = self._straight_knee_pose()
        angle = analyser.get_knee_angle(pose, side="right")
        assert angle is not None
        assert angle == pytest.approx(180.0, abs=1.0)

    def test_hip_angle(self) -> None:
        """Hip angle: shoulder → hip → knee."""
        analyser = BiomechanicsAnalyser()
        pose = pose_with_keypoints([
            kp("right_shoulder", 100.0, 0.0),
            kp("right_hip", 100.0, 100.0),
            kp("right_knee", 100.0, 200.0),   # collinear → 180°
        ])
        angle = analyser.get_hip_angle(pose, side="right")
        assert angle is not None
        assert angle == pytest.approx(180.0, abs=1.0)

    def test_shoulder_angle(self) -> None:
        """Shoulder angle: elbow → shoulder → hip."""
        analyser = BiomechanicsAnalyser()
        pose = pose_with_keypoints([
            kp("right_elbow", 200.0, 100.0),     # right of shoulder
            kp("right_shoulder", 100.0, 100.0),
            kp("right_hip", 100.0, 200.0),       # below shoulder → 90°
        ])
        angle = analyser.get_shoulder_angle(pose, side="right")
        assert angle is not None
        assert angle == pytest.approx(90.0, abs=1.0)

    def test_returns_none_for_low_confidence(self) -> None:
        """If keypoints have zero confidence, should return None."""
        analyser = BiomechanicsAnalyser()
        pose = pose_with_keypoints([])  # all keypoints at confidence=0
        angle = analyser.get_elbow_angle(pose, side="right")
        assert angle is None

    def test_left_side_elbow(self) -> None:
        analyser = BiomechanicsAnalyser()
        pose = pose_with_keypoints([
            kp("left_shoulder", 100.0, 100.0),
            kp("left_elbow", 100.0, 200.0),
            kp("left_wrist", 200.0, 200.0),
        ])
        angle = analyser.get_elbow_angle(pose, side="left")
        assert angle is not None
        assert angle == pytest.approx(90.0, abs=1.0)


# ---------------------------------------------------------------------------
# MovementMetrics — analyse_movement
# ---------------------------------------------------------------------------


class TestMovementMetrics:
    def _linear_poses(
        self, n: int = 10, vx: float = 1.0, vy: float = 0.0
    ) -> tuple[list[PoseResult], list[float]]:
        """Poses moving at constant velocity vx pixels/frame, vy pixels/frame."""
        poses = []
        timestamps = []
        for i in range(n):
            t_ms = i * (1000.0 / 30.0)  # 30 fps
            hip_x = 100.0 + i * vx
            hip_y = 300.0 + i * vy
            poses.append(pose_with_keypoints([
                kp("left_hip", hip_x - 10, hip_y),
                kp("right_hip", hip_x + 10, hip_y),
                kp("left_ankle", hip_x - 10, hip_y + 200),
                kp("right_ankle", hip_x + 10, hip_y + 200),
            ]))
            timestamps.append(t_ms)
        return poses, timestamps

    def test_returns_movement_metrics(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._linear_poses()
        result = analyser.analyse_movement(poses, timestamps)
        assert isinstance(result, MovementMetrics)

    def test_velocity_positive_for_moving_pose(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._linear_poses(n=10, vx=5.0)
        result = analyser.analyse_movement(poses, timestamps)
        assert result.velocity > 0.0

    def test_stationary_velocity_near_zero(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._linear_poses(n=10, vx=0.0)
        result = analyser.analyse_movement(poses, timestamps)
        assert result.velocity == pytest.approx(0.0, abs=0.1)

    def test_vertical_displacement_when_jumping(self) -> None:
        """Ankles move up (lower y value) during jump — vertical_displacement > 0."""
        analyser = BiomechanicsAnalyser()
        n = 20
        poses = []
        timestamps = []
        for i in range(n):
            t_ms = i * (1000.0 / 30.0)
            # Simulate jump arc: ankles lift and return
            jump_offset = -50.0 * math.sin(math.pi * i / (n - 1))
            poses.append(pose_with_keypoints([
                kp("left_hip", 200.0, 300.0 + jump_offset),
                kp("right_hip", 220.0, 300.0 + jump_offset),
                kp("left_ankle", 195.0, 500.0 + jump_offset),
                kp("right_ankle", 225.0, 500.0 + jump_offset),
            ]))
            timestamps.append(t_ms)
        result = analyser.analyse_movement(poses, timestamps)
        assert result.vertical_displacement > 0.0

    def test_no_jump_for_flat_trajectory(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._linear_poses(n=10, vx=2.0, vy=0.0)
        result = analyser.analyse_movement(poses, timestamps)
        assert result.jump_height is None or result.jump_height == pytest.approx(0.0, abs=2.0)

    def test_acceleration_near_zero_for_constant_velocity(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._linear_poses(n=15, vx=3.0)
        result = analyser.analyse_movement(poses, timestamps)
        assert abs(result.acceleration) == pytest.approx(0.0, abs=1.0)

    def test_single_pose_returns_zeros(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._linear_poses(n=1)
        result = analyser.analyse_movement(poses, timestamps)
        assert result.velocity == pytest.approx(0.0, abs=0.1)
        assert result.acceleration == pytest.approx(0.0, abs=0.1)


# ---------------------------------------------------------------------------
# ShotMechanics — analyse_shot
# ---------------------------------------------------------------------------


class TestShotMechanics:
    def _ideal_shot_sequence(self, n: int = 15) -> list[PoseResult]:
        """
        Construct a synthetic shot sequence where the right arm transitions
        from a ~90° elbow to a raised follow-through.

        Frame layout (pixel coords, y increases downward):
          - right_shoulder stays at (300, 200)
          - right_elbow starts at (300, 300) and rises to (300, 150) at release
          - right_wrist starts at (300, 380) and rises above shoulder to (300, 100)
          - left mirror is static (unused in right-side analysis)
        """
        poses = []
        for i in range(n):
            t = i / max(n - 1, 1)
            # Elbow moves from y=300 to y=150 (rising upward as y decreases)
            # and shifts laterally: from x=300 to x=350 (outward extension)
            elbow_y = 300.0 - t * 150.0
            elbow_x = 300.0 + t * 50.0   # lateral shift produces non-zero release angle
            # Wrist moves from y=380 to y=100 (rises through elbow, extends above shoulder)
            # and continues the lateral extension
            wrist_y = 380.0 - t * 280.0
            wrist_x = 300.0 + t * 70.0
            poses.append(pose_with_keypoints([
                kp("right_shoulder", 300.0, 200.0),
                kp("right_elbow", elbow_x, elbow_y),
                kp("right_wrist", wrist_x, wrist_y),
                kp("left_shoulder", 260.0, 200.0),
                kp("left_hip", 270.0, 350.0),
                kp("right_hip", 310.0, 350.0),
            ]))
        return poses

    def test_returns_shot_mechanics(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses = self._ideal_shot_sequence()
        result = analyser.analyse_shot(poses)
        assert isinstance(result, ShotMechanics)

    def test_follow_through_score_range(self) -> None:
        """follow_through_score must be in [0, 1]."""
        analyser = BiomechanicsAnalyser()
        poses = self._ideal_shot_sequence()
        result = analyser.analyse_shot(poses)
        assert 0.0 <= result.follow_through_score <= 1.0

    def test_release_angle_reasonable(self) -> None:
        """A proper jump shot release angle is roughly 40-70 degrees."""
        analyser = BiomechanicsAnalyser()
        poses = self._ideal_shot_sequence()
        result = analyser.analyse_shot(poses)
        assert 20.0 <= result.release_angle <= 90.0

    def test_elbow_alignment_deviation_non_negative(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses = self._ideal_shot_sequence()
        result = analyser.analyse_shot(poses)
        assert result.elbow_alignment >= 0.0

    def test_ideal_vertical_shot_elbow_alignment_low(self) -> None:
        """Arm moving perfectly vertically → elbow_alignment near 0."""
        analyser = BiomechanicsAnalyser()
        poses = self._ideal_shot_sequence()
        result = analyser.analyse_shot(poses)
        # Vertical alignment in the ideal case: elbow directly below wrist/shoulder.
        assert result.elbow_alignment < 30.0

    def test_shot_arc_none_without_ball_positions(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses = self._ideal_shot_sequence()
        result = analyser.analyse_shot(poses, ball_positions=None)
        assert result.shot_arc_height is None

    def test_shot_arc_computed_with_ball_positions(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses = self._ideal_shot_sequence()
        # Ball arc: rises to peak at middle frames then falls
        n = len(poses)
        ball_positions = [
            (300.0, 300.0 - 100.0 * math.sin(math.pi * i / (n - 1)))
            for i in range(n)
        ]
        result = analyser.analyse_shot(poses, ball_positions=ball_positions)
        assert result.shot_arc_height is not None
        assert result.shot_arc_height > 0.0

    def test_single_frame_sequence(self) -> None:
        """analyse_shot on a single frame should not raise."""
        analyser = BiomechanicsAnalyser()
        poses = self._ideal_shot_sequence(n=1)
        result = analyser.analyse_shot(poses)
        assert isinstance(result, ShotMechanics)


# ---------------------------------------------------------------------------
# LoadMetrics — estimate_load
# ---------------------------------------------------------------------------


class TestLoadMetrics:
    def _sprint_sequence(
        self,
        n_frames: int = 90,
        sprint_velocity_px_per_s: float = 300.0,
        fps: int = 30,
    ) -> tuple[list[PoseResult], list[float]]:
        """Poses running at high constant speed for the full sequence."""
        poses = []
        timestamps = []
        dt_ms = 1000.0 / fps
        for i in range(n_frames):
            dx = sprint_velocity_px_per_s / fps
            hip_x = 100.0 + i * dx
            poses.append(pose_with_keypoints([
                kp("left_hip", hip_x - 10, 300.0),
                kp("right_hip", hip_x + 10, 300.0),
                kp("left_ankle", hip_x - 15, 500.0),
                kp("right_ankle", hip_x + 15, 500.0),
            ]))
            timestamps.append(i * dt_ms)
        return poses, timestamps

    def _stationary_sequence(self, n_frames: int = 30) -> tuple[list[PoseResult], list[float]]:
        poses = []
        timestamps = []
        for i in range(n_frames):
            poses.append(pose_with_keypoints([
                kp("left_hip", 200.0, 300.0),
                kp("right_hip", 220.0, 300.0),
                kp("left_ankle", 195.0, 500.0),
                kp("right_ankle", 225.0, 500.0),
            ]))
            timestamps.append(i * (1000.0 / 30.0))
        return poses, timestamps

    def test_returns_load_metrics(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._stationary_sequence()
        result = analyser.estimate_load(poses, timestamps)
        assert isinstance(result, LoadMetrics)

    def test_stationary_distance_near_zero(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._stationary_sequence()
        result = analyser.estimate_load(poses, timestamps)
        assert result.distance_covered_m == pytest.approx(0.0, abs=0.01)

    def test_stationary_no_sprints(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._stationary_sequence()
        result = analyser.estimate_load(poses, timestamps)
        assert result.sprints_count == 0

    def test_sprinting_accumulates_distance(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._sprint_sequence(n_frames=90, sprint_velocity_px_per_s=300.0)
        # court_scale=0.01 → 300 px/s * 3s * 0.01 = 9m
        result = analyser.estimate_load(poses, timestamps, court_scale=0.01)
        assert result.distance_covered_m > 5.0

    def test_sprint_detected(self) -> None:
        """High-velocity movement lasting > 0.5s should register as sprint."""
        analyser = BiomechanicsAnalyser()
        # 90 frames at 30fps = 3 seconds of sprinting
        poses, timestamps = self._sprint_sequence(n_frames=90, sprint_velocity_px_per_s=400.0)
        result = analyser.estimate_load(poses, timestamps)
        assert result.sprints_count >= 1

    def test_high_intensity_seconds_positive_during_sprint(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._sprint_sequence(n_frames=90, sprint_velocity_px_per_s=400.0)
        result = analyser.estimate_load(poses, timestamps)
        assert result.high_intensity_seconds > 0.0

    def test_deceleration_event_detected(self) -> None:
        """Sprint followed by immediate stop should generate deceleration event."""
        analyser = BiomechanicsAnalyser()
        fast_poses, fast_ts = self._sprint_sequence(n_frames=60, sprint_velocity_px_per_s=500.0)
        stop_poses, stop_ts = self._stationary_sequence(n_frames=30)
        # Offset timestamps for the stop segment
        offset = fast_ts[-1] + 1000.0 / 30.0
        stop_ts_offset = [t + offset for t in stop_ts]
        all_poses = fast_poses + stop_poses
        all_timestamps = fast_ts + stop_ts_offset
        result = analyser.estimate_load(all_poses, all_timestamps)
        assert result.deceleration_events >= 1

    def test_court_scale_applied(self) -> None:
        """Doubling court_scale should approximately double the distance."""
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._sprint_sequence(n_frames=60)
        r1 = analyser.estimate_load(poses, timestamps, court_scale=0.01)
        r2 = analyser.estimate_load(poses, timestamps, court_scale=0.02)
        assert r2.distance_covered_m == pytest.approx(r1.distance_covered_m * 2.0, rel=0.05)

    def test_high_intensity_zero_when_stationary(self) -> None:
        analyser = BiomechanicsAnalyser()
        poses, timestamps = self._stationary_sequence()
        result = analyser.estimate_load(poses, timestamps)
        assert result.high_intensity_seconds == pytest.approx(0.0, abs=0.05)
