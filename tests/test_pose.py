"""
Tests for hoopsvision.vision.pose — PoseEstimator, Keypoint, PoseResult.

All tests use synthetic data only.  No ML models or GPU required.
Torch and MediaPipe imports are lazy inside the implementation; these tests
exercise only the pure-Python / pure-numpy surface of the module.
"""

from __future__ import annotations

import numpy as np
import pytest

from hoopsvision.vision.pose import (
    COCO_KEYPOINTS,
    SKELETON_CONNECTIONS,
    Keypoint,
    PoseEstimator,
    PoseResult,
)


# ---------------------------------------------------------------------------
# COCO_KEYPOINTS constant
# ---------------------------------------------------------------------------


class TestCOCOKeypoints:
    def test_has_17_entries(self) -> None:
        assert len(COCO_KEYPOINTS) == 17

    def test_all_strings(self) -> None:
        assert all(isinstance(name, str) for name in COCO_KEYPOINTS)

    def test_expected_names_present(self) -> None:
        expected = {
            "nose",
            "left_eye",
            "right_eye",
            "left_ear",
            "right_ear",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        }
        assert set(COCO_KEYPOINTS) == expected

    def test_no_duplicates(self) -> None:
        assert len(COCO_KEYPOINTS) == len(set(COCO_KEYPOINTS))


# ---------------------------------------------------------------------------
# SKELETON_CONNECTIONS constant
# ---------------------------------------------------------------------------


class TestSkeletonConnections:
    def test_is_list_of_pairs(self) -> None:
        assert isinstance(SKELETON_CONNECTIONS, list)
        for pair in SKELETON_CONNECTIONS:
            assert len(pair) == 2, f"Expected 2-tuple, got {pair}"

    def test_all_indices_valid(self) -> None:
        n = len(COCO_KEYPOINTS)
        for a, b in SKELETON_CONNECTIONS:
            assert 0 <= a < n, f"Index {a} out of range (0-{n-1})"
            assert 0 <= b < n, f"Index {b} out of range (0-{n-1})"

    def test_no_self_connections(self) -> None:
        for a, b in SKELETON_CONNECTIONS:
            assert a != b, f"Self-connection at index {a}"

    def test_at_least_15_connections(self) -> None:
        # A reasonable skeleton for 17 joints has at least 15 edges.
        assert len(SKELETON_CONNECTIONS) >= 15

    def test_spine_connected(self) -> None:
        # Left hip (11) and left shoulder (5) should be connected — spine.
        left_hip_idx = COCO_KEYPOINTS.index("left_hip")
        left_shoulder_idx = COCO_KEYPOINTS.index("left_shoulder")
        pairs_set = {(min(a, b), max(a, b)) for a, b in SKELETON_CONNECTIONS}
        assert (min(left_hip_idx, left_shoulder_idx), max(left_hip_idx, left_shoulder_idx)) in pairs_set

    def test_right_arm_connected(self) -> None:
        # Right shoulder (6) → right elbow (8) → right wrist (10)
        rs = COCO_KEYPOINTS.index("right_shoulder")
        re = COCO_KEYPOINTS.index("right_elbow")
        rw = COCO_KEYPOINTS.index("right_wrist")
        pairs_set = {(min(a, b), max(a, b)) for a, b in SKELETON_CONNECTIONS}
        assert (min(rs, re), max(rs, re)) in pairs_set
        assert (min(re, rw), max(re, rw)) in pairs_set


# ---------------------------------------------------------------------------
# Keypoint dataclass
# ---------------------------------------------------------------------------


class TestKeypoint:
    def test_construction(self) -> None:
        kp = Keypoint(name="left_knee", x=0.42, y=0.71, confidence=0.93)
        assert kp.name == "left_knee"
        assert kp.x == pytest.approx(0.42)
        assert kp.y == pytest.approx(0.71)
        assert kp.confidence == pytest.approx(0.93)

    def test_defaults_if_any(self) -> None:
        # All fields are required — this test documents that.
        with pytest.raises(TypeError):
            Keypoint()  # type: ignore[call-arg]

    def test_equality(self) -> None:
        kp1 = Keypoint(name="nose", x=0.5, y=0.1, confidence=0.99)
        kp2 = Keypoint(name="nose", x=0.5, y=0.1, confidence=0.99)
        assert kp1 == kp2

    def test_inequality(self) -> None:
        kp1 = Keypoint(name="nose", x=0.5, y=0.1, confidence=0.99)
        kp2 = Keypoint(name="nose", x=0.6, y=0.1, confidence=0.99)
        assert kp1 != kp2


# ---------------------------------------------------------------------------
# PoseResult dataclass
# ---------------------------------------------------------------------------


def _make_full_pose(offset_x: float = 0.0, offset_y: float = 0.0) -> list[Keypoint]:
    """Return 17 synthetic keypoints at predictable positions."""
    return [
        Keypoint(name=name, x=0.5 + offset_x, y=float(i) / 16 + offset_y, confidence=0.9)
        for i, name in enumerate(COCO_KEYPOINTS)
    ]


class TestPoseResult:
    def test_construction(self) -> None:
        kps = _make_full_pose()
        result = PoseResult(
            keypoints=kps,
            bbox=(10.0, 20.0, 80.0, 180.0),
            confidence=0.88,
            person_id=None,
        )
        assert len(result.keypoints) == 17
        assert result.confidence == pytest.approx(0.88)
        assert result.person_id is None

    def test_with_person_id(self) -> None:
        kps = _make_full_pose()
        result = PoseResult(keypoints=kps, bbox=(0.0, 0.0, 50.0, 100.0), confidence=0.7, person_id=3)
        assert result.person_id == 3

    def test_get_keypoint_by_name(self) -> None:
        kps = _make_full_pose()
        result = PoseResult(keypoints=kps, bbox=(0.0, 0.0, 50.0, 100.0), confidence=0.7, person_id=None)
        kp = result.get_keypoint("nose")
        assert kp is not None
        assert kp.name == "nose"

    def test_get_keypoint_missing_returns_none(self) -> None:
        kps = _make_full_pose()
        result = PoseResult(keypoints=kps, bbox=(0.0, 0.0, 50.0, 100.0), confidence=0.7, person_id=None)
        assert result.get_keypoint("nonexistent") is None


# ---------------------------------------------------------------------------
# PoseEstimator initialisation
# ---------------------------------------------------------------------------


class TestPoseEstimatorInit:
    def test_default_construction(self) -> None:
        # Should construct without error even with no model_path (lazy load).
        est = PoseEstimator()
        assert est.num_keypoints == 17

    def test_custom_device(self) -> None:
        est = PoseEstimator(device="cpu")
        assert est.device == "cpu"

    def test_custom_num_keypoints(self) -> None:
        est = PoseEstimator(num_keypoints=17)
        assert est.num_keypoints == 17

    def test_model_path_stored(self) -> None:
        est = PoseEstimator(model_path="/tmp/fake_model.pth")
        assert est.model_path == "/tmp/fake_model.pth"

    def test_model_path_none_by_default(self) -> None:
        est = PoseEstimator()
        assert est.model_path is None


# ---------------------------------------------------------------------------
# Coordinate mapping: crop → full-frame
# ---------------------------------------------------------------------------


class TestCoordinateMapping:
    """
    The estimator crops each bbox region, runs estimation inside the crop,
    then maps keypoints back to full-frame pixel coordinates.

    We test this mapping logic directly via PoseEstimator._map_to_frame.
    """

    def test_identity_mapping_zero_offset(self) -> None:
        est = PoseEstimator()
        # bbox at origin with same size as "frame"
        kp_in_crop = Keypoint(name="nose", x=0.3, y=0.4, confidence=0.9)
        bbox = (0.0, 0.0, 200.0, 400.0)  # x, y, w, h
        mapped = est._map_keypoint_to_frame(kp_in_crop, bbox)
        assert mapped.x == pytest.approx(0.3 * 200.0)
        assert mapped.y == pytest.approx(0.4 * 400.0)

    def test_mapping_with_offset(self) -> None:
        est = PoseEstimator()
        kp_in_crop = Keypoint(name="left_knee", x=0.5, y=0.5, confidence=0.8)
        bbox = (100.0, 200.0, 80.0, 160.0)  # offset x=100, y=200
        mapped = est._map_keypoint_to_frame(kp_in_crop, bbox)
        # Expected: 100 + 0.5*80 = 140, 200 + 0.5*160 = 280
        assert mapped.x == pytest.approx(140.0)
        assert mapped.y == pytest.approx(280.0)

    def test_mapping_top_left_crop(self) -> None:
        est = PoseEstimator()
        kp = Keypoint(name="nose", x=0.0, y=0.0, confidence=1.0)
        bbox = (50.0, 75.0, 100.0, 200.0)
        mapped = est._map_keypoint_to_frame(kp, bbox)
        assert mapped.x == pytest.approx(50.0)
        assert mapped.y == pytest.approx(75.0)

    def test_mapping_bottom_right_crop(self) -> None:
        est = PoseEstimator()
        kp = Keypoint(name="right_ankle", x=1.0, y=1.0, confidence=1.0)
        bbox = (50.0, 75.0, 100.0, 200.0)
        mapped = est._map_keypoint_to_frame(kp, bbox)
        assert mapped.x == pytest.approx(150.0)
        assert mapped.y == pytest.approx(275.0)

    def test_confidence_preserved(self) -> None:
        est = PoseEstimator()
        kp = Keypoint(name="nose", x=0.3, y=0.4, confidence=0.77)
        bbox = (0.0, 0.0, 200.0, 400.0)
        mapped = est._map_keypoint_to_frame(kp, bbox)
        assert mapped.confidence == pytest.approx(0.77)

    def test_name_preserved(self) -> None:
        est = PoseEstimator()
        kp = Keypoint(name="right_wrist", x=0.3, y=0.4, confidence=0.9)
        bbox = (0.0, 0.0, 200.0, 400.0)
        mapped = est._map_keypoint_to_frame(kp, bbox)
        assert mapped.name == "right_wrist"


# ---------------------------------------------------------------------------
# estimate() — mock-based
# ---------------------------------------------------------------------------


class TestEstimateMethod:
    def test_estimate_returns_list(self) -> None:
        """estimate() should return a list even on empty bboxes."""
        est = PoseEstimator()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        results = est.estimate(frame, bboxes=[])
        assert isinstance(results, list)
        assert len(results) == 0

    def test_estimate_one_bbox_returns_one_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With one bbox and a mocked _run_inference, one PoseResult returned."""
        est = PoseEstimator()

        def _fake_inference(crop: np.ndarray) -> list[Keypoint]:
            return [
                Keypoint(name=name, x=0.5, y=0.5, confidence=0.9)
                for name in COCO_KEYPOINTS
            ]

        monkeypatch.setattr(est, "_run_inference", _fake_inference)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        bboxes = [(50.0, 100.0, 80.0, 160.0)]
        results = est.estimate(frame, bboxes=bboxes)
        assert len(results) == 1
        assert len(results[0].keypoints) == 17

    def test_estimate_maps_coordinates_correctly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keypoints from inference are mapped back to full-frame space."""
        est = PoseEstimator()

        def _fake_inference(crop: np.ndarray) -> list[Keypoint]:
            return [
                Keypoint(name=name, x=0.5, y=0.5, confidence=0.9)
                for name in COCO_KEYPOINTS
            ]

        monkeypatch.setattr(est, "_run_inference", _fake_inference)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        bbox = (100.0, 200.0, 80.0, 160.0)
        results = est.estimate(frame, bboxes=[bbox])
        nose = results[0].get_keypoint("nose")
        assert nose is not None
        # 0.5 * 80 + 100 = 140
        assert nose.x == pytest.approx(140.0)
        # 0.5 * 160 + 200 = 280
        assert nose.y == pytest.approx(280.0)

    def test_estimate_batch_shape(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """estimate_batch returns one list per frame."""
        est = PoseEstimator()

        def _fake_inference(crop: np.ndarray) -> list[Keypoint]:
            return [Keypoint(name=n, x=0.5, y=0.5, confidence=0.9) for n in COCO_KEYPOINTS]

        monkeypatch.setattr(est, "_run_inference", _fake_inference)
        frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)]
        bboxes_per_frame = [
            [(10.0, 10.0, 50.0, 100.0)],
            [(20.0, 20.0, 50.0, 100.0), (80.0, 20.0, 50.0, 100.0)],
            [],
        ]
        batch_results = est.estimate_batch(frames, bboxes_per_frame)
        assert len(batch_results) == 3
        assert len(batch_results[0]) == 1
        assert len(batch_results[1]) == 2
        assert len(batch_results[2]) == 0
