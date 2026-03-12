"""
Biomechanics analysis for HoopsVision.

All public methods are pure numpy — no ML framework dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hoopsvision.vision.pose import Keypoint, PoseResult


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MovementMetrics:
    """Temporal movement metrics derived from a pose sequence."""

    velocity: float             # mean speed in px/s (or m/s if court_scale applied)
    acceleration: float         # mean signed acceleration (px/s²)
    vertical_displacement: float  # max upward displacement of ankles (px), positive = up
    stride_length: float | None = None   # estimated stride length in px
    jump_height: float | None = None     # max upward excursion of ankle midpoint (px)


@dataclass
class ShotMechanics:
    """Mechanics characterising a shooting motion."""

    release_angle: float          # wrist–elbow vector angle from vertical (degrees)
    elbow_alignment: float        # deviation of elbow from shoulder–wrist axis (degrees, >= 0)
    follow_through_score: float   # [0, 1] — how well wrist extends above shoulder post-release
    shot_arc_height: float | None = None  # peak height of ball above release point (px)


@dataclass
class LoadMetrics:
    """Physical load estimation from a pose sequence."""

    distance_covered_m: float    # total distance in metres (requires court_scale)
    sprints_count: int           # number of distinct sprint bouts (>0.5 s above threshold)
    high_intensity_seconds: float  # time above 70 % of max velocity
    deceleration_events: int     # count of velocity drops > 3 m/s² (or 3 px/s² without scale)


# ---------------------------------------------------------------------------
# BiomechanicsAnalyser
# ---------------------------------------------------------------------------

# Minimum keypoint confidence to include in angle calculations.
_CONF_THRESHOLD: float = 0.1

# Sprint detection: velocity must exceed this fraction of max observed velocity.
_SPRINT_FRACTION: float = 0.6
# Sprint minimum duration (seconds)
_SPRINT_MIN_DURATION_S: float = 0.5
# High-intensity fraction of max velocity
_HIGH_INTENSITY_FRACTION: float = 0.7
# Deceleration threshold (units/s² — applies to whatever scale is used)
_DECEL_THRESHOLD: float = 3.0


class BiomechanicsAnalyser:
    """
    Compute joint angles, movement metrics, shot mechanics, and load
    estimates from sequences of PoseResult objects.

    Parameters
    ----------
    fps:
        Frame rate of the source video.  Used to convert frame-to-frame
        position deltas into velocity and acceleration.
    """

    def __init__(self, fps: int = 30) -> None:
        self.fps = fps

    # ------------------------------------------------------------------
    # Joint angles — instantaneous
    # ------------------------------------------------------------------

    def calculate_joint_angle(
        self,
        p1: Keypoint,
        vertex: Keypoint,
        p2: Keypoint,
    ) -> float:
        """
        Return the angle in degrees at *vertex* between rays to *p1* and *p2*.

        Uses the dot-product formula:
            angle = arccos( (v1 · v2) / (|v1| * |v2|) )

        Parameters
        ----------
        p1, p2:
            Endpoint keypoints.
        vertex:
            The joint at which the angle is measured.

        Returns
        -------
        Angle in degrees [0, 180].
        """
        v1 = np.array([p1.x - vertex.x, p1.y - vertex.y], dtype=np.float64)
        v2 = np.array([p2.x - vertex.x, p2.y - vertex.y], dtype=np.float64)

        norm1 = float(np.linalg.norm(v1))
        norm2 = float(np.linalg.norm(v2))

        if norm1 < 1e-9 or norm2 < 1e-9:
            return 0.0

        cos_angle = float(np.dot(v1, v2) / (norm1 * norm2))
        # Clamp to [-1, 1] to guard against floating-point rounding.
        cos_angle = max(-1.0, min(1.0, cos_angle))
        return float(math.degrees(math.acos(cos_angle)))

    def get_elbow_angle(self, pose: PoseResult, side: str = "right") -> float | None:
        """
        Return the elbow flexion angle (shoulder → elbow → wrist) for the given side.

        Returns None if any required keypoint is below the confidence threshold.
        """
        shoulder = pose.get_keypoint(f"{side}_shoulder")
        elbow = pose.get_keypoint(f"{side}_elbow")
        wrist = pose.get_keypoint(f"{side}_wrist")
        return self._angle_or_none(shoulder, elbow, wrist)

    def get_knee_angle(self, pose: PoseResult, side: str = "right") -> float | None:
        """Return the knee angle (hip → knee → ankle)."""
        hip = pose.get_keypoint(f"{side}_hip")
        knee = pose.get_keypoint(f"{side}_knee")
        ankle = pose.get_keypoint(f"{side}_ankle")
        return self._angle_or_none(hip, knee, ankle)

    def get_hip_angle(self, pose: PoseResult, side: str = "right") -> float | None:
        """Return the hip angle (shoulder → hip → knee)."""
        shoulder = pose.get_keypoint(f"{side}_shoulder")
        hip = pose.get_keypoint(f"{side}_hip")
        knee = pose.get_keypoint(f"{side}_knee")
        return self._angle_or_none(shoulder, hip, knee)

    def get_shoulder_angle(self, pose: PoseResult, side: str = "right") -> float | None:
        """Return the shoulder angle (elbow → shoulder → hip)."""
        elbow = pose.get_keypoint(f"{side}_elbow")
        shoulder = pose.get_keypoint(f"{side}_shoulder")
        hip = pose.get_keypoint(f"{side}_hip")
        return self._angle_or_none(elbow, shoulder, hip)

    def _angle_or_none(
        self,
        p1: Keypoint | None,
        vertex: Keypoint | None,
        p2: Keypoint | None,
    ) -> float | None:
        """Return the joint angle, or None if any keypoint is missing/low-confidence."""
        if p1 is None or vertex is None or p2 is None:
            return None
        if (
            p1.confidence < _CONF_THRESHOLD
            or vertex.confidence < _CONF_THRESHOLD
            or p2.confidence < _CONF_THRESHOLD
        ):
            return None
        return self.calculate_joint_angle(p1, vertex, p2)

    # ------------------------------------------------------------------
    # Movement analysis — temporal
    # ------------------------------------------------------------------

    def analyse_movement(
        self,
        pose_sequence: list[PoseResult],
        timestamps_ms: list[float],
    ) -> MovementMetrics:
        """
        Derive velocity, acceleration, vertical displacement, and jump metrics
        from a sequence of poses.

        Center of mass is approximated as the midpoint of the left and right
        hip keypoints.
        """
        if len(pose_sequence) < 2:
            return MovementMetrics(
                velocity=0.0,
                acceleration=0.0,
                vertical_displacement=0.0,
                stride_length=None,
                jump_height=None,
            )

        com_positions = self._extract_com_positions(pose_sequence)
        ankle_positions = self._extract_ankle_midpoint(pose_sequence)
        dt_s = np.diff(np.array(timestamps_ms, dtype=np.float64)) / 1000.0

        # Velocity: pixel distance per second between consecutive frames.
        deltas = np.diff(com_positions, axis=0)  # (N-1, 2)
        distances = np.linalg.norm(deltas, axis=1)  # (N-1,)
        velocities = distances / np.maximum(dt_s, 1e-9)

        mean_velocity = float(np.mean(velocities))

        # Acceleration: derivative of speed.
        if len(velocities) >= 2:
            accel_dt = np.diff(np.array(timestamps_ms[:-1], dtype=np.float64)) / 1000.0
            accel = np.diff(velocities) / np.maximum(accel_dt, 1e-9)
            mean_acceleration = float(np.mean(accel))
        else:
            mean_acceleration = 0.0

        # Vertical displacement: maximum upward excursion of ankle midpoint.
        # In image coords y increases downward, so upward movement = decreasing y.
        ankle_y = ankle_positions[:, 1]
        baseline_ankle_y = ankle_y[0]
        # Upward displacement: baseline_y - min_y (positive means moved up).
        upward_excursion = float(baseline_ankle_y - np.min(ankle_y))
        vertical_displacement = max(0.0, upward_excursion)

        # Jump height: same as vertical displacement if ankles left the ground.
        jump_threshold = 5.0  # pixels — below this it's noise
        jump_height = vertical_displacement if vertical_displacement > jump_threshold else None

        # Stride length: mean peak-to-peak distance of ankle separation.
        stride_length = self._estimate_stride_length(pose_sequence)

        return MovementMetrics(
            velocity=mean_velocity,
            acceleration=mean_acceleration,
            vertical_displacement=vertical_displacement,
            stride_length=stride_length,
            jump_height=jump_height,
        )

    def _extract_com_positions(self, poses: list[PoseResult]) -> np.ndarray:
        """Return (N, 2) array of center-of-mass positions (hip midpoint)."""
        positions = []
        for pose in poses:
            lh = pose.get_keypoint("left_hip")
            rh = pose.get_keypoint("right_hip")
            if lh and rh and lh.confidence > _CONF_THRESHOLD and rh.confidence > _CONF_THRESHOLD:
                positions.append([(lh.x + rh.x) / 2.0, (lh.y + rh.y) / 2.0])
            else:
                # Fallback: use bbox centre.
                bx, by, bw, bh = pose.bbox
                positions.append([bx + bw / 2.0, by + bh / 2.0])
        return np.array(positions, dtype=np.float64)

    def _extract_ankle_midpoint(self, poses: list[PoseResult]) -> np.ndarray:
        """Return (N, 2) array of ankle midpoint positions."""
        positions = []
        for pose in poses:
            la = pose.get_keypoint("left_ankle")
            ra = pose.get_keypoint("right_ankle")
            if la and ra and la.confidence > _CONF_THRESHOLD and ra.confidence > _CONF_THRESHOLD:
                positions.append([(la.x + ra.x) / 2.0, (la.y + ra.y) / 2.0])
            else:
                bx, by, bw, bh = pose.bbox
                positions.append([bx + bw / 2.0, by + bh])
        return np.array(positions, dtype=np.float64)

    def _estimate_stride_length(self, poses: list[PoseResult]) -> float | None:
        """Estimate mean stride length from left-right ankle separation variance."""
        separations = []
        for pose in poses:
            la = pose.get_keypoint("left_ankle")
            ra = pose.get_keypoint("right_ankle")
            if la and ra and la.confidence > _CONF_THRESHOLD and ra.confidence > _CONF_THRESHOLD:
                dist = math.hypot(la.x - ra.x, la.y - ra.y)
                separations.append(dist)
        if len(separations) < 2:
            return None
        return float(np.mean(separations))

    # ------------------------------------------------------------------
    # Shot mechanics
    # ------------------------------------------------------------------

    def analyse_shot(
        self,
        pose_sequence: list[PoseResult],
        ball_positions: list[tuple[float, float]] | None = None,
    ) -> ShotMechanics:
        """
        Analyse the biomechanics of a shooting motion.

        The release frame is identified as the frame where the shooting-arm
        wrist reaches its highest point (lowest y-value) before descending.

        Parameters
        ----------
        pose_sequence:
            Chronological frames spanning at least the gather through follow-through.
        ball_positions:
            Optional (x, y) pixel positions of the ball per frame.
        """
        if len(pose_sequence) == 0:
            return ShotMechanics(
                release_angle=0.0,
                elbow_alignment=0.0,
                follow_through_score=0.0,
                shot_arc_height=None,
            )

        release_idx = self._find_release_frame(pose_sequence)
        release_pose = pose_sequence[release_idx]

        release_angle = self._compute_release_angle(release_pose)
        elbow_alignment = self._compute_elbow_alignment(release_pose)
        follow_through = self._compute_follow_through(pose_sequence, release_idx)
        shot_arc = self._compute_shot_arc(ball_positions) if ball_positions else None

        return ShotMechanics(
            release_angle=release_angle,
            elbow_alignment=elbow_alignment,
            follow_through_score=follow_through,
            shot_arc_height=shot_arc,
        )

    def _find_release_frame(self, poses: list[PoseResult]) -> int:
        """
        Identify the release frame as the index where the right wrist
        reaches its minimum y-value (highest physical position).
        """
        wrist_ys = []
        for pose in poses:
            wrist = pose.get_keypoint("right_wrist")
            if wrist and wrist.confidence > _CONF_THRESHOLD:
                wrist_ys.append(wrist.y)
            else:
                wrist_ys.append(float("inf"))
        return int(np.argmin(wrist_ys))

    def _compute_release_angle(self, pose: PoseResult) -> float:
        """
        Compute release angle as the angle of the wrist-elbow vector from vertical.

        A perfectly vertical upward shot = 0°; 45° lateral extension = 45°.
        We return the absolute angle from vertical in degrees.
        """
        shoulder = pose.get_keypoint("right_shoulder")
        elbow = pose.get_keypoint("right_elbow")
        wrist = pose.get_keypoint("right_wrist")

        if not all(
            kp and kp.confidence > _CONF_THRESHOLD for kp in [shoulder, elbow, wrist]
        ):
            return 0.0

        # Vector from elbow to wrist.
        assert wrist is not None and elbow is not None
        vx = wrist.x - elbow.x
        vy = wrist.y - elbow.y  # positive downward in image coords

        # Angle from vertical (0, -1) direction (upward in image = negative y).
        # Use angle between wrist-elbow vector and the elbow-shoulder vector as
        # the "shooting arm angle from body" — more meaningful for release angle.
        assert shoulder is not None
        sv_x = elbow.x - shoulder.x
        sv_y = elbow.y - shoulder.y

        # Angle from the shoulder-elbow axis to the elbow-wrist axis.
        p1 = Keypoint(name="_s", x=shoulder.x, y=shoulder.y, confidence=1.0)
        vertex = Keypoint(name="_e", x=elbow.x, y=elbow.y, confidence=1.0)
        p2 = Keypoint(name="_w", x=wrist.x, y=wrist.y, confidence=1.0)
        angle_at_elbow = self.calculate_joint_angle(p1, vertex, p2)

        # Release angle is how far the arm is extended — complement of full extension.
        # Map elbow angle to release angle: fully extended elbow (180°) → high release.
        # Typical jump shot release: elbow ~160°, wrist above shoulder.
        # Return wrist-elbow angle from upward vertical for interpretability.
        norm = math.hypot(vx, vy)
        if norm < 1e-9:
            return 0.0
        # Upward vertical in image coords is (0, -1).
        cos_from_up = -vy / norm  # dot with (0, -1)
        cos_from_up = max(-1.0, min(1.0, cos_from_up))
        return float(math.degrees(math.acos(cos_from_up)))

    def _compute_elbow_alignment(self, pose: PoseResult) -> float:
        """
        Compute elbow alignment deviation in degrees.

        Ideal: elbow lies on the plane defined by shoulder and wrist (inline).
        Deviation = angle of elbow from the shoulder-wrist line.
        Returns a non-negative value; 0 = perfect alignment.
        """
        shoulder = pose.get_keypoint("right_shoulder")
        elbow = pose.get_keypoint("right_elbow")
        wrist = pose.get_keypoint("right_wrist")

        if not all(
            kp and kp.confidence > _CONF_THRESHOLD for kp in [shoulder, elbow, wrist]
        ):
            return 0.0

        assert shoulder is not None and elbow is not None and wrist is not None

        # Direction vector from shoulder to wrist.
        sw_x = wrist.x - shoulder.x
        sw_y = wrist.y - shoulder.y
        sw_norm = math.hypot(sw_x, sw_y)

        if sw_norm < 1e-9:
            return 0.0

        # Project elbow onto shoulder-wrist line.
        # t = dot(shoulder→elbow, shoulder→wrist) / |shoulder→wrist|²
        se_x = elbow.x - shoulder.x
        se_y = elbow.y - shoulder.y
        t = (se_x * sw_x + se_y * sw_y) / (sw_norm ** 2)
        # Closest point on line to elbow.
        proj_x = shoulder.x + t * sw_x
        proj_y = shoulder.y + t * sw_y

        # Perpendicular distance from elbow to the line.
        perp_dist = math.hypot(elbow.x - proj_x, elbow.y - proj_y)

        # Convert to angle relative to shoulder-wrist distance.
        if sw_norm < 1e-9:
            return 0.0
        deviation_angle = float(math.degrees(math.atan2(perp_dist, sw_norm)))
        return deviation_angle

    def _compute_follow_through(
        self,
        poses: list[PoseResult],
        release_idx: int,
    ) -> float:
        """
        Score follow-through quality [0, 1].

        After release, a good follow-through has the wrist above (lower y than)
        the shoulder and moving further away.  Score = fraction of post-release
        frames where wrist_y < shoulder_y.
        """
        post_release = poses[release_idx:]
        if len(post_release) < 2:
            # Check the release frame itself.
            pose = poses[release_idx]
            wrist = pose.get_keypoint("right_wrist")
            shoulder = pose.get_keypoint("right_shoulder")
            if (
                wrist and shoulder
                and wrist.confidence > _CONF_THRESHOLD
                and shoulder.confidence > _CONF_THRESHOLD
            ):
                return 1.0 if wrist.y < shoulder.y else 0.0
            return 0.5

        good_frames = 0
        total_frames = 0
        for pose in post_release:
            wrist = pose.get_keypoint("right_wrist")
            shoulder = pose.get_keypoint("right_shoulder")
            if (
                wrist and shoulder
                and wrist.confidence > _CONF_THRESHOLD
                and shoulder.confidence > _CONF_THRESHOLD
            ):
                total_frames += 1
                if wrist.y < shoulder.y:
                    good_frames += 1

        if total_frames == 0:
            return 0.5
        return float(good_frames) / float(total_frames)

    def _compute_shot_arc(
        self,
        ball_positions: list[tuple[float, float]],
    ) -> float | None:
        """
        Compute maximum upward displacement of the ball from its starting position.

        In image coordinates, upward = lower y value.  Returns None if the
        trajectory has fewer than 2 points.
        """
        if len(ball_positions) < 2:
            return None
        ys = [pos[1] for pos in ball_positions]
        baseline_y = ys[0]
        min_y = min(ys)
        arc_height = baseline_y - min_y  # positive = ball went up
        return float(arc_height) if arc_height > 0.0 else 0.0

    # ------------------------------------------------------------------
    # Physical load estimation
    # ------------------------------------------------------------------

    def estimate_load(
        self,
        pose_sequence: list[PoseResult],
        timestamps_ms: list[float],
        court_scale: float = 1.0,
    ) -> LoadMetrics:
        """
        Estimate physical load from a pose sequence.

        Parameters
        ----------
        pose_sequence:
            Chronological pose results.
        timestamps_ms:
            Timestamp in milliseconds for each pose.
        court_scale:
            Pixels-to-metres conversion factor.  Default 1.0 keeps units in pixels.

        Returns
        -------
        LoadMetrics
        """
        if len(pose_sequence) < 2:
            return LoadMetrics(
                distance_covered_m=0.0,
                sprints_count=0,
                high_intensity_seconds=0.0,
                deceleration_events=0,
            )

        com = self._extract_com_positions(pose_sequence)
        dt_s = np.diff(np.array(timestamps_ms, dtype=np.float64)) / 1000.0
        dt_s = np.maximum(dt_s, 1e-9)

        deltas = np.diff(com, axis=0)
        distances_px = np.linalg.norm(deltas, axis=1)
        distances_m = distances_px * court_scale

        total_distance = float(np.sum(distances_m))

        # Frame-by-frame speed in m/s.
        speeds = distances_m / dt_s

        max_speed = float(np.max(speeds)) if len(speeds) > 0 else 0.0

        # Sprint detection: contiguous periods above sprint fraction of max speed,
        # lasting at least _SPRINT_MIN_DURATION_S seconds.
        sprint_threshold = _SPRINT_FRACTION * max_speed
        sprints_count = 0
        high_intensity_seconds = 0.0

        if max_speed > 0.0:
            hi_threshold = _HIGH_INTENSITY_FRACTION * max_speed
            is_sprinting = speeds > sprint_threshold
            is_hi = speeds > hi_threshold

            # Accumulate high-intensity time.
            for i, hi in enumerate(is_hi):
                if hi:
                    high_intensity_seconds += float(dt_s[i])

            # Count sprint bouts.
            in_sprint = False
            sprint_duration = 0.0
            sprint_start = 0
            for i, sprinting in enumerate(is_sprinting):
                if sprinting:
                    if not in_sprint:
                        in_sprint = True
                        sprint_start = i
                        sprint_duration = float(dt_s[i])
                    else:
                        sprint_duration += float(dt_s[i])
                else:
                    if in_sprint:
                        if sprint_duration >= _SPRINT_MIN_DURATION_S:
                            sprints_count += 1
                        in_sprint = False
                        sprint_duration = 0.0
            # Close final sprint.
            if in_sprint and sprint_duration >= _SPRINT_MIN_DURATION_S:
                sprints_count += 1

        # Deceleration events: speed drops exceeding threshold (m/s²).
        deceleration_events = 0
        if len(speeds) >= 2:
            accels = np.diff(speeds) / dt_s[1:]  # (N-2,) array
            # Negative acceleration = deceleration.
            decel_threshold = -_DECEL_THRESHOLD
            # Group consecutive frames into events.
            in_decel = False
            for a in accels:
                if a < decel_threshold:
                    if not in_decel:
                        deceleration_events += 1
                        in_decel = True
                else:
                    in_decel = False

        return LoadMetrics(
            distance_covered_m=total_distance,
            sprints_count=sprints_count,
            high_intensity_seconds=high_intensity_seconds,
            deceleration_events=deceleration_events,
        )
