"""
Player analytics for HoopsVision.

Pure numpy calculations — no ML dependencies required.

Metrics:
    - Shot Load: physical intensity preceding a shot attempt
    - Defensive Gravity: off-ball defender displacement caused by this player
    - Points Per Possession (PPP): by play type
    - PlayerSummary: aggregate performance summary
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Enums & dataclasses
# ---------------------------------------------------------------------------


class PlayType(str, enum.Enum):
    """Basketball play type taxonomy."""

    ISOLATION = "isolation"
    PICK_AND_ROLL = "pick_and_roll"
    TRANSITION = "transition"
    POST_UP = "post_up"
    SPOT_UP = "spot_up"
    HANDOFF = "handoff"
    CUT = "cut"
    OFF_SCREEN = "off_screen"


@dataclass
class PossessionResult:
    """Outcome of a single possession."""

    play_type: PlayType
    points_scored: int          # 0, 1, 2, or 3
    player_id: str
    timestamp_ms: float


@dataclass
class PlayerSummary:
    """Aggregate performance summary for a player."""

    player_id: str
    name: str
    minutes_played: float
    shot_load_avg: float                    # 0–100; higher = more fatigued at shot time
    defensive_gravity: float                # 0–100; higher = more off-ball attention drawn
    ppp_by_type: dict[PlayType, float]      # PPP for each play type
    total_points: int
    efficiency_rating: float                # composite: net PPP + gravity bonus − load penalty


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Proximity radius within which a defender is considered to be guarding a
# player (units match whatever coordinate space caller uses).
_PROXIMITY_RADIUS: float = 15.0

# Maximum reasonable distance for normalising defensive gravity.
_GRAVITY_MAX_DISPLACEMENT: float = 30.0

# Minimum possessions for a play type to be included in PPP output.
_MIN_POSSESSION_SAMPLE: int = 1

# Shot load component weights — must sum to 1.0.
_W_DISTANCE: float = 0.5
_W_SPEED_VAR: float = 0.3
_W_DIR_CHANGES: float = 0.2

# 95th-percentile reference values for normalisation (empirically chosen).
_REF_DISTANCE: float = 300.0        # units (px or feet) over window
_REF_SPEED_VAR: float = 2000.0     # variance in speed over window
_REF_DIR_CHANGES: float = 20.0     # directional changes over window


# ---------------------------------------------------------------------------
# PlayerAnalytics
# ---------------------------------------------------------------------------


class PlayerAnalytics:
    """Compute player performance metrics from tracking and possession data.

    Parameters
    ----------
    fps:
        Video frame rate used when converting frame indices to seconds.
    """

    def __init__(self, fps: int = 30) -> None:
        self.fps = fps

    # ------------------------------------------------------------------
    # Shot Load
    # ------------------------------------------------------------------

    def calculate_shot_load(
        self,
        pose_sequence: list[tuple[float, float]],
        timestamps_ms: list[float],
        shot_frame: int,
        window_seconds: float = 5.0,
    ) -> float:
        """Physical intensity of movement in the window before a shot.

        Parameters
        ----------
        pose_sequence:
            (x, y) court positions for each frame (or bbox centres).
        timestamps_ms:
            Timestamp in milliseconds for each frame.
        shot_frame:
            Index of the frame at which the shot occurs.
        window_seconds:
            How far back to look (seconds before the shot).

        Returns
        -------
        Shot load score in [0, 100].  Higher = more loaded/fatigued.
        """
        if shot_frame <= 0 or len(pose_sequence) < 2:
            return 0.0

        shot_time_ms = timestamps_ms[shot_frame]
        window_start_ms = shot_time_ms - window_seconds * 1000.0

        # Collect frames within the lookback window.
        window_indices = [
            i for i, t in enumerate(timestamps_ms)
            if window_start_ms <= t <= shot_time_ms and i <= shot_frame
        ]

        if len(window_indices) < 2:
            return 0.0

        positions = np.array(
            [pose_sequence[i] for i in window_indices], dtype=np.float64
        )
        times = np.array(
            [timestamps_ms[i] for i in window_indices], dtype=np.float64
        )

        dt_s = np.diff(times) / 1000.0
        dt_s = np.maximum(dt_s, 1e-9)

        deltas = np.diff(positions, axis=0)
        distances = np.linalg.norm(deltas, axis=1)
        speeds = distances / dt_s

        # Component 1: total distance covered.
        total_distance = float(np.sum(distances))

        # Component 2: speed variance (higher = more start-stop effort).
        speed_var = float(np.var(speeds)) if len(speeds) > 1 else 0.0

        # Component 3: directional changes (dot product sign flips).
        dir_changes = 0
        if len(deltas) >= 2:
            for i in range(len(deltas) - 1):
                dot = float(np.dot(deltas[i], deltas[i + 1]))
                mag_product = (
                    float(np.linalg.norm(deltas[i]))
                    * float(np.linalg.norm(deltas[i + 1]))
                )
                if mag_product > 1e-9:
                    cos_theta = dot / mag_product
                    # Acute angle change > 90° counts as a directional change.
                    if cos_theta < 0.0:
                        dir_changes += 1

        # Normalise each component to [0, 1] then apply weights.
        norm_distance = min(total_distance / _REF_DISTANCE, 1.0)
        norm_speed_var = min(speed_var / _REF_SPEED_VAR, 1.0)
        norm_dir_changes = min(dir_changes / _REF_DIR_CHANGES, 1.0)

        raw_score = (
            _W_DISTANCE * norm_distance
            + _W_SPEED_VAR * norm_speed_var
            + _W_DIR_CHANGES * norm_dir_changes
        )

        return float(np.clip(raw_score * 100.0, 0.0, 100.0))

    # ------------------------------------------------------------------
    # Defensive Gravity
    # ------------------------------------------------------------------

    def calculate_defensive_gravity(
        self,
        player_positions: list[tuple[float, float]],
        defender_positions: list[list[tuple[float, float]]],
        court_mapper: Any | None = None,
    ) -> float:
        """Measure how much this player displaces defenders off-ball.

        For each frame where at least one defender is within proximity,
        we measure how far the nearest defender is.  The average of
        these distances, normalised to [0, 100], is the gravity score.

        A high score means defenders consistently track this player,
        pulling them away from other assignments.

        Parameters
        ----------
        player_positions:
            (x, y) positions of the target player per frame.
        defender_positions:
            Per-frame list of (x, y) positions for all defenders.
        court_mapper:
            Unused — reserved for future coordinate-space conversion.

        Returns
        -------
        Defensive gravity score in [0, 100].
        """
        if not player_positions or not defender_positions:
            return 0.0

        proximity_distances: list[float] = []

        n_frames = min(len(player_positions), len(defender_positions))
        for f in range(n_frames):
            px, py = player_positions[f]
            defenders = defender_positions[f]
            if not defenders:
                continue

            dists = [
                float(np.sqrt((dx - px) ** 2 + (dy - py) ** 2))
                for dx, dy in defenders
            ]
            min_dist = min(dists)

            # Only count frames where a defender is close enough to matter.
            if min_dist <= _PROXIMITY_RADIUS:
                proximity_distances.append(min_dist)

        if not proximity_distances:
            return 0.0

        mean_proximity = float(np.mean(proximity_distances))

        # Closer defenders = higher gravity.
        # Invert: distance 0 → gravity 100, distance == radius → gravity 0.
        normalised = 1.0 - (mean_proximity / _PROXIMITY_RADIUS)
        return float(np.clip(normalised * 100.0, 0.0, 100.0))

    # ------------------------------------------------------------------
    # Points Per Possession
    # ------------------------------------------------------------------

    def calculate_ppp(
        self,
        possessions: list[PossessionResult],
        play_type: PlayType | None = None,
    ) -> dict[PlayType, float]:
        """Compute points per possession by play type.

        Parameters
        ----------
        possessions:
            All possession results to include.
        play_type:
            If provided, return only the PPP for this type.
            If None, return PPP for every type with sufficient sample size.

        Returns
        -------
        Mapping from PlayType to PPP (float).
        """
        if not possessions:
            return {}

        if play_type is not None:
            filtered = [p for p in possessions if p.play_type == play_type]
            if not filtered:
                return {}
            return {play_type: self._ppp_for_group(filtered)}

        # Group by play type.
        groups: dict[PlayType, list[PossessionResult]] = {}
        for p in possessions:
            groups.setdefault(p.play_type, []).append(p)

        return {
            pt: self._ppp_for_group(group)
            for pt, group in groups.items()
            if len(group) >= _MIN_POSSESSION_SAMPLE
        }

    @staticmethod
    def _ppp_for_group(possessions: list[PossessionResult]) -> float:
        total_points = sum(p.points_scored for p in possessions)
        return total_points / len(possessions)

    # ------------------------------------------------------------------
    # Player Summary
    # ------------------------------------------------------------------

    def generate_summary(
        self,
        player_id: str,
        name: str,
        metrics: Any,  # PlayerMetrics ORM model or compatible object
        possessions: list[PossessionResult],
    ) -> PlayerSummary:
        """Build an aggregate player summary.

        Parameters
        ----------
        player_id:
            Unique player identifier.
        name:
            Human-readable player name.
        metrics:
            PlayerMetrics-compatible object with shot_load, defensive_gravity,
            minutes_played, ppp_isolation, ppp_pnr, ppp_transition attributes.
        possessions:
            All possessions for this player (used for PPP and total points).

        Returns
        -------
        PlayerSummary dataclass.
        """
        shot_load_avg = float(metrics.shot_load or 0.0)
        defensive_gravity = float(metrics.defensive_gravity or 0.0)
        minutes_played = float(metrics.minutes_played or 0.0)

        ppp_by_type = self.calculate_ppp(possessions)
        total_points = sum(p.points_scored for p in possessions)

        # Efficiency rating: composite score.
        # Positive contributors: mean PPP above 1.0, high gravity.
        # Negative: high shot load reduces efficiency.
        mean_ppp = float(np.mean(list(ppp_by_type.values()))) if ppp_by_type else 0.0
        efficiency_rating = (
            (mean_ppp - 1.0) * 20.0          # PPP delta from league average
            + defensive_gravity * 0.3         # gravity bonus
            - shot_load_avg * 0.1             # fatigue penalty
        )

        return PlayerSummary(
            player_id=player_id,
            name=name,
            minutes_played=minutes_played,
            shot_load_avg=shot_load_avg,
            defensive_gravity=defensive_gravity,
            ppp_by_type=ppp_by_type,
            total_points=total_points,
            efficiency_rating=efficiency_rating,
        )
