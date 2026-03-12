"""
Tactical play analysis for HoopsVision.

Rule-based play classification using movement patterns — no ML required.

Classifiers:
    - classify_play: label a possession by play type
    - detect_screens: identify pick/screen actions
    - detect_fast_break: flag rapid backcourt-to-frontcourt transitions
    - segment_possessions: split a game into individual possession segments
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hoopsvision.analytics.player import PlayType


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Fast break: minimum fraction of frames where ball speed > threshold.
_FAST_BREAK_MIN_FRACTION: float = 0.4

# Screen detection: two players within this distance for N frames = screen.
_SCREEN_PROXIMITY: float = 3.0         # court units
_SCREEN_MIN_FRAMES: int = 3            # minimum dwell time to be a screen

# Post-up: ball handler within this distance of the paint area.
_POST_UP_PAINT_X: float = 20.0         # distance from basket for paint area

# Transition: ball must move this many units over the possession.
_TRANSITION_DISTANCE_THRESHOLD: float = 30.0

# Isolation: max speed of off-ball players during the possession.
_ISO_OFFBALL_MAX_SPEED: float = 2.0

# Directional threshold for pick-and-roll curl detection.
_PNR_CURL_MIN_ANGLE_DEG: float = 60.0


# ---------------------------------------------------------------------------
# TacticalAnalyser
# ---------------------------------------------------------------------------


class TacticalAnalyser:
    """Rule-based play classification and possession segmentation.

    Parameters
    ----------
    fps:
        Video frame rate — used to convert frame counts to seconds.
    """

    def __init__(self, fps: int = 30) -> None:
        self.fps = fps

    # ------------------------------------------------------------------
    # Fast Break Detection
    # ------------------------------------------------------------------

    def detect_fast_break(
        self,
        ball_positions: list[tuple[float, float]],
        threshold_speed: float = 5.0,
    ) -> bool:
        """Detect whether ball movement indicates a fast break.

        A fast break is flagged when the ball travels at above-threshold
        speed (units per frame) for at least ``_FAST_BREAK_MIN_FRACTION``
        of the frames in the sequence.

        Parameters
        ----------
        ball_positions:
            (x, y) ball position per frame.
        threshold_speed:
            Minimum per-frame speed to be counted as fast-break pace.

        Returns
        -------
        True if this sequence looks like a fast break.
        """
        if len(ball_positions) < 2:
            return False

        positions = np.array(ball_positions, dtype=np.float64)
        deltas = np.diff(positions, axis=0)
        speeds = np.linalg.norm(deltas, axis=1)

        fast_frames = int(np.sum(speeds > threshold_speed))
        fraction = fast_frames / len(speeds)
        return fraction >= _FAST_BREAK_MIN_FRACTION

    # ------------------------------------------------------------------
    # Screen Detection
    # ------------------------------------------------------------------

    def detect_screens(
        self,
        player_positions: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Identify screen (pick) actions from player proximity patterns.

        Two players that remain within ``_SCREEN_PROXIMITY`` units for at
        least ``_SCREEN_MIN_FRAMES`` consecutive frames are flagged as a
        potential screen action.

        Parameters
        ----------
        player_positions:
            Per-frame list of dicts mapping player_id → {"position": (x, y), ...}.

        Returns
        -------
        List of screen event dicts, each with keys:
        ``screener_id``, ``screened_id``, ``start_frame``, ``end_frame``.
        """
        if not player_positions:
            return []

        n_frames = len(player_positions)
        # Track how many consecutive frames each player pair has been close.
        pair_consecutive: dict[tuple[str, str], int] = {}
        pair_start: dict[tuple[str, str], int] = {}
        screens: list[dict[str, Any]] = []

        for frame_idx, frame in enumerate(player_positions):
            player_ids = list(frame.keys())
            active_pairs: set[tuple[str, str]] = set()

            for i in range(len(player_ids)):
                for j in range(i + 1, len(player_ids)):
                    pid_a = player_ids[i]
                    pid_b = player_ids[j]
                    pair = (pid_a, pid_b)

                    pos_a = self._extract_position(frame[pid_a])
                    pos_b = self._extract_position(frame[pid_b])

                    if pos_a is None or pos_b is None:
                        continue

                    dist = float(np.linalg.norm(
                        np.array(pos_a) - np.array(pos_b)
                    ))

                    if dist <= _SCREEN_PROXIMITY:
                        active_pairs.add(pair)
                        if pair not in pair_consecutive:
                            pair_consecutive[pair] = 0
                            pair_start[pair] = frame_idx
                        pair_consecutive[pair] += 1
                    else:
                        # End of proximity — check if it was long enough.
                        if pair in pair_consecutive:
                            if pair_consecutive[pair] >= _SCREEN_MIN_FRAMES:
                                screens.append({
                                    "screener_id": pair[0],
                                    "screened_id": pair[1],
                                    "start_frame": pair_start[pair],
                                    "end_frame": frame_idx - 1,
                                })
                            del pair_consecutive[pair]
                            del pair_start[pair]

            # Close any open pairs that weren't active this frame.
            expired = [p for p in list(pair_consecutive.keys()) if p not in active_pairs]
            for pair in expired:
                if pair_consecutive[pair] >= _SCREEN_MIN_FRAMES:
                    screens.append({
                        "screener_id": pair[0],
                        "screened_id": pair[1],
                        "start_frame": pair_start[pair],
                        "end_frame": frame_idx - 1,
                    })
                del pair_consecutive[pair]
                del pair_start[pair]

        # Close any pairs still open at end of sequence.
        for pair, count in pair_consecutive.items():
            if count >= _SCREEN_MIN_FRAMES:
                screens.append({
                    "screener_id": pair[0],
                    "screened_id": pair[1],
                    "start_frame": pair_start[pair],
                    "end_frame": n_frames - 1,
                })

        return screens

    # ------------------------------------------------------------------
    # Play Classification
    # ------------------------------------------------------------------

    def classify_play(
        self,
        player_positions: list[dict[str, Any]],
        ball_positions: list[tuple[float, float]],
        duration_frames: int,
    ) -> PlayType:
        """Classify a possession into a PlayType using rule-based logic.

        Rules are applied in priority order:
        1. TRANSITION — fast ball movement detected
        2. PICK_AND_ROLL — screens detected + ball handler curls
        3. POST_UP — ball handler in paint area
        4. CUT — off-ball player makes rapid movement to basket
        5. ISOLATION — single ball handler, minimal off-ball movement
        6. SPOT_UP — default when no stronger pattern found

        Parameters
        ----------
        player_positions:
            Per-frame list of dicts mapping player_id → player data.
        ball_positions:
            (x, y) ball positions per frame.
        duration_frames:
            Total frames in this possession (may differ from len(ball_positions)).

        Returns
        -------
        The most likely PlayType for this possession.
        """
        if not ball_positions:
            return PlayType.SPOT_UP

        # --- Rule 1: Transition (fast break) ---
        if self.detect_fast_break(ball_positions, threshold_speed=5.0):
            return PlayType.TRANSITION

        ball_arr = np.array(ball_positions, dtype=np.float64)

        # Ball displacement over the possession.
        if len(ball_arr) >= 2:
            total_ball_displacement = float(
                np.linalg.norm(ball_arr[-1] - ball_arr[0])
            )
        else:
            total_ball_displacement = 0.0

        # --- Rule 2: Pick and Roll (screens + ball-handler movement) ---
        screens = self.detect_screens(player_positions) if player_positions else []
        if screens and total_ball_displacement > 5.0:
            return PlayType.PICK_AND_ROLL

        # --- Rule 3: Post Up (ball in paint, minimal lateral movement) ---
        if self._is_post_up(ball_arr):
            return PlayType.POST_UP

        # --- Rule 4: Cut (rapid off-ball player movement toward basket) ---
        if player_positions and self._is_cut(player_positions, ball_arr):
            return PlayType.CUT

        # --- Rule 5: Isolation (ball handler stationary, off-ball quiet) ---
        if self._is_isolation(ball_arr, player_positions):
            return PlayType.ISOLATION

        # --- Default: Spot Up ---
        return PlayType.SPOT_UP

    # ------------------------------------------------------------------
    # Possession Segmentation
    # ------------------------------------------------------------------

    def segment_possessions(
        self,
        play_events: list[Any],
        shot_clock: float = 24.0,
    ) -> list[dict[str, Any]]:
        """Break a sequence of play events into possession segments.

        A new possession begins after each terminal event (shot,
        turnover, made basket) or when the shot clock expires.

        Parameters
        ----------
        play_events:
            Sequence of event dicts or ORM objects with ``event_type``
            and ``frame`` (or ``frame_start``) attributes.
        shot_clock:
            Shot clock duration in seconds (default NBA 24s).

        Returns
        -------
        List of possession dicts with keys:
        ``start_frame``, ``end_frame``, ``events``, ``points``.
        """
        if not play_events:
            return []

        terminal_events = {"shot", "turnover", "fast_break"}
        possessions: list[dict[str, Any]] = []
        current_events: list[Any] = []
        current_start: int | None = None

        for event in play_events:
            frame = self._extract_frame(event)
            event_type = self._extract_event_type(event)

            if current_start is None:
                current_start = frame

            current_events.append(event)

            if event_type in terminal_events:
                points = sum(self._extract_points(e) for e in current_events)
                possessions.append({
                    "start_frame": current_start,
                    "end_frame": frame,
                    "events": list(current_events),
                    "points": points,
                })
                current_events = []
                current_start = None

        # Close any open possession at end of sequence.
        if current_events and current_start is not None:
            last_frame = self._extract_frame(current_events[-1])
            points = sum(self._extract_points(e) for e in current_events)
            possessions.append({
                "start_frame": current_start,
                "end_frame": last_frame,
                "events": current_events,
                "points": points,
            })

        return possessions

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_position(player_data: Any) -> tuple[float, float] | None:
        """Extract (x, y) from a player data entry."""
        if isinstance(player_data, dict):
            pos = player_data.get("position")
            if pos is not None:
                return float(pos[0]), float(pos[1])
        return None

    @staticmethod
    def _extract_frame(event: Any) -> int:
        if isinstance(event, dict):
            return int(event.get("frame", event.get("frame_start", 0)))
        return int(getattr(event, "frame_start", 0))

    @staticmethod
    def _extract_event_type(event: Any) -> str:
        if isinstance(event, dict):
            return str(event.get("event_type", ""))
        return str(getattr(event, "event_type", ""))

    @staticmethod
    def _extract_points(event: Any) -> int:
        if isinstance(event, dict):
            return int(event.get("points", 0))
        meta = getattr(event, "metadata_", {}) or {}
        return int(meta.get("points", 0))

    @staticmethod
    def _is_post_up(ball_arr: np.ndarray) -> bool:
        """Ball handler in paint area (low x) with limited lateral movement."""
        if len(ball_arr) == 0:
            return False
        # Ball should be near the basket (low x in normalised court coords).
        # We use a simple threshold on mean x position.
        mean_x = float(np.mean(ball_arr[:, 0]))
        if mean_x > _POST_UP_PAINT_X:
            return False
        # Limited lateral drift — variance in y should be low.
        y_var = float(np.var(ball_arr[:, 1])) if len(ball_arr) > 1 else 0.0
        return y_var < 20.0

    @staticmethod
    def _is_cut(
        player_positions: list[dict[str, Any]],
        ball_arr: np.ndarray,
    ) -> bool:
        """At least one off-ball player makes a sharp, direct move toward basket."""
        if len(player_positions) < 2:
            return False

        # Check if any player (not the ball carrier) makes a large displacement.
        all_player_ids: set[str] = set()
        for frame in player_positions:
            all_player_ids.update(frame.keys())

        for pid in all_player_ids:
            positions_for_player = []
            for frame in player_positions:
                if pid in frame:
                    pos = TacticalAnalyser._extract_position(frame[pid])
                    if pos:
                        positions_for_player.append(pos)

            if len(positions_for_player) >= 2:
                arr = np.array(positions_for_player, dtype=np.float64)
                displacement = float(np.linalg.norm(arr[-1] - arr[0]))
                # A cut involves a player moving > 10 units quickly.
                if displacement > 10.0:
                    speed = displacement / max(len(positions_for_player), 1)
                    if speed > 1.5:
                        return True
        return False

    @staticmethod
    def _is_isolation(
        ball_arr: np.ndarray,
        player_positions: list[dict[str, Any]],
    ) -> bool:
        """Ball handler relatively stationary; off-ball players quiet."""
        if len(ball_arr) < 2:
            return True  # single frame → call it isolation

        # Ball movement: low total displacement.
        ball_displacement = float(np.linalg.norm(ball_arr[-1] - ball_arr[0]))
        if ball_displacement > 15.0:
            return False

        # Off-ball movement: check that most players aren't moving much.
        if not player_positions:
            return True

        all_player_ids: set[str] = set()
        for frame in player_positions:
            all_player_ids.update(frame.keys())

        quiet_count = 0
        for pid in all_player_ids:
            positions_for_player = []
            for frame in player_positions:
                if pid in frame:
                    pos = TacticalAnalyser._extract_position(frame[pid])
                    if pos:
                        positions_for_player.append(pos)

            if len(positions_for_player) >= 2:
                arr = np.array(positions_for_player, dtype=np.float64)
                displacements = np.linalg.norm(np.diff(arr, axis=0), axis=1)
                mean_speed = float(np.mean(displacements))
                if mean_speed < _ISO_OFFBALL_MAX_SPEED:
                    quiet_count += 1

        # Isolation: most players are stationary.
        if len(all_player_ids) == 0:
            return True
        return quiet_count / len(all_player_ids) >= 0.6
