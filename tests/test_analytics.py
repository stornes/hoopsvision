"""
Tests for hoopsvision.analytics — PlayerAnalytics, CoachAnalytics, TacticalAnalyser.

All tests use synthetic / constructed data only.
No ML models, no GPU, no database connections required.
"""

from __future__ import annotations

import pytest

from hoopsvision.analytics.player import (
    PlayType,
    PlayerAnalytics,
    PossessionResult,
)
from hoopsvision.analytics.coach import (
    CoachAnalytics,
    LineupUnit,
    TimeoutPlay,
)
from hoopsvision.analytics.tactical import TacticalAnalyser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_positions(
    n: int,
    start: tuple[float, float] = (0.0, 0.0),
    step: tuple[float, float] = (1.0, 0.0),
) -> list[tuple[float, float]]:
    """Generate a list of (x, y) positions stepping linearly."""
    return [(start[0] + i * step[0], start[1] + i * step[1]) for i in range(n)]


def _stationary_positions(n: int, pos: tuple[float, float] = (10.0, 10.0)) -> list[tuple[float, float]]:
    return [pos] * n


def _timestamps_ms(n: int, fps: int = 30) -> list[float]:
    """Return evenly spaced timestamps for n frames at given fps."""
    frame_ms = 1000.0 / fps
    return [i * frame_ms for i in range(n)]


# ---------------------------------------------------------------------------
# PlayerAnalytics — Shot Load
# ---------------------------------------------------------------------------


class TestShotLoad:
    def setup_method(self) -> None:
        self.analytics = PlayerAnalytics(fps=30)

    def test_shot_load_moving_player(self) -> None:
        """A player who moved a lot before the shot should have high load."""
        n = 300  # 10 seconds at 30 fps
        # Player moves 2 units per frame — significant distance
        poses = _make_positions(n, step=(2.0, 0.0))
        timestamps = _timestamps_ms(n)
        shot_frame = n - 1

        load = self.analytics.calculate_shot_load(poses, timestamps, shot_frame, window_seconds=5.0)

        assert 0.0 <= load <= 100.0
        assert load > 10.0, "Active player should have measurable load"

    def test_shot_load_stationary_player(self) -> None:
        """A player who did not move should have zero or near-zero shot load."""
        n = 300
        poses = _stationary_positions(n)
        timestamps = _timestamps_ms(n)
        shot_frame = n - 1

        load = self.analytics.calculate_shot_load(poses, timestamps, shot_frame, window_seconds=5.0)

        assert load == pytest.approx(0.0, abs=1.0)

    def test_shot_load_respects_window(self) -> None:
        """Shot load only considers movement within the window before the shot."""
        n = 300
        # Move for first 5 seconds (150 frames), stationary for next 5 seconds
        poses = _make_positions(150, step=(2.0, 0.0)) + _stationary_positions(150, pos=(300.0, 0.0))
        timestamps = _timestamps_ms(n)
        shot_frame = n - 1

        # 5-second window: only stationary portion → low load
        load_short = self.analytics.calculate_shot_load(poses, timestamps, shot_frame, window_seconds=5.0)
        # 10-second window: includes moving portion → higher load
        load_long = self.analytics.calculate_shot_load(poses, timestamps, shot_frame, window_seconds=9.0)

        assert load_long > load_short

    def test_shot_load_at_start(self) -> None:
        """Shot at frame 0 with no history yields 0 load."""
        n = 10
        poses = _make_positions(n, step=(5.0, 0.0))
        timestamps = _timestamps_ms(n)

        load = self.analytics.calculate_shot_load(poses, timestamps, shot_frame=0, window_seconds=5.0)
        assert load == pytest.approx(0.0, abs=1e-6)

    def test_shot_load_normalised_to_100(self) -> None:
        """Shot load must never exceed 100."""
        n = 300
        # Extreme movement — fast directional changes every frame
        import math
        poses = [(math.sin(i * 0.5) * 50.0, math.cos(i * 0.5) * 50.0) for i in range(n)]
        timestamps = _timestamps_ms(n)
        shot_frame = n - 1

        load = self.analytics.calculate_shot_load(poses, timestamps, shot_frame, window_seconds=5.0)
        assert 0.0 <= load <= 100.0


# ---------------------------------------------------------------------------
# PlayerAnalytics — Defensive Gravity
# ---------------------------------------------------------------------------


class TestDefensiveGravity:
    def setup_method(self) -> None:
        self.analytics = PlayerAnalytics(fps=30)

    def test_gravity_high_when_defenders_displaced(self) -> None:
        """Defenders far from their zone when near a player → high gravity."""
        # Player at (25, 25)
        player_positions = [(25.0, 25.0)] * 10
        # Each frame: 3 defenders all far from the player's position
        defender_positions = [
            [(30.0, 30.0), (35.0, 35.0), (40.0, 40.0)]
        ] * 10

        gravity = self.analytics.calculate_defensive_gravity(
            player_positions, defender_positions
        )
        assert 0.0 <= gravity <= 100.0

    def test_gravity_low_when_defenders_clustered_away(self) -> None:
        """Defenders far from player and not displaced → low gravity effect."""
        # Player at origin; defenders all very far and bunched elsewhere
        player_positions = [(0.0, 0.0)] * 10
        # Defenders 200+ units away — outside any reasonable proximity
        defender_positions = [
            [(200.0, 200.0), (210.0, 200.0), (205.0, 210.0)]
        ] * 10

        gravity = self.analytics.calculate_defensive_gravity(
            player_positions, defender_positions
        )
        assert gravity == pytest.approx(0.0, abs=5.0)

    def test_gravity_returns_float_in_range(self) -> None:
        player_positions = [(10.0, 10.0), (12.0, 10.0), (14.0, 10.0)]
        defender_positions = [
            [(15.0, 15.0), (20.0, 20.0)],
            [(16.0, 15.0), (21.0, 20.0)],
            [(17.0, 15.0), (22.0, 20.0)],
        ]
        gravity = self.analytics.calculate_defensive_gravity(
            player_positions, defender_positions
        )
        assert isinstance(gravity, float)
        assert 0.0 <= gravity <= 100.0

    def test_gravity_empty_defenders(self) -> None:
        """No defenders → gravity is 0."""
        player_positions = [(10.0, 10.0)] * 5
        defender_positions: list[list[tuple[float, float]]] = [[] for _ in range(5)]
        gravity = self.analytics.calculate_defensive_gravity(player_positions, defender_positions)
        assert gravity == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# PlayerAnalytics — PPP
# ---------------------------------------------------------------------------


class TestPPP:
    def setup_method(self) -> None:
        self.analytics = PlayerAnalytics(fps=30)

    def _make_possessions(
        self,
        play_type: PlayType,
        points_list: list[int],
    ) -> list[PossessionResult]:
        return [
            PossessionResult(
                play_type=play_type,
                points_scored=pts,
                player_id="player_1",
                timestamp_ms=float(i * 1000),
            )
            for i, pts in enumerate(points_list)
        ]

    def test_ppp_basic(self) -> None:
        """3 possessions: 0, 2, 2 points = 4/3 PPP."""
        possessions = self._make_possessions(PlayType.ISOLATION, [0, 2, 2])
        result = self.analytics.calculate_ppp(possessions)
        assert result[PlayType.ISOLATION] == pytest.approx(4.0 / 3.0, rel=1e-4)

    def test_ppp_all_zeros(self) -> None:
        """All scoreless possessions → PPP = 0."""
        possessions = self._make_possessions(PlayType.SPOT_UP, [0, 0, 0, 0])
        result = self.analytics.calculate_ppp(possessions)
        assert result[PlayType.SPOT_UP] == pytest.approx(0.0)

    def test_ppp_transition_scoring(self) -> None:
        """Transition plays: 2, 2, 3 points = 7/3."""
        possessions = self._make_possessions(PlayType.TRANSITION, [2, 2, 3])
        result = self.analytics.calculate_ppp(possessions)
        assert result[PlayType.TRANSITION] == pytest.approx(7.0 / 3.0, rel=1e-4)

    def test_ppp_filter_by_play_type(self) -> None:
        """Filtering by play type returns only that type's PPP."""
        iso = self._make_possessions(PlayType.ISOLATION, [0, 2])
        pnr = self._make_possessions(PlayType.PICK_AND_ROLL, [2, 2, 2])
        possessions = iso + pnr

        result = self.analytics.calculate_ppp(possessions, play_type=PlayType.PICK_AND_ROLL)
        assert PlayType.PICK_AND_ROLL in result
        assert result[PlayType.PICK_AND_ROLL] == pytest.approx(2.0)
        # Isolation should not appear when filtered
        assert PlayType.ISOLATION not in result

    def test_ppp_multiple_play_types(self) -> None:
        """Multiple play types all appear in result."""
        possessions = (
            self._make_possessions(PlayType.ISOLATION, [0, 2, 0])
            + self._make_possessions(PlayType.POST_UP, [2, 2, 2])
            + self._make_possessions(PlayType.CUT, [2])
        )
        result = self.analytics.calculate_ppp(possessions)
        assert PlayType.ISOLATION in result
        assert PlayType.POST_UP in result
        assert PlayType.CUT in result
        assert result[PlayType.POST_UP] == pytest.approx(2.0)

    def test_ppp_empty_possessions(self) -> None:
        """Empty possession list returns empty dict."""
        result = self.analytics.calculate_ppp([])
        assert result == {}

    def test_ppp_insufficient_sample_excluded(self) -> None:
        """Play types with 0 possessions after filtering are excluded."""
        possessions = self._make_possessions(PlayType.HANDOFF, [2, 2])
        result = self.analytics.calculate_ppp(possessions, play_type=PlayType.ISOLATION)
        assert PlayType.ISOLATION not in result


# ---------------------------------------------------------------------------
# PlayerAnalytics — Player Summary
# ---------------------------------------------------------------------------


class TestPlayerSummary:
    def setup_method(self) -> None:
        self.analytics = PlayerAnalytics(fps=30)

    def test_generate_summary_basic(self) -> None:
        """Summary combines metrics correctly."""
        from unittest.mock import MagicMock
        mock_metrics = MagicMock()
        mock_metrics.shot_load = 45.0
        mock_metrics.defensive_gravity = 62.0
        mock_metrics.minutes_played = 28.5
        mock_metrics.ppp_isolation = 0.85
        mock_metrics.ppp_pnr = 1.10
        mock_metrics.ppp_transition = 1.30

        possessions = [
            PossessionResult(PlayType.ISOLATION, 2, "p1", 1000.0),
            PossessionResult(PlayType.ISOLATION, 0, "p1", 2000.0),
            PossessionResult(PlayType.TRANSITION, 2, "p1", 3000.0),
            PossessionResult(PlayType.TRANSITION, 3, "p1", 4000.0),
        ]

        summary = self.analytics.generate_summary("p1", "LeBron James", mock_metrics, possessions)

        assert summary.player_id == "p1"
        assert summary.name == "LeBron James"
        assert summary.minutes_played == pytest.approx(28.5)
        assert summary.shot_load_avg == pytest.approx(45.0)
        assert summary.defensive_gravity == pytest.approx(62.0)
        assert summary.total_points == 7  # 2 + 0 + 2 + 3
        assert isinstance(summary.ppp_by_type, dict)
        assert isinstance(summary.efficiency_rating, float)

    def test_generate_summary_zero_possessions(self) -> None:
        """Summary handles empty possession list without error."""
        from unittest.mock import MagicMock
        mock_metrics = MagicMock()
        mock_metrics.shot_load = None
        mock_metrics.defensive_gravity = None
        mock_metrics.minutes_played = 0.0
        mock_metrics.ppp_isolation = None
        mock_metrics.ppp_pnr = None
        mock_metrics.ppp_transition = None

        summary = self.analytics.generate_summary("p2", "Unknown", mock_metrics, [])
        assert summary.total_points == 0
        assert summary.ppp_by_type == {}


# ---------------------------------------------------------------------------
# CoachAnalytics — ATO Efficiency
# ---------------------------------------------------------------------------


class TestATOEfficiency:
    def setup_method(self) -> None:
        self.analytics = CoachAnalytics()

    def _make_plays(self, scores: list[int]) -> list[TimeoutPlay]:
        return [
            TimeoutPlay(
                timeout_frame=i * 300,
                play_start_frame=i * 300 + 10,
                play_end_frame=i * 300 + 60,
                points_scored=pts,
                play_type=PlayType.ISOLATION,
            )
            for i, pts in enumerate(scores)
        ]

    def test_ato_efficiency_three_of_five(self) -> None:
        """3 scoring plays out of 5 = 0.6."""
        plays = self._make_plays([2, 0, 3, 0, 2])
        efficiency = self.analytics.calculate_ato_efficiency(plays)
        assert efficiency == pytest.approx(0.6)

    def test_ato_efficiency_all_score(self) -> None:
        plays = self._make_plays([2, 2, 3])
        efficiency = self.analytics.calculate_ato_efficiency(plays)
        assert efficiency == pytest.approx(1.0)

    def test_ato_efficiency_none_score(self) -> None:
        plays = self._make_plays([0, 0, 0])
        efficiency = self.analytics.calculate_ato_efficiency(plays)
        assert efficiency == pytest.approx(0.0)

    def test_ato_efficiency_empty(self) -> None:
        assert self.analytics.calculate_ato_efficiency([]) == pytest.approx(0.0)

    def test_ato_ppp_calculation(self) -> None:
        """ATO PPP = total points / number of possessions."""
        plays = self._make_plays([2, 0, 3, 0, 2])  # 7 points / 5 possessions
        ppp = self.analytics.calculate_ato_ppp(plays)
        assert ppp == pytest.approx(7.0 / 5.0)

    def test_ato_ppp_empty(self) -> None:
        assert self.analytics.calculate_ato_ppp([]) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# CoachAnalytics — Rotation Optimisation
# ---------------------------------------------------------------------------


class TestRotationOptimisation:
    def setup_method(self) -> None:
        self.analytics = CoachAnalytics()

    def _make_lineup(
        self,
        player_ids: tuple[str, ...],
        minutes: float,
        plus_minus: float,
        off_rating: float = 110.0,
        def_rating: float = 105.0,
    ) -> LineupUnit:
        return LineupUnit(
            player_ids=player_ids,
            minutes_together=minutes,
            plus_minus=plus_minus,
            offensive_rating=off_rating,
            defensive_rating=def_rating,
        )

    def test_adjusted_plus_minus_returns_dict(self) -> None:
        lineups = [
            self._make_lineup(("p1", "p2", "p3", "p4", "p5"), 12.0, 8.0),
            self._make_lineup(("p1", "p2", "p3", "p6", "p7"), 8.0, -3.0),
        ]
        result = self.analytics.calculate_adjusted_plus_minus(lineups)
        assert isinstance(result, dict)
        assert len(result) == 2

    def test_adjusted_plus_minus_ordering(self) -> None:
        """Better lineup has higher adjusted plus-minus."""
        good = self._make_lineup(("a", "b", "c", "d", "e"), 20.0, 15.0, off_rating=120.0, def_rating=100.0)
        bad = self._make_lineup(("f", "g", "h", "i", "j"), 20.0, -10.0, off_rating=95.0, def_rating=115.0)
        result = self.analytics.calculate_adjusted_plus_minus([good, bad])
        assert result[good.player_ids] > result[bad.player_ids]

    def test_find_optimal_lineups_filters_by_minutes(self) -> None:
        lineups = [
            self._make_lineup(("a", "b", "c", "d", "e"), 10.0, 15.0),
            self._make_lineup(("f", "g", "h", "i", "j"), 3.0, 20.0),  # below threshold
        ]
        optimal = self.analytics.find_optimal_lineups(lineups, min_minutes=5.0)
        assert len(optimal) == 1
        assert optimal[0].player_ids == ("a", "b", "c", "d", "e")

    def test_find_optimal_lineups_sorted_by_plus_minus(self) -> None:
        lineups = [
            self._make_lineup(("a", "b", "c", "d", "e"), 10.0, 5.0),
            self._make_lineup(("f", "g", "h", "i", "j"), 10.0, 12.0),
            self._make_lineup(("k", "l", "m", "n", "o"), 10.0, -2.0),
        ]
        optimal = self.analytics.find_optimal_lineups(lineups, min_minutes=5.0)
        assert len(optimal) == 3
        # Should be sorted descending by adjusted plus-minus
        pm_values = [
            self.analytics.calculate_adjusted_plus_minus(lineups)[lu.player_ids]
            for lu in optimal
        ]
        assert pm_values == sorted(pm_values, reverse=True)

    def test_find_optimal_lineups_empty(self) -> None:
        assert self.analytics.find_optimal_lineups([], min_minutes=5.0) == []


# ---------------------------------------------------------------------------
# CoachAnalytics — Coach Summary
# ---------------------------------------------------------------------------


class TestCoachSummary:
    def setup_method(self) -> None:
        self.analytics = CoachAnalytics()

    def test_generate_summary_structure(self) -> None:
        timeout_plays = [
            TimeoutPlay(0, 10, 60, 2, PlayType.ISOLATION),
            TimeoutPlay(300, 310, 360, 0, PlayType.SPOT_UP),
            TimeoutPlay(600, 610, 660, 3, PlayType.TRANSITION),
        ]
        lineups = [
            LineupUnit(("p1", "p2", "p3", "p4", "p5"), 15.0, 8.0, 112.0, 104.0),
        ]
        play_events: list = []  # empty is valid

        summary = self.analytics.generate_summary(
            "Coach Stevens", timeout_plays, lineups, play_events
        )

        assert summary.coach_name == "Coach Stevens"
        assert 0.0 <= summary.ato_efficiency <= 1.0
        assert summary.ato_ppp >= 0.0
        assert isinstance(summary.best_lineups, list)
        assert isinstance(summary.offensive_sets, list)
        assert isinstance(summary.defensive_schemes, list)


# ---------------------------------------------------------------------------
# TacticalAnalyser — Play Classification
# ---------------------------------------------------------------------------


class TestTacticalAnalyser:
    def setup_method(self) -> None:
        self.analyser = TacticalAnalyser(fps=30)

    def _make_player_dicts(
        self,
        n_frames: int,
        n_players: int = 5,
        positions: list[list[tuple[float, float]]] | None = None,
    ) -> list[dict]:
        """Build player_positions as list of dicts (frame → player data)."""
        result = []
        for f in range(n_frames):
            frame_data: dict = {}
            for p in range(n_players):
                if positions:
                    pos = positions[f][p] if f < len(positions) and p < len(positions[f]) else (float(p * 5), 25.0)
                else:
                    pos = (float(p * 5), 25.0)
                frame_data[f"player_{p}"] = {
                    "position": pos,
                    "player_id": f"player_{p}",
                }
            result.append(frame_data)
        return result

    def test_detect_fast_break_high_speed(self) -> None:
        """Ball moving rapidly from backcourt to frontcourt triggers fast break."""
        # Ball moves 10 units per frame — well above threshold
        ball_positions = [(float(i * 10), 25.0) for i in range(30)]
        assert self.analyser.detect_fast_break(ball_positions, threshold_speed=5.0) is True

    def test_detect_fast_break_stationary(self) -> None:
        """Ball not moving → no fast break."""
        ball_positions = [(25.0, 25.0)] * 30
        assert self.analyser.detect_fast_break(ball_positions, threshold_speed=5.0) is False

    def test_classify_play_transition(self) -> None:
        """Fast ball movement classifies as TRANSITION."""
        # Ball moves from x=0 to x=300 over 30 frames — rapid transition
        ball_positions = [(float(i * 10), 25.0) for i in range(30)]
        player_positions = self._make_player_dicts(30)
        result = self.analyser.classify_play(player_positions, ball_positions, duration_frames=30)
        assert result == PlayType.TRANSITION

    def test_classify_play_isolation(self) -> None:
        """Stationary ball handler, no screens, no movement → ISOLATION."""
        # Ball stays in one spot
        ball_positions = [(30.0, 25.0)] * 60
        # One player near ball, rest far away and stationary
        player_positions = self._make_player_dicts(60)
        result = self.analyser.classify_play(player_positions, ball_positions, duration_frames=60)
        assert result == PlayType.ISOLATION

    def test_segment_possessions_basic(self) -> None:
        """Segmentation groups play events into possession chunks."""
        # Shot event then new possession
        play_events = [
            {"frame": 0, "event_type": "shot", "points": 2},
            {"frame": 90, "event_type": "shot", "points": 0},
            {"frame": 200, "event_type": "shot", "points": 3},
        ]
        segments = self.analyser.segment_possessions(play_events, shot_clock=24.0)
        assert isinstance(segments, list)
        assert len(segments) >= 1

    def test_segment_possessions_empty(self) -> None:
        assert self.analyser.segment_possessions([], shot_clock=24.0) == []

    def test_detect_screens_returns_list(self) -> None:
        """Screen detection always returns a list."""
        player_positions = self._make_player_dicts(10)
        screens = self.analyser.detect_screens(player_positions)
        assert isinstance(screens, list)
