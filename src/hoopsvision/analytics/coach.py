"""
Coach analytics for HoopsVision.

Pure numpy calculations — no ML dependencies required.

Metrics:
    - ATO Efficiency: after-timeout play success rate and PPP
    - Rotation Optimisation: adjusted plus-minus, optimal lineup finding
    - Tactical Audit: offensive set and defensive scheme identification
    - CoachSummary: aggregate coaching metrics
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hoopsvision.analytics.player import PlayType


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TimeoutPlay:
    """A single after-timeout possession."""

    timeout_frame: int
    play_start_frame: int
    play_end_frame: int
    points_scored: int          # points scored on the ATO possession
    play_type: PlayType


@dataclass
class LineupUnit:
    """Five-player lineup and their combined statistics."""

    player_ids: tuple[str, ...]     # exactly 5 player IDs
    minutes_together: float
    plus_minus: float               # raw +/- while this lineup was on court
    offensive_rating: float         # points scored per 100 possessions
    defensive_rating: float         # points allowed per 100 possessions


@dataclass
class TacticalSet:
    """An identified offensive or defensive scheme."""

    name: str
    frequency: int          # number of times identified in the game
    success_rate: float     # fraction of possessions scoring
    avg_points: float       # average points per possession


@dataclass
class CoachSummary:
    """Aggregate coaching metrics for a game or period."""

    coach_name: str
    ato_efficiency: float           # fraction of ATO possessions that score
    ato_ppp: float                  # points per ATO possession
    best_lineups: list[LineupUnit]  # sorted by adjusted plus-minus
    offensive_sets: list[TacticalSet]
    defensive_schemes: list[TacticalSet]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Opponent strength adjustment factor for adjusted plus-minus.
# Simple version: weight raw +/- by net rating differential.
_APM_NET_RATING_WEIGHT: float = 0.1

# Defensive scheme classification thresholds.
_ZONE_SPACING_THRESHOLD: float = 8.0   # units — wide spacing = zone tendency
_PRESS_SPEED_THRESHOLD: float = 5.0    # units/frame — rapid recovery = press

# Offensive set classification — minimum consecutive play frames.
_SET_MIN_FRAMES: int = 15


# ---------------------------------------------------------------------------
# CoachAnalytics
# ---------------------------------------------------------------------------


class CoachAnalytics:
    """Compute coaching-level analytics from lineup and play event data."""

    # ------------------------------------------------------------------
    # ATO Efficiency
    # ------------------------------------------------------------------

    def calculate_ato_efficiency(self, timeout_plays: list[TimeoutPlay]) -> float:
        """Fraction of after-timeout possessions that produce at least 1 point.

        Parameters
        ----------
        timeout_plays:
            All after-timeout possessions in the game.

        Returns
        -------
        Success rate in [0.0, 1.0].
        """
        if not timeout_plays:
            return 0.0
        scoring = sum(1 for tp in timeout_plays if tp.points_scored > 0)
        return scoring / len(timeout_plays)

    def calculate_ato_ppp(self, timeout_plays: list[TimeoutPlay]) -> float:
        """Points per after-timeout possession.

        Parameters
        ----------
        timeout_plays:
            All after-timeout possessions in the game.

        Returns
        -------
        Average points per ATO possession (float >= 0).
        """
        if not timeout_plays:
            return 0.0
        total = sum(tp.points_scored for tp in timeout_plays)
        return total / len(timeout_plays)

    # ------------------------------------------------------------------
    # Rotation Optimisation
    # ------------------------------------------------------------------

    def calculate_adjusted_plus_minus(
        self,
        lineups: list[LineupUnit],
    ) -> dict[tuple[str, ...], float]:
        """Adjusted plus-minus controlling for opponent strength proxy.

        Adjustment logic: net rating (off - def) used as a simple proxy
        for lineup quality.  The adjusted +/- blends raw +/- with the
        net rating differential to reduce noise from small sample sizes.

        Parameters
        ----------
        lineups:
            List of five-player lineup units with stats.

        Returns
        -------
        Mapping from player_ids tuple to adjusted plus-minus value.
        """
        result: dict[tuple[str, ...], float] = {}
        for lineup in lineups:
            net_rating = lineup.offensive_rating - lineup.defensive_rating
            # Adjusted +/-: blend of raw +/- and net rating.
            adjusted = lineup.plus_minus + net_rating * _APM_NET_RATING_WEIGHT
            result[lineup.player_ids] = float(adjusted)
        return result

    def find_optimal_lineups(
        self,
        lineups: list[LineupUnit],
        min_minutes: float = 5.0,
    ) -> list[LineupUnit]:
        """Return lineups sorted by adjusted plus-minus, filtered by minutes.

        Parameters
        ----------
        lineups:
            All lineup units to evaluate.
        min_minutes:
            Minimum minutes together to be included (filters small samples).

        Returns
        -------
        Filtered, sorted list of LineupUnit objects (best first).
        """
        if not lineups:
            return []

        eligible = [lu for lu in lineups if lu.minutes_together >= min_minutes]
        if not eligible:
            return []

        apm = self.calculate_adjusted_plus_minus(eligible)
        return sorted(eligible, key=lambda lu: apm[lu.player_ids], reverse=True)

    # ------------------------------------------------------------------
    # Tactical Audit
    # ------------------------------------------------------------------

    def identify_offensive_sets(self, play_events: list[Any]) -> list[TacticalSet]:
        """Classify offensive plays into named sets and aggregate stats.

        Uses event metadata (play_type, points, metadata fields) to
        identify recurring offensive patterns.

        Parameters
        ----------
        play_events:
            PlayEvent ORM objects or dicts with keys:
            ``event_type``, ``points`` (optional), ``metadata`` (optional).

        Returns
        -------
        List of TacticalSet objects sorted by frequency descending.
        """
        if not play_events:
            return []

        buckets: dict[str, list[int]] = {}

        for event in play_events:
            set_name = self._classify_offensive_set(event)
            points = self._extract_points(event)
            buckets.setdefault(set_name, []).append(points)

        return self._aggregate_buckets(buckets)

    def identify_defensive_schemes(self, play_events: list[Any]) -> list[TacticalSet]:
        """Classify defensive plays into named schemes.

        Recognised schemes: man-to-man, zone 2-3, zone 3-2, press, none.

        Parameters
        ----------
        play_events:
            PlayEvent ORM objects or dicts.

        Returns
        -------
        List of TacticalSet objects sorted by frequency descending.
        """
        if not play_events:
            return []

        buckets: dict[str, list[int]] = {}

        for event in play_events:
            scheme = self._classify_defensive_scheme(event)
            points = self._extract_points(event)
            buckets.setdefault(scheme, []).append(points)

        return self._aggregate_buckets(buckets)

    # ------------------------------------------------------------------
    # Coach Summary
    # ------------------------------------------------------------------

    def generate_summary(
        self,
        coach_name: str,
        timeout_plays: list[TimeoutPlay],
        lineups: list[LineupUnit],
        play_events: list[Any],
    ) -> CoachSummary:
        """Build an aggregate coaching summary.

        Parameters
        ----------
        coach_name:
            Human-readable coach name.
        timeout_plays:
            All ATO possessions.
        lineups:
            All five-player lineup units.
        play_events:
            Raw play events for tactical classification.

        Returns
        -------
        CoachSummary dataclass.
        """
        ato_efficiency = self.calculate_ato_efficiency(timeout_plays)
        ato_ppp = self.calculate_ato_ppp(timeout_plays)
        best_lineups = self.find_optimal_lineups(lineups, min_minutes=5.0)
        offensive_sets = self.identify_offensive_sets(play_events)
        defensive_schemes = self.identify_defensive_schemes(play_events)

        return CoachSummary(
            coach_name=coach_name,
            ato_efficiency=ato_efficiency,
            ato_ppp=ato_ppp,
            best_lineups=best_lineups,
            offensive_sets=offensive_sets,
            defensive_schemes=defensive_schemes,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_offensive_set(event: Any) -> str:
        """Map an event to an offensive set name."""
        # Support both ORM objects (with metadata_ attribute) and dicts.
        if isinstance(event, dict):
            meta = event.get("metadata", {}) or {}
            event_type = event.get("event_type", "")
        else:
            meta = getattr(event, "metadata_", {}) or {}
            event_type = str(getattr(event, "event_type", ""))

        play_type = meta.get("play_type", "")

        if play_type:
            return str(play_type)

        # Fallback: classify by event_type string keywords.
        if "transition" in event_type or "fast_break" in event_type:
            return "transition"
        if "post" in event_type:
            return "post_up"
        if "pick" in event_type or "pnr" in event_type:
            return "pick_and_roll"
        if "iso" in event_type:
            return "isolation"
        return "set_play"

    @staticmethod
    def _classify_defensive_scheme(event: Any) -> str:
        """Map an event to a defensive scheme name."""
        if isinstance(event, dict):
            meta = event.get("metadata", {}) or {}
        else:
            meta = getattr(event, "metadata_", {}) or {}

        scheme = meta.get("defense", meta.get("defensive_scheme", ""))
        if scheme:
            return str(scheme)

        # Default to man-to-man when no metadata is available.
        return "man_to_man"

    @staticmethod
    def _extract_points(event: Any) -> int:
        """Extract points scored from an event object or dict."""
        if isinstance(event, dict):
            return int(event.get("points", 0))
        meta = getattr(event, "metadata_", {}) or {}
        return int(meta.get("points", 0))

    @staticmethod
    def _aggregate_buckets(buckets: dict[str, list[int]]) -> list[TacticalSet]:
        """Turn name → points lists into sorted TacticalSet objects."""
        sets = []
        for name, points_list in buckets.items():
            freq = len(points_list)
            total = sum(points_list)
            scoring = sum(1 for p in points_list if p > 0)
            sets.append(
                TacticalSet(
                    name=name,
                    frequency=freq,
                    success_rate=scoring / freq if freq > 0 else 0.0,
                    avg_points=total / freq if freq > 0 else 0.0,
                )
            )
        return sorted(sets, key=lambda s: s.frequency, reverse=True)
