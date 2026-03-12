"""
Scout comparison — side-by-side metric analysis for players and coaches.

Produces structured comparison results and both programmatic (dataclass)
and human-readable (ASCII table via rich) output formats.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rich.console import Console
from rich.table import Table

# ---------------------------------------------------------------------------
# Data contract
# ---------------------------------------------------------------------------

_DEFAULT_PLAYER_METRICS = [
    "minutes_played",
    "points",
    "shot_load_avg",
    "defensive_gravity",
    "ppp_overall",
]

_DEFAULT_COACH_METRICS = [
    "ato_efficiency",
    "ato_ppp",
    "best_lineup_rating",
]


@dataclass
class ComparisonResult:
    """
    The output of a scout comparison run.

    *entities* — the raw player/coach dicts passed in (name, team, metrics).
    *metrics*  — ordered list of metric names that were evaluated.
    *values*   — metric_name -> list of floats, one per entity (same order as entities).
    *advantages* — metric_name -> index of the entity with the best value.
                   Ties go to index 0.
    *summary*  — human-readable natural-language comparison.
    """

    entities: list[dict[str, Any]]
    metrics: list[str]
    values: dict[str, list[float]] = field(default_factory=dict)
    advantages: dict[str, int] = field(default_factory=dict)
    summary: str = ""


# ---------------------------------------------------------------------------
# Comparison engine
# ---------------------------------------------------------------------------


class ScoutComparison:
    """
    Generates side-by-side scouting comparisons between players or coaches.

    Higher values are treated as better for all built-in metrics.
    If a metric is absent from a player dict the value defaults to 0.0
    so comparisons never raise on missing data.
    """

    def __init__(self) -> None:
        self._console = Console(highlight=False)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compare_players(
        self,
        players: list[dict[str, Any]],
        metrics: list[str] | None = None,
    ) -> ComparisonResult:
        """
        Compare *players* across *metrics*.

        If *metrics* is None the five default scouting metrics are used.
        """
        used_metrics = metrics if metrics is not None else _DEFAULT_PLAYER_METRICS
        return self._compare(players, used_metrics)

    def compare_coaches(
        self,
        coaches: list[dict[str, Any]],
        metrics: list[str] | None = None,
    ) -> ComparisonResult:
        """
        Compare *coaches* across *metrics*.

        If *metrics* is None the three default coach metrics are used.
        """
        used_metrics = metrics if metrics is not None else _DEFAULT_COACH_METRICS
        return self._compare(coaches, used_metrics)

    def to_table(self, result: ComparisonResult) -> str:
        """
        Render *result* as a formatted ASCII table and return it as a string.

        Uses rich internally but strips ANSI codes so the output is safe
        to embed in plain-text reports.
        """
        table = Table(title="Scout Comparison", show_header=True, header_style="bold")

        # Columns: Metric | Entity-0 | Entity-1 | ...
        table.add_column("Metric", style="dim", min_width=20)
        for entity in result.entities:
            name = entity.get("name", "Unknown")
            table.add_column(name, justify="right", min_width=12)
        table.add_column("Advantage", justify="center", min_width=14)

        for metric in result.metrics:
            vals = result.values.get(metric, [])
            adv_idx = result.advantages.get(metric, 0)
            adv_name = (
                result.entities[adv_idx].get("name", f"Entity {adv_idx}")
                if result.entities
                else "—"
            )

            row_cells: list[str] = [metric]
            for v in vals:
                row_cells.append(f"{v:.3f}")
            row_cells.append(adv_name)
            table.add_row(*row_cells)

        # Capture rich output to a string via a StringIO-backed console
        from io import StringIO

        buf = StringIO()
        console = Console(file=buf, highlight=False, no_color=True)
        console.print(table)
        return buf.getvalue()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compare(
        self,
        entities: list[dict[str, Any]],
        metrics: list[str],
    ) -> ComparisonResult:
        values: dict[str, list[float]] = {}
        advantages: dict[str, int] = {}

        for metric in metrics:
            metric_vals = [float(e.get(metric, 0.0)) for e in entities]
            values[metric] = metric_vals
            # Advantage: index of maximum; argmax-style, tie → 0
            best_idx = 0
            best_val = metric_vals[0] if metric_vals else 0.0
            for i, v in enumerate(metric_vals[1:], start=1):
                if v > best_val:
                    best_val = v
                    best_idx = i
            advantages[metric] = best_idx

        result = ComparisonResult(
            entities=entities,
            metrics=metrics,
            values=values,
            advantages=advantages,
        )
        result.summary = self._generate_summary(result)
        return result

    def _generate_summary(self, result: ComparisonResult) -> str:
        """
        Produce a compact natural-language summary of who leads in how many metrics.

        Example: "James Walker leads in 3/5 metrics. Marcus Hill leads in 2/5 metrics."
        """
        if not result.entities or not result.metrics:
            return "No data available for comparison."

        n_metrics = len(result.metrics)
        # Count advantages per entity index
        counts: list[int] = [0] * len(result.entities)
        for adv_idx in result.advantages.values():
            if adv_idx < len(counts):
                counts[adv_idx] += 1

        parts: list[str] = []
        for idx, entity in enumerate(result.entities):
            name = entity.get("name", f"Entity {idx}")
            parts.append(f"{name} leads in {counts[idx]}/{n_metrics} metrics.")

        return " ".join(parts)
