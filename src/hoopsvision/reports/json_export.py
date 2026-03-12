"""
JSON export for HoopsVision analysis results.

Handles serialisation of numpy types, UUIDs, datetimes, and enums
that arise naturally from the vision and analytics pipelines.
"""

from __future__ import annotations

import enum
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Custom encoder
# ---------------------------------------------------------------------------


class HoopsVisionJSONEncoder(json.JSONEncoder):
    """
    JSON encoder that handles the non-standard types produced by the
    HoopsVision pipeline:

    - numpy arrays  → list
    - numpy scalars → int / float
    - uuid.UUID     → str
    - datetime      → ISO-8601 str
    - enum.Enum     → .value  (or str for str-enums)
    """

    def default(self, obj: Any) -> Any:  # noqa: ANN401
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, uuid.UUID):
            return str(obj)
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, enum.Enum):
            return obj.value
        return super().default(obj)


# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------


@dataclass
class ExportData:
    """
    Full analysis export for a single processed video.

    All fields map directly to what the analytics and vision engines produce.
    coach_metrics is optional — not every clip has coach-level data.
    """

    video_id: str
    source: str
    duration: float
    frames_processed: int
    fps: float
    players: list[dict[str, Any]]
    events: list[dict[str, Any]]
    coach_metrics: dict[str, Any] | None
    model_versions: dict[str, str]


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------


class JSONExporter:
    """Serialises HoopsVision analysis results to JSON files."""

    def __init__(self, pretty: bool = True) -> None:
        self.pretty = pretty
        self._indent: int | None = 2 if pretty else None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def export(self, data: ExportData, output_path: str) -> str:
        """
        Serialise *data* and write to *output_path*.

        Returns the resolved output path so callers can chain operations
        without having to track the path themselves.
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict(data)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, cls=HoopsVisionJSONEncoder, indent=self._indent)
        return output_path

    def export_player_tracking(
        self, video_id: str, frames: list[dict[str, Any]], output_path: str
    ) -> str:
        """
        Write per-frame tracking data for a single video.

        The output schema is intentionally minimal — video_id + frames —
        so downstream tools can ingest it without needing the full
        ExportData envelope.
        """
        payload: dict[str, Any] = {
            "video_id": video_id,
            "frame_count": len(frames),
            "frames": frames,
        }
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, cls=HoopsVisionJSONEncoder, indent=self._indent)
        return output_path

    def to_dict(self, data: ExportData) -> dict[str, Any]:
        """Convert *data* to a plain dict suitable for JSON serialisation."""
        return asdict(data)
