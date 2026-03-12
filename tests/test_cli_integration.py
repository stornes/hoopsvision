"""Integration tests for the HoopsVision CLI.

Uses Typer's CliRunner to exercise commands end-to-end with real temp files
and options.  Verifies argument parsing, exit codes, and output content.

No ML models, GPU, or external services required.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from hoopsvision.cli import app

runner = CliRunner()


# ---------------------------------------------------------------------------
# Helper: create a minimal temp video file
# ---------------------------------------------------------------------------


def _write_temp_video(path: Path) -> None:
    """Write a tiny 5-frame video to *path* using OpenCV.

    Falls back gracefully if OpenCV is unavailable.
    """
    try:
        import cv2  # type: ignore[import-untyped]
        import numpy as np
    except ImportError:
        # Without OpenCV, create a zero-byte placeholder.
        # The ingest command only logs and does not open the file yet.
        path.write_bytes(b"")
        return

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30, (640, 480))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        path2 = path.with_suffix(".avi")
        writer = cv2.VideoWriter(str(path2), fourcc, 30, (640, 480))
        path.rename(path2)  # won't exist; just ensure the fallback path works

    blank = __import__("numpy").zeros((480, 640, 3), dtype=__import__("numpy").uint8)
    for _ in range(5):
        writer.write(blank)
    writer.release()


# ---------------------------------------------------------------------------
# ingest command
# ---------------------------------------------------------------------------


class TestIngestCommandIntegration:
    def test_ingest_with_real_file_path_succeeds(self, tmp_path: Path):
        """ingest accepts a real filesystem path and exits 0."""
        video_file = tmp_path / "game.mp4"
        _write_temp_video(video_file)
        # Even if file is empty the scaffold ingest command just logs and exits 0
        video_file.write_bytes(b"placeholder") if not video_file.exists() else None

        result = runner.invoke(
            app,
            ["ingest", str(video_file), "--output-dir", str(tmp_path / "frames")],
        )
        assert result.exit_code == 0

    def test_ingest_output_dir_created(self, tmp_path: Path):
        """ingest creates the --output-dir path on disk."""
        output_dir = tmp_path / "extracted" / "frames"
        result = runner.invoke(
            app,
            ["ingest", "game.mp4", "--output-dir", str(output_dir)],
        )
        assert result.exit_code == 0
        assert output_dir.exists()

    def test_ingest_prints_source_in_output(self, tmp_path: Path):
        """ingest command echoes the source path in its output."""
        result = runner.invoke(
            app,
            ["ingest", "test_footage.mp4", "--output-dir", str(tmp_path)],
        )
        assert "test_footage.mp4" in result.output

    def test_ingest_fps_option_accepted(self, tmp_path: Path):
        """ingest --fps option is accepted without error."""
        result = runner.invoke(
            app,
            ["ingest", "game.mp4", "--fps", "25", "--output-dir", str(tmp_path)],
        )
        assert result.exit_code == 0

    def test_ingest_format_mp4_accepted(self, tmp_path: Path):
        """ingest --format mp4 is the default and works without error."""
        result = runner.invoke(
            app,
            ["ingest", "game.mp4", "--format", "mp4", "--output-dir", str(tmp_path)],
        )
        assert result.exit_code == 0

    def test_ingest_format_avi_accepted(self, tmp_path: Path):
        """ingest --format avi is accepted."""
        result = runner.invoke(
            app,
            ["ingest", "game.avi", "--format", "avi", "--output-dir", str(tmp_path)],
        )
        assert result.exit_code == 0

    def test_ingest_invalid_format_rejected(self, tmp_path: Path):
        """ingest --format mkv is not a valid VideoFormat and exits non-zero."""
        result = runner.invoke(
            app,
            ["ingest", "game.mkv", "--format", "mkv", "--output-dir", str(tmp_path)],
        )
        assert result.exit_code != 0

    def test_ingest_help_contains_source_param(self):
        """ingest --help output describes the source argument."""
        result = runner.invoke(app, ["ingest", "--help"])
        assert result.exit_code == 0
        assert "source" in result.output.lower() or "path" in result.output.lower()


# ---------------------------------------------------------------------------
# analyse command
# ---------------------------------------------------------------------------


class TestAnalyseCommandIntegration:
    def test_analyse_with_video_id_exits_zero(self):
        """analyse command with a video_id argument exits 0."""
        result = runner.invoke(app, ["analyse", "game-abc123"])
        assert result.exit_code == 0

    def test_analyse_prints_video_id_in_output(self):
        """analyse echoes the video_id in its output."""
        result = runner.invoke(app, ["analyse", "game-abc123"])
        assert "game-abc123" in result.output

    def test_analyse_no_gpu_flag(self):
        """analyse --no-gpu exits 0."""
        result = runner.invoke(app, ["analyse", "video-001", "--no-gpu"])
        assert result.exit_code == 0

    def test_analyse_models_option_accepted(self):
        """analyse --models detection,tracking exits 0."""
        result = runner.invoke(
            app, ["analyse", "video-001", "--models", "detection,tracking"]
        )
        assert result.exit_code == 0

    def test_analyse_models_output_includes_model_names(self):
        """analyse output contains the model names specified."""
        result = runner.invoke(
            app, ["analyse", "video-001", "--models", "detection,pose"]
        )
        assert "detection" in result.output or "pose" in result.output

    def test_analyse_requires_video_id(self):
        """analyse with no arguments exits non-zero."""
        result = runner.invoke(app, ["analyse"])
        assert result.exit_code != 0

    def test_analyse_help_contains_video_id_param(self):
        """analyse --help output describes the video_id argument."""
        result = runner.invoke(app, ["analyse", "--help"])
        assert result.exit_code == 0
        assert "video" in result.output.lower()


# ---------------------------------------------------------------------------
# report command
# ---------------------------------------------------------------------------


class TestReportCommandIntegration:
    def test_report_json_format_exits_zero(self, tmp_path: Path):
        """report --format json exits 0."""
        result = runner.invoke(
            app,
            ["report", "game-001", "--format", "json",
             "--output", str(tmp_path / "out.json")],
        )
        assert result.exit_code == 0

    def test_report_pdf_format_exits_zero(self, tmp_path: Path):
        """report --format pdf exits 0."""
        result = runner.invoke(
            app,
            ["report", "game-001", "--format", "pdf",
             "--output", str(tmp_path / "out.pdf")],
        )
        assert result.exit_code == 0

    def test_report_json_output_mentions_format(self, tmp_path: Path):
        """report --format json output contains 'JSON' or 'json'."""
        result = runner.invoke(
            app,
            ["report", "game-001", "--format", "json",
             "--output", str(tmp_path / "out.json")],
        )
        assert "json" in result.output.lower() or "JSON" in result.output

    def test_report_pdf_output_mentions_format(self, tmp_path: Path):
        """report --format pdf output contains 'PDF' or 'pdf'."""
        result = runner.invoke(
            app,
            ["report", "game-001", "--format", "pdf",
             "--output", str(tmp_path / "out.pdf")],
        )
        assert "pdf" in result.output.lower() or "PDF" in result.output

    def test_report_invalid_format_exits_nonzero(self):
        """report --format xml is not a valid ReportFormat and exits non-zero."""
        result = runner.invoke(app, ["report", "game-001", "--format", "xml"])
        assert result.exit_code != 0

    def test_report_output_path_echoed_in_output(self, tmp_path: Path):
        """report output shows the resolved output path."""
        out_path = tmp_path / "my_report.pdf"
        result = runner.invoke(
            app,
            ["report", "game-001", "--output", str(out_path)],
        )
        assert result.exit_code == 0
        # The resolved path should appear in the output
        assert "my_report.pdf" in result.output

    def test_report_with_template_option_exits_zero(self, tmp_path: Path):
        """report --template option is accepted."""
        result = runner.invoke(
            app,
            ["report", "game-001", "--template", "minimal",
             "--output", str(tmp_path / "out.pdf")],
        )
        assert result.exit_code == 0

    def test_report_help_lists_format_option(self):
        """report --help output describes the --format option."""
        result = runner.invoke(app, ["report", "--help"])
        assert result.exit_code == 0
        assert "format" in result.output.lower()


# ---------------------------------------------------------------------------
# scout command
# ---------------------------------------------------------------------------


class TestScoutCommandIntegration:
    def test_scout_two_entity_ids_exits_zero(self):
        """scout with two entity IDs exits 0."""
        result = runner.invoke(app, ["scout", "player-001", "player-002"])
        assert result.exit_code == 0

    def test_scout_three_entity_ids_exits_zero(self):
        """scout with three entity IDs exits 0."""
        result = runner.invoke(
            app, ["scout", "player-001", "player-002", "player-003"]
        )
        assert result.exit_code == 0

    def test_scout_requires_at_least_two_ids(self):
        """scout with one entity ID exits non-zero."""
        result = runner.invoke(app, ["scout", "player-001"])
        assert result.exit_code != 0

    def test_scout_coach_type_accepted(self):
        """scout --type coach exits 0."""
        result = runner.invoke(
            app, ["scout", "coach-001", "coach-002", "--type", "coach"]
        )
        assert result.exit_code == 0

    def test_scout_player_type_is_default(self):
        """scout without --type defaults to player type."""
        result = runner.invoke(app, ["scout", "player-001", "player-002"])
        assert result.exit_code == 0

    def test_scout_metrics_option_accepted(self):
        """scout --metrics option is accepted."""
        result = runner.invoke(
            app,
            ["scout", "player-001", "player-002", "--metrics", "ppg,rpg"],
        )
        assert result.exit_code == 0

    def test_scout_invalid_type_exits_nonzero(self):
        """scout --type referee is not a valid EntityType and exits non-zero."""
        result = runner.invoke(
            app, ["scout", "a", "b", "--type", "referee"]
        )
        assert result.exit_code != 0

    def test_scout_output_contains_comparison_ready(self):
        """scout output includes a comparison-ready message."""
        result = runner.invoke(app, ["scout", "player-001", "player-002"])
        assert result.exit_code == 0
        assert "Comparison" in result.output or "comparison" in result.output.lower()

    def test_scout_help_lists_entity_ids_param(self):
        """scout --help output describes the entity_ids argument."""
        result = runner.invoke(app, ["scout", "--help"])
        assert result.exit_code == 0
        assert "entity" in result.output.lower() or "id" in result.output.lower()


# ---------------------------------------------------------------------------
# version / global options
# ---------------------------------------------------------------------------


class TestVersionAndGlobalOptions:
    def test_version_flag_exits_zero(self):
        """--version exits 0."""
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0

    def test_version_output_contains_version_string(self):
        """--version output contains a recognisable version string."""
        result = runner.invoke(app, ["--version"])
        # Version format: "HoopsVision 0.1.0" or similar
        assert "HoopsVision" in result.output or "hoopsvision" in result.output.lower()

    def test_version_output_contains_version_number(self):
        """--version output contains a numeric version like '0.1.0'."""
        result = runner.invoke(app, ["--version"])
        # Check for at least one digit-dot-digit pattern
        import re
        assert re.search(r"\d+\.\d+", result.output), (
            f"No version number found in: {result.output!r}"
        )

    def test_global_help_exits_zero(self):
        """hoopsvision --help exits 0."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0

    def test_global_help_lists_all_commands(self):
        """--help output mentions all four main commands."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        output_lower = result.output.lower()
        assert "ingest" in output_lower
        assert "analyse" in output_lower
        assert "report" in output_lower
        assert "scout" in output_lower

    def test_invalid_format_option_gives_nonzero_exit(self, tmp_path: Path):
        """An unsupported --format value produces a non-zero exit code."""
        result = runner.invoke(
            app, ["ingest", "game.mp4", "--format", "flv", "--output-dir", str(tmp_path)]
        )
        assert result.exit_code != 0
