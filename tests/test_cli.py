"""Tests for hoopsvision.cli — command parsing and exit codes."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from hoopsvision.cli import app

runner = CliRunner()


class TestVersionCommand:
    def test_version_flag_exits_cleanly(self) -> None:
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0

    def test_version_output_contains_hoopsvision(self) -> None:
        result = runner.invoke(app, ["--version"])
        assert "HoopsVision" in result.output or "hoopsvision" in result.output.lower()


class TestIngestCommand:
    def test_ingest_requires_source(self) -> None:
        result = runner.invoke(app, ["ingest"])
        assert result.exit_code != 0

    def test_ingest_with_source_succeeds(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["ingest", "footage/game.mp4", "--output-dir", str(tmp_path)],
        )
        assert result.exit_code == 0

    def test_ingest_creates_output_dir(self, tmp_path: Path) -> None:
        out = tmp_path / "frames" / "game01"
        runner.invoke(app, ["ingest", "game.mp4", "--output-dir", str(out)])
        assert out.exists()

    def test_ingest_rtsp_format(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["ingest", "rtsp://192.168.1.1/stream", "--format", "rtsp",
             "--output-dir", str(tmp_path)],
        )
        assert result.exit_code == 0

    def test_ingest_invalid_format_rejected(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["ingest", "game.mp4", "--format", "mkv", "--output-dir", str(tmp_path)],
        )
        assert result.exit_code != 0

    def test_ingest_fps_option(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["ingest", "game.mp4", "--fps", "25", "--output-dir", str(tmp_path)],
        )
        assert result.exit_code == 0


class TestAnalyseCommand:
    def test_analyse_requires_video_id(self) -> None:
        result = runner.invoke(app, ["analyse"])
        assert result.exit_code != 0

    def test_analyse_with_video_id_succeeds(self) -> None:
        result = runner.invoke(app, ["analyse", "game01"])
        assert result.exit_code == 0

    def test_analyse_with_models_option(self) -> None:
        result = runner.invoke(app, ["analyse", "game01", "--models", "detection,pose"])
        assert result.exit_code == 0

    def test_analyse_no_gpu_flag(self) -> None:
        result = runner.invoke(app, ["analyse", "game01", "--no-gpu"])
        assert result.exit_code == 0

    def test_analyse_gpu_flag(self) -> None:
        result = runner.invoke(app, ["analyse", "game01", "--gpu"])
        assert result.exit_code == 0


class TestReportCommand:
    def test_report_requires_video_id(self) -> None:
        result = runner.invoke(app, ["report"])
        assert result.exit_code != 0

    def test_report_pdf_format(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["report", "game01", "--format", "pdf", "--output", str(tmp_path / "out.pdf")],
        )
        assert result.exit_code == 0

    def test_report_json_format(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["report", "game01", "--format", "json", "--output", str(tmp_path / "out.json")],
        )
        assert result.exit_code == 0

    def test_report_invalid_format_rejected(self) -> None:
        result = runner.invoke(app, ["report", "game01", "--format", "xml"])
        assert result.exit_code != 0

    def test_report_with_template(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["report", "game01", "--template", "minimal",
             "--output", str(tmp_path / "out.pdf")],
        )
        assert result.exit_code == 0


class TestScoutCommand:
    def test_scout_requires_at_least_two_ids(self) -> None:
        result = runner.invoke(app, ["scout", "player-001"])
        assert result.exit_code != 0

    def test_scout_two_players_succeeds(self) -> None:
        result = runner.invoke(app, ["scout", "player-001", "player-002"])
        assert result.exit_code == 0

    def test_scout_three_players_succeeds(self) -> None:
        result = runner.invoke(app, ["scout", "player-001", "player-002", "player-003"])
        assert result.exit_code == 0

    def test_scout_coach_type(self) -> None:
        result = runner.invoke(
            app, ["scout", "coach-001", "coach-002", "--type", "coach"]
        )
        assert result.exit_code == 0

    def test_scout_with_metrics(self) -> None:
        result = runner.invoke(
            app,
            ["scout", "player-001", "player-002",
             "--metrics", "points_per_game,assists"],
        )
        assert result.exit_code == 0

    def test_scout_invalid_type_rejected(self) -> None:
        result = runner.invoke(
            app, ["scout", "a", "b", "--type", "referee"]
        )
        assert result.exit_code != 0
