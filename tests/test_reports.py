"""
Tests for the HoopsVision report generation module.

Covers PDF generation, JSON export, scout comparison, and template loading.
All tests are written FIRST (TDD red phase) and drive implementation.
"""

from __future__ import annotations

import enum
import json
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from hoopsvision.reports.json_export import ExportData, HoopsVisionJSONEncoder, JSONExporter
from hoopsvision.reports.pdf import PDFReportGenerator, ReportData
from hoopsvision.reports.scout import ComparisonResult, ScoutComparison

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_players() -> list[dict]:
    return [
        {
            "name": "James Walker",
            "team": "Lakers",
            "minutes_played": 34.5,
            "points": 28.0,
            "shot_load_avg": 0.42,
            "defensive_gravity": 0.78,
            "ppp_overall": 1.12,
        },
        {
            "name": "Marcus Hill",
            "team": "Celtics",
            "minutes_played": 32.0,
            "points": 22.0,
            "shot_load_avg": 0.38,
            "defensive_gravity": 0.85,
            "ppp_overall": 1.08,
        },
    ]


@pytest.fixture
def sample_coaches() -> list[dict]:
    return [
        {
            "name": "Coach Adams",
            "team": "Lakers",
            "ato_efficiency": 0.72,
            "ato_ppp": 1.15,
            "best_lineup_rating": 8.4,
        },
        {
            "name": "Coach Rivera",
            "team": "Celtics",
            "ato_efficiency": 0.68,
            "ato_ppp": 1.09,
            "best_lineup_rating": 8.9,
        },
    ]


@pytest.fixture
def sample_report_data() -> ReportData:
    return ReportData(
        title="Game Analysis Report",
        date="2026-03-12",
        video_info={"source": "game_tape.mp4", "duration": 5400.0, "fps": 30},
        player_summaries=[
            {
                "name": "James Walker",
                "minutes_played": 34.5,
                "shot_load_avg": 0.42,
                "ppp_overall": 1.12,
            }
        ],
        coach_summary={"coach_name": "Coach Adams", "ato_efficiency": 0.72},
        play_events=[
            {"timestamp": 123.4, "event_type": "shot", "players_involved": ["James Walker"]},
            {"timestamp": 245.0, "event_type": "turnover", "players_involved": ["Marcus Hill"]},
        ],
        metadata={"generated_by": "hoopsvision", "version": "0.1.0"},
    )


@pytest.fixture
def sample_export_data() -> ExportData:
    return ExportData(
        video_id=str(uuid.uuid4()),
        source="game_tape.mp4",
        duration=5400.0,
        frames_processed=162000,
        fps=30.0,
        players=[
            {
                "name": "James Walker",
                "team": "Lakers",
                "shot_load_avg": 0.42,
                "ppp_overall": 1.12,
            }
        ],
        events=[
            {"timestamp": 123.4, "event_type": "shot"},
            {"timestamp": 245.0, "event_type": "turnover"},
        ],
        coach_metrics={"coach_name": "Coach Adams", "ato_efficiency": 0.72},
        model_versions={"detection": "yolov8x", "pose": "vitpose-h"},
    )


# ---------------------------------------------------------------------------
# ReportData tests
# ---------------------------------------------------------------------------


class TestReportData:
    def test_creation_with_all_fields(self, sample_report_data: ReportData) -> None:
        assert sample_report_data.title == "Game Analysis Report"
        assert sample_report_data.date == "2026-03-12"
        assert len(sample_report_data.player_summaries) == 1
        assert sample_report_data.coach_summary is not None
        assert len(sample_report_data.play_events) == 2

    def test_creation_without_optional_fields(self) -> None:
        data = ReportData(
            title="Minimal Report",
            date="2026-03-12",
            video_info={},
            player_summaries=[],
            coach_summary=None,
            play_events=[],
            metadata={},
        )
        assert data.coach_summary is None
        assert data.player_summaries == []

    def test_video_info_is_dict(self, sample_report_data: ReportData) -> None:
        assert isinstance(sample_report_data.video_info, dict)
        assert sample_report_data.video_info["fps"] == 30


# ---------------------------------------------------------------------------
# ExportData and to_dict tests
# ---------------------------------------------------------------------------


class TestExportData:
    def test_creation(self, sample_export_data: ExportData) -> None:
        assert sample_export_data.source == "game_tape.mp4"
        assert sample_export_data.frames_processed == 162000
        assert sample_export_data.fps == 30.0
        assert len(sample_export_data.players) == 1
        assert len(sample_export_data.events) == 2

    def test_to_dict_returns_dict(self, sample_export_data: ExportData) -> None:
        exporter = JSONExporter()
        result = exporter.to_dict(sample_export_data)
        assert isinstance(result, dict)

    def test_to_dict_includes_all_fields(self, sample_export_data: ExportData) -> None:
        exporter = JSONExporter()
        result = exporter.to_dict(sample_export_data)
        for field in ["video_id", "source", "duration", "frames_processed", "fps",
                       "players", "events", "coach_metrics", "model_versions"]:
            assert field in result, f"Missing field: {field}"

    def test_to_dict_players_preserved(self, sample_export_data: ExportData) -> None:
        exporter = JSONExporter()
        result = exporter.to_dict(sample_export_data)
        assert len(result["players"]) == 1
        assert result["players"][0]["name"] == "James Walker"

    def test_coach_metrics_none_allowed(self) -> None:
        data = ExportData(
            video_id="abc",
            source="clip.mp4",
            duration=120.0,
            frames_processed=3600,
            fps=30.0,
            players=[],
            events=[],
            coach_metrics=None,
            model_versions={},
        )
        exporter = JSONExporter()
        result = exporter.to_dict(data)
        assert result["coach_metrics"] is None


# ---------------------------------------------------------------------------
# Custom JSON encoder tests
# ---------------------------------------------------------------------------


class TestHoopsVisionJSONEncoder:
    def test_encodes_numpy_array(self) -> None:
        arr = np.array([1.0, 2.5, 3.7])
        result = json.dumps({"data": arr}, cls=HoopsVisionJSONEncoder)
        parsed = json.loads(result)
        assert parsed["data"] == pytest.approx([1.0, 2.5, 3.7])

    def test_encodes_numpy_int(self) -> None:
        val = np.int64(42)
        result = json.dumps({"v": val}, cls=HoopsVisionJSONEncoder)
        assert json.loads(result)["v"] == 42

    def test_encodes_numpy_float(self) -> None:
        val = np.float32(3.14)
        result = json.dumps({"v": val}, cls=HoopsVisionJSONEncoder)
        assert abs(json.loads(result)["v"] - 3.14) < 0.01

    def test_encodes_uuid(self) -> None:
        uid = uuid.uuid4()
        result = json.dumps({"id": uid}, cls=HoopsVisionJSONEncoder)
        assert json.loads(result)["id"] == str(uid)

    def test_encodes_datetime(self) -> None:
        dt = datetime(2026, 3, 12, 15, 30, 0)
        result = json.dumps({"ts": dt}, cls=HoopsVisionJSONEncoder)
        assert "2026-03-12" in json.loads(result)["ts"]

    def test_encodes_str_enum(self) -> None:
        class Color(enum.StrEnum):
            red = "red"

        result = json.dumps({"c": Color.red}, cls=HoopsVisionJSONEncoder)
        assert json.loads(result)["c"] == "red"

    def test_encodes_plain_enum(self) -> None:
        class Status(enum.Enum):
            active = 1

        result = json.dumps({"s": Status.active}, cls=HoopsVisionJSONEncoder)
        assert json.loads(result)["s"] == 1

    def test_raises_for_unknown_type(self) -> None:
        class Custom:
            pass

        with pytest.raises(TypeError):
            json.dumps({"x": Custom()}, cls=HoopsVisionJSONEncoder)


# ---------------------------------------------------------------------------
# JSONExporter file writing tests
# ---------------------------------------------------------------------------


class TestJSONExporter:
    def test_export_writes_file(self, sample_export_data: ExportData, tmp_path: Path) -> None:
        exporter = JSONExporter()
        out = str(tmp_path / "export.json")
        result_path = exporter.export(sample_export_data, out)
        assert result_path == out
        assert Path(result_path).exists()

    def test_export_writes_valid_json(self, sample_export_data: ExportData, tmp_path: Path) -> None:
        exporter = JSONExporter()
        out = str(tmp_path / "export.json")
        exporter.export(sample_export_data, out)
        content = Path(out).read_text()
        parsed = json.loads(content)
        assert isinstance(parsed, dict)
        assert parsed["source"] == "game_tape.mp4"

    def test_export_pretty_flag(self, sample_export_data: ExportData, tmp_path: Path) -> None:
        exporter_pretty = JSONExporter(pretty=True)
        out = str(tmp_path / "pretty.json")
        exporter_pretty.export(sample_export_data, out)
        content = Path(out).read_text()
        # Pretty JSON has newlines
        assert "\n" in content

    def test_export_compact_flag(self, sample_export_data: ExportData, tmp_path: Path) -> None:
        exporter_compact = JSONExporter(pretty=False)
        out = str(tmp_path / "compact.json")
        exporter_compact.export(sample_export_data, out)
        content = Path(out).read_text()
        # Compact JSON fits on one line
        assert content.count("\n") <= 1

    def test_export_handles_numpy_in_players(self, tmp_path: Path) -> None:
        data = ExportData(
            video_id="test-123",
            source="test.mp4",
            duration=60.0,
            frames_processed=1800,
            fps=30.0,
            players=[{"name": "Player X", "ppp": np.float64(1.05)}],
            events=[],
            coach_metrics=None,
            model_versions={"detection": "yolov8x"},
        )
        exporter = JSONExporter()
        out = str(tmp_path / "numpy_test.json")
        exporter.export(data, out)
        parsed = json.loads(Path(out).read_text())
        assert abs(parsed["players"][0]["ppp"] - 1.05) < 0.001

    def test_export_player_tracking(self, tmp_path: Path) -> None:
        frames = [
            {"frame": 0, "timestamp_ms": 0.0, "bbox": [10, 20, 50, 80]},
            {"frame": 1, "timestamp_ms": 33.3, "bbox": [12, 22, 50, 80]},
        ]
        exporter = JSONExporter()
        out = str(tmp_path / "tracking.json")
        result = exporter.export_player_tracking("vid-123", frames, out)
        assert Path(result).exists()
        parsed = json.loads(Path(result).read_text())
        assert parsed["video_id"] == "vid-123"
        assert len(parsed["frames"]) == 2


# ---------------------------------------------------------------------------
# ScoutComparison tests
# ---------------------------------------------------------------------------


class TestScoutComparison:
    def test_compare_players_returns_result(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players)
        assert isinstance(result, ComparisonResult)

    def test_compare_players_entities(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players)
        assert len(result.entities) == 2
        names = [e["name"] for e in result.entities]
        assert "James Walker" in names
        assert "Marcus Hill" in names

    def test_compare_players_default_metrics(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players)
        expected = {"minutes_played", "points", "shot_load_avg", "defensive_gravity", "ppp_overall"}
        assert expected.issubset(set(result.metrics))

    def test_compare_players_values_length(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players)
        for metric, vals in result.values.items():
            assert len(vals) == len(sample_players), f"Metric {metric} has wrong value count"

    def test_advantage_calculation_points(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players, metrics=["points"])
        # James Walker has 28 points vs 22 — index 0 should have advantage
        assert result.advantages["points"] == 0

    def test_advantage_calculation_defensive_gravity(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players, metrics=["defensive_gravity"])
        # Marcus Hill has 0.85 vs 0.78 — index 1 should have advantage
        assert result.advantages["defensive_gravity"] == 1

    def test_advantage_tie_is_zero(self) -> None:
        players = [
            {"name": "A", "points": 20.0},
            {"name": "B", "points": 20.0},
        ]
        sc = ScoutComparison()
        result = sc.compare_players(players, metrics=["points"])
        # On tie, advantage defaults to 0 (first player)
        assert result.advantages["points"] == 0

    def test_summary_is_string(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players)
        assert isinstance(result.summary, str)
        assert len(result.summary) > 0

    def test_summary_contains_player_name(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players)
        # Summary should mention at least one player's name
        assert any(
            p["name"].split()[0] in result.summary
            for p in sample_players
        )

    def test_summary_mentions_metric_count(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players)
        # Must mention metric counts like "3/5" or "leads in"
        assert "/" in result.summary or "leads" in result.summary.lower()

    def test_compare_coaches_returns_result(self, sample_coaches: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_coaches(sample_coaches)
        assert isinstance(result, ComparisonResult)

    def test_compare_coaches_default_metrics(self, sample_coaches: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_coaches(sample_coaches)
        expected = {"ato_efficiency", "ato_ppp", "best_lineup_rating"}
        assert expected.issubset(set(result.metrics))

    def test_compare_coaches_advantage(self, sample_coaches: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_coaches(sample_coaches, metrics=["ato_efficiency"])
        # Coach Adams: 0.72 > Coach Rivera: 0.68 — index 0 wins
        assert result.advantages["ato_efficiency"] == 0

    def test_custom_metrics_subset(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players, metrics=["points", "ppp_overall"])
        assert result.metrics == ["points", "ppp_overall"]

    def test_to_table_returns_string(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players)
        table = sc.to_table(result)
        assert isinstance(table, str)

    def test_to_table_contains_player_names(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players)
        table = sc.to_table(result)
        assert "James Walker" in table
        assert "Marcus Hill" in table

    def test_to_table_contains_metric_names(self, sample_players: list[dict]) -> None:
        sc = ScoutComparison()
        result = sc.compare_players(sample_players, metrics=["points", "ppp_overall"])
        table = sc.to_table(result)
        assert "points" in table


# ---------------------------------------------------------------------------
# PDFReportGenerator tests
# ---------------------------------------------------------------------------


class TestPDFReportGenerator:
    def test_generate_produces_file(
        self, sample_report_data: ReportData, tmp_path: Path
    ) -> None:
        gen = PDFReportGenerator(output_dir=str(tmp_path))
        out = str(tmp_path / "report.pdf")
        result = gen.generate(sample_report_data, output_path=out)
        assert result == out
        assert Path(result).exists()

    def test_generated_pdf_has_nonzero_size(
        self, sample_report_data: ReportData, tmp_path: Path
    ) -> None:
        gen = PDFReportGenerator(output_dir=str(tmp_path))
        out = str(tmp_path / "report.pdf")
        gen.generate(sample_report_data, output_path=out)
        assert Path(out).stat().st_size > 0

    def test_generate_auto_output_path(
        self, sample_report_data: ReportData, tmp_path: Path
    ) -> None:
        gen = PDFReportGenerator(output_dir=str(tmp_path))
        result = gen.generate(sample_report_data)
        assert Path(result).exists()
        assert result.endswith(".pdf")

    def test_generate_without_coach_section(self, tmp_path: Path) -> None:
        data = ReportData(
            title="No Coach Report",
            date="2026-03-12",
            video_info={"source": "clip.mp4"},
            player_summaries=[],
            coach_summary=None,
            play_events=[],
            metadata={},
        )
        gen = PDFReportGenerator(output_dir=str(tmp_path))
        out = str(tmp_path / "no_coach.pdf")
        result = gen.generate(data, output_path=out)
        assert Path(result).exists()

    def test_generate_with_shot_positions(self, tmp_path: Path) -> None:
        data = ReportData(
            title="Shot Chart Report",
            date="2026-03-12",
            video_info={"source": "game.mp4"},
            player_summaries=[
                {
                    "name": "James Walker",
                    "shots": [
                        {"x": 5.0, "y": 3.0, "made": True},
                        {"x": 7.2, "y": 1.5, "made": False},
                    ],
                }
            ],
            coach_summary=None,
            play_events=[],
            metadata={},
        )
        gen = PDFReportGenerator(output_dir=str(tmp_path))
        out = str(tmp_path / "shots.pdf")
        result = gen.generate(data, output_path=out)
        assert Path(result).exists()

    def test_court_drawing_does_not_raise(self, tmp_path: Path) -> None:
        from reportlab.pdfgen import canvas as rl_canvas

        out = str(tmp_path / "court_test.pdf")
        c = rl_canvas.Canvas(out)
        gen = PDFReportGenerator(output_dir=str(tmp_path))
        # Should not raise
        gen._draw_court(c, 50, 50, 400, 280)
        c.save()
        assert Path(out).exists()

    def test_pdf_starts_with_pdf_magic_bytes(
        self, sample_report_data: ReportData, tmp_path: Path
    ) -> None:
        gen = PDFReportGenerator(output_dir=str(tmp_path))
        out = str(tmp_path / "magic.pdf")
        gen.generate(sample_report_data, output_path=out)
        with open(out, "rb") as f:
            header = f.read(4)
        assert header == b"%PDF"


# ---------------------------------------------------------------------------
# Template loading tests
# ---------------------------------------------------------------------------


class TestTemplateLoading:
    def test_default_template_loads(self) -> None:
        gen = PDFReportGenerator(template="default")
        assert gen.template_config["name"] == "default"

    def test_default_template_has_colors(self) -> None:
        gen = PDFReportGenerator(template="default")
        assert "colors" in gen.template_config
        assert "primary" in gen.template_config["colors"]

    def test_default_template_has_margins(self) -> None:
        gen = PDFReportGenerator(template="default")
        margins = gen.template_config["margins"]
        assert "top" in margins and "bottom" in margins
        assert "left" in margins and "right" in margins

    def test_default_template_font_family(self) -> None:
        gen = PDFReportGenerator(template="default")
        assert gen.template_config["font_family"] == "Helvetica"

    def test_default_template_include_sections(self) -> None:
        gen = PDFReportGenerator(template="default")
        sections = gen.template_config["include_sections"]
        assert "cover" in sections
        assert "players" in sections

    def test_unknown_template_raises(self) -> None:
        with pytest.raises((FileNotFoundError, ValueError, KeyError)):
            PDFReportGenerator(template="nonexistent_template_xyz")
