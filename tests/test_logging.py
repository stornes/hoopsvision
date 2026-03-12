"""Tests for hoopsvision.logging — logger configuration and JSON formatter."""

import json
import logging
from pathlib import Path

import pytest

from hoopsvision.logging import JsonFormatter, configure_logging, get_logger


class TestGetLogger:
    def test_returns_logger_instance(self) -> None:
        log = get_logger("test.module")
        assert isinstance(log, logging.Logger)

    def test_logger_name_matches(self) -> None:
        log = get_logger("hoopsvision.vision")
        assert log.name == "hoopsvision.vision"


class TestConfigure:
    def test_configure_sets_level(self) -> None:
        configure_logging(level="WARNING")
        root = logging.getLogger()
        assert root.level == logging.WARNING

    def test_configure_adds_handlers(self) -> None:
        configure_logging(level="INFO")
        root = logging.getLogger()
        assert len(root.handlers) >= 1

    def test_configure_creates_log_file(self, tmp_path: Path) -> None:
        log_file = tmp_path / "app.log"
        configure_logging(level="DEBUG", log_file=log_file)
        root = logging.getLogger()
        root.info("hello from test")
        assert log_file.exists()

    def test_log_file_is_json(self, tmp_path: Path) -> None:
        log_file = tmp_path / "structured.log"
        configure_logging(level="DEBUG", log_file=log_file)
        logging.getLogger("json_test").warning("structured message")
        lines = log_file.read_text().strip().splitlines()
        assert len(lines) >= 1
        payload = json.loads(lines[-1])
        assert "message" in payload
        assert "level" in payload
        assert "timestamp" in payload


class TestJsonFormatter:
    def _make_record(self, msg: str, level: int = logging.INFO) -> logging.LogRecord:
        record = logging.LogRecord(
            name="test",
            level=level,
            pathname="",
            lineno=0,
            msg=msg,
            args=(),
            exc_info=None,
        )
        return record

    def test_format_returns_valid_json(self) -> None:
        formatter = JsonFormatter()
        record = self._make_record("test message")
        output = formatter.format(record)
        payload = json.loads(output)
        assert payload["message"] == "test message"

    def test_format_includes_level(self) -> None:
        formatter = JsonFormatter()
        record = self._make_record("warn msg", level=logging.WARNING)
        payload = json.loads(formatter.format(record))
        assert payload["level"] == "WARNING"

    def test_format_includes_timestamp(self) -> None:
        formatter = JsonFormatter()
        record = self._make_record("ts test")
        payload = json.loads(formatter.format(record))
        assert "timestamp" in payload
        assert "T" in payload["timestamp"]  # ISO-8601 with time component

    def test_format_includes_logger_name(self) -> None:
        formatter = JsonFormatter()
        record = self._make_record("name test")
        payload = json.loads(formatter.format(record))
        assert payload["logger"] == "test"
