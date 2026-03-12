"""Tests for hoopsvision.config — Settings loading and validation."""

import os
from pathlib import Path

import pytest

from hoopsvision.config import Settings


class TestSettingsDefaults:
    """Verify every default value matches the specification."""

    def test_database_url_default(self) -> None:
        s = Settings()
        assert s.DATABASE_URL == "postgresql+asyncpg://localhost/hoopsvision"

    def test_redis_url_default(self) -> None:
        s = Settings()
        assert s.REDIS_URL == "redis://localhost:6379/0"

    def test_model_dir_default(self) -> None:
        s = Settings()
        assert s.MODEL_DIR == Path.home() / ".hoopsvision" / "models"

    def test_gpu_enabled_default(self) -> None:
        s = Settings()
        assert s.GPU_ENABLED is True

    def test_log_level_default(self) -> None:
        s = Settings()
        assert s.LOG_LEVEL == "INFO"

    def test_processing_fps_default(self) -> None:
        s = Settings()
        assert s.PROCESSING_FPS == 30

    def test_max_batch_size_default(self) -> None:
        s = Settings()
        assert s.MAX_BATCH_SIZE == 32


class TestSettingsEnvOverride:
    """Settings can be overridden via environment variables."""

    def test_gpu_disabled_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GPU_ENABLED", "false")
        s = Settings()
        assert s.GPU_ENABLED is False

    def test_log_level_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")
        s = Settings()
        assert s.LOG_LEVEL == "DEBUG"

    def test_fps_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PROCESSING_FPS", "60")
        s = Settings()
        assert s.PROCESSING_FPS == 60

    def test_custom_database_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        url = "postgresql+asyncpg://user:pass@db.example.com/prod"
        monkeypatch.setenv("DATABASE_URL", url)
        s = Settings()
        assert s.DATABASE_URL == url


class TestSettingsValidation:
    """Pydantic validation rejects out-of-range values."""

    def test_fps_too_low(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PROCESSING_FPS", "0")
        with pytest.raises(Exception):  # pydantic ValidationError
            Settings()

    def test_fps_too_high(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PROCESSING_FPS", "999")
        with pytest.raises(Exception):
            Settings()

    def test_batch_size_too_low(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MAX_BATCH_SIZE", "0")
        with pytest.raises(Exception):
            Settings()
