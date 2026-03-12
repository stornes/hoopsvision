"""Application configuration via pydantic-settings.

Settings are loaded from environment variables and an optional .env file.
All settings can be overridden at runtime via environment variables.
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """HoopsVision runtime configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Database ---
    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://localhost/hoopsvision",
        description="Async SQLAlchemy database URL.",
    )
    REDIS_URL: str = Field(
        default="redis://localhost:6379/0",
        description="Redis connection URL.",
    )

    # --- Models ---
    MODEL_DIR: Path = Field(
        default=Path.home() / ".hoopsvision" / "models",
        description="Directory where downloaded model weights are stored.",
    )

    # --- GPU ---
    GPU_ENABLED: bool = Field(
        default=True,
        description="Enable GPU acceleration when available.",
    )

    # --- Logging ---
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Python logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).",
    )

    # --- Processing ---
    PROCESSING_FPS: int = Field(
        default=30,
        ge=1,
        le=120,
        description="Target frames-per-second for video processing.",
    )
    MAX_BATCH_SIZE: int = Field(
        default=32,
        ge=1,
        le=512,
        description="Maximum batch size for model inference.",
    )


# Module-level singleton — import this everywhere.
settings = Settings()
