# HoopsVision 2026

Basketball video analysis system — automated player tracking, pose estimation, and AI-assisted scouting reports.

## Features

- **Ingest** — Extract frames from video files (MP4, AVI) or live RTSP streams
- **Analyse** — Run detection, multi-object tracking, and pose estimation models
- **Report** — Generate PDF or JSON scouting reports from analysis results
- **Scout** — Side-by-side statistical comparison of players or coaches

## Requirements

- Python 3.12+
- pip (or any PEP 517 build frontend)
- CUDA 12+ (optional, for GPU acceleration)

## Installation

### Full install (all optional dependencies)

```bash
pip install -e ".[all]"
```

### Vision-only (no database or report deps)

```bash
pip install -e ".[vision]"
```

### Development environment

```bash
make dev        # installs core + dev extras
make install    # installs everything
```

## CLI Usage

```bash
# Show version
hoopsvision --version

# Ingest a video file at 25 fps
hoopsvision ingest footage/game01.mp4 --fps 25 --output-dir data/raw/game01

# Ingest from a live RTSP stream
hoopsvision ingest rtsp://192.168.1.100/stream --format rtsp

# Run full analysis pipeline (detection + tracking + pose)
hoopsvision analyse game01 --models detection,tracking,pose --gpu

# Generate a PDF scouting report
hoopsvision report game01 --format pdf --output reports/game01-scouts.pdf

# Generate a JSON report using a custom template
hoopsvision report game01 --format json --template minimal

# Compare two players
hoopsvision scout player-001 player-002

# Compare multiple players on specific metrics
hoopsvision scout player-001 player-002 player-003 \
  --type player \
  --metrics points_per_game,assist_ratio,defensive_rating

# Compare coaches
hoopsvision scout coach-001 coach-002 --type coach
```

## Configuration

All settings can be provided via environment variables or a `.env` file in the project root.

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://localhost/hoopsvision` | Async SQLAlchemy URL |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `MODEL_DIR` | `~/.hoopsvision/models` | Downloaded model weights |
| `GPU_ENABLED` | `true` | Enable GPU acceleration |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `PROCESSING_FPS` | `30` | Target frames per second |
| `MAX_BATCH_SIZE` | `32` | Inference batch size |

Example `.env`:

```dotenv
GPU_ENABLED=false
LOG_LEVEL=DEBUG
MODEL_DIR=/mnt/nas/hoopsvision/models
```

## Development

```bash
make lint       # ruff + mypy
make fmt        # auto-fix style issues
make test       # pytest
make test-cov   # pytest with HTML coverage
make clean      # remove caches and build artefacts
```

## Project Structure

```
hoopsvision/
├── src/
│   └── hoopsvision/
│       ├── cli.py          # Typer CLI entry point
│       ├── config.py       # Pydantic Settings
│       ├── logging.py      # Structured logging (Rich + JSON)
│       ├── analytics/      # Stats and aggregation engines
│       ├── db/             # SQLAlchemy models and migrations
│       ├── reports/        # PDF and JSON report generators
│       └── vision/         # Detection, tracking, and pose modules
├── tests/
├── pyproject.toml
├── Makefile
└── README.md
```

## License

MIT
