"""HoopsVision CLI — entry point for all user-facing commands.

Commands:
    ingest   — Process raw video files or RTSP streams.
    analyse  — Run vision + analytics engines on ingested footage.
    report   — Generate scouting reports in PDF or JSON.
    scout    — Compare players or coaches side-by-side.
    version  — Print the installed package version.
"""

from __future__ import annotations

import importlib.metadata
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.status import Status

from hoopsvision.config import settings
from hoopsvision.logging import configure_logging, get_logger

app = typer.Typer(
    name="hoopsvision",
    help="Basketball video analysis — tracking, pose estimation, and scouting reports.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)

console = Console()
log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class VideoFormat(StrEnum):
    MP4 = "mp4"
    AVI = "avi"
    RTSP = "rtsp"


class ReportFormat(StrEnum):
    PDF = "pdf"
    JSON = "json"


class EntityType(StrEnum):
    PLAYER = "player"
    COACH = "coach"


# ---------------------------------------------------------------------------
# Version callback
# ---------------------------------------------------------------------------

def _version_callback(value: bool) -> None:  # noqa: FBT001
    if value:
        version = importlib.metadata.version("hoopsvision")
        console.print(f"[bold cyan]HoopsVision[/] [green]{version}[/]")
        raise typer.Exit()


@app.callback()
def _global_options(
    version: Annotated[
        Optional[bool],
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show the installed version and exit.",
        ),
    ] = None,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            envvar="LOG_LEVEL",
            help="Logging verbosity (DEBUG, INFO, WARNING, ERROR).",
        ),
    ] = settings.LOG_LEVEL,
) -> None:
    """HoopsVision — basketball video analysis platform."""
    configure_logging(level=log_level)


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------

@app.command()
def ingest(
    source: Annotated[
        str,
        typer.Argument(help="Path to a video file or an RTSP stream URL."),
    ],
    format: Annotated[  # noqa: A002
        VideoFormat,
        typer.Option("--format", "-f", help="Video container format."),
    ] = VideoFormat.MP4,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory where ingested frames are stored."),
    ] = Path("data/raw"),
    fps: Annotated[
        int,
        typer.Option("--fps", min=1, max=120, help="Target frame rate for extraction."),
    ] = settings.PROCESSING_FPS,
) -> None:
    """Process raw video files or RTSP streams into the HoopsVision pipeline."""
    console.print(
        f"[bold]Ingesting[/] [cyan]{source}[/] "
        f"(format=[yellow]{format}[/], fps=[yellow]{fps}[/])"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    with Status(f"[green]Extracting frames → {output_dir}[/]", console=console):
        # TODO: wire up hoopsvision.vision.ingestor
        log.info("Ingest started", extra={"source": source, "format": format, "fps": fps})
        console.print("[dim]Ingest engine not yet implemented — scaffold only.[/]")

    console.print(f"[bold green]Done.[/] Frames written to [cyan]{output_dir}[/]")


# ---------------------------------------------------------------------------
# analyse
# ---------------------------------------------------------------------------

@app.command()
def analyse(
    video_id: Annotated[
        str,
        typer.Argument(help="Identifier for the ingested video to analyse."),
    ],
    models: Annotated[
        str,
        typer.Option(
            "--models",
            "-m",
            help="Comma-separated list of models to run: detection,tracking,pose.",
        ),
    ] = "detection,tracking,pose",
    gpu: Annotated[
        bool,
        typer.Option("--gpu/--no-gpu", help="Enable or disable GPU acceleration."),
    ] = settings.GPU_ENABLED,
) -> None:
    """Run vision and analytics engines on an ingested video."""
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    console.print(
        f"[bold]Analysing[/] video [cyan]{video_id}[/] "
        f"with models=[yellow]{model_list}[/] gpu=[yellow]{gpu}[/]"
    )

    with Status("[green]Running inference…[/]", console=console):
        log.info(
            "Analysis started",
            extra={"video_id": video_id, "models": model_list, "gpu": gpu},
        )
        console.print("[dim]Analytics engine not yet implemented — scaffold only.[/]")

    console.print(f"[bold green]Analysis complete[/] for video [cyan]{video_id}[/]")


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

@app.command()
def report(
    video_id: Annotated[
        str,
        typer.Argument(help="Video ID whose analysis results to report on."),
    ],
    format: Annotated[  # noqa: A002
        ReportFormat,
        typer.Option("--format", "-f", help="Output format for the report."),
    ] = ReportFormat.PDF,
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Path for the generated report file."),
    ] = None,
    template: Annotated[
        Optional[str],
        typer.Option("--template", "-t", help="Report template name to use."),
    ] = None,
) -> None:
    """Generate a scouting report for the given video."""
    resolved_output = output or Path(f"reports/{video_id}.{format}")
    console.print(
        f"[bold]Generating[/] [yellow]{format.upper()}[/] report for video [cyan]{video_id}[/]"
    )
    if template:
        console.print(f"  template=[yellow]{template}[/]")

    resolved_output.parent.mkdir(parents=True, exist_ok=True)

    with Status("[green]Building report…[/]", console=console):
        log.info(
            "Report generation started",
            extra={"video_id": video_id, "format": format, "output": str(resolved_output)},
        )
        console.print("[dim]Report engine not yet implemented — scaffold only.[/]")

    console.print(f"[bold green]Report saved[/] → [cyan]{resolved_output}[/]")


# ---------------------------------------------------------------------------
# scout
# ---------------------------------------------------------------------------

@app.command()
def scout(
    entity_ids: Annotated[
        list[str],
        typer.Argument(help="Two or more player/coach IDs to compare."),
    ],
    type: Annotated[  # noqa: A002
        EntityType,
        typer.Option("--type", "-t", help="Entity type: player or coach."),
    ] = EntityType.PLAYER,
    metrics: Annotated[
        Optional[str],
        typer.Option(
            "--metrics",
            help="Comma-separated metric keys to include in comparison.",
        ),
    ] = None,
) -> None:
    """Compare players or coaches side-by-side using computed metrics."""
    if len(entity_ids) < 2:  # noqa: PLR2004
        console.print("[bold red]Error:[/] provide at least two entity IDs to compare.")
        raise typer.Exit(code=1)

    metric_list = [m.strip() for m in metrics.split(",")] if metrics else []
    console.print(
        f"[bold]Scouting[/] {type}s: [cyan]{', '.join(entity_ids)}[/]"
    )
    if metric_list:
        console.print(f"  metrics=[yellow]{metric_list}[/]")

    with Status("[green]Fetching scouting data…[/]", console=console):
        log.info(
            "Scout comparison started",
            extra={"entity_ids": entity_ids, "type": type, "metrics": metric_list},
        )
        console.print("[dim]Scout engine not yet implemented — scaffold only.[/]")

    console.print("[bold green]Comparison ready.[/]")
