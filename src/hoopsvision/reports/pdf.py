"""
PDF report generation for HoopsVision analysis output.

Uses reportlab exclusively (no weasyprint / wkhtmltopdf).
Templates are JSON configuration files, not Jinja templates.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, LETTER
from reportlab.pdfgen import canvas as rl_canvas

# ---------------------------------------------------------------------------
# Template loading
# ---------------------------------------------------------------------------

_TEMPLATES_DIR = Path(__file__).parent / "templates"

_PAGE_SIZES: dict[str, tuple[float, float]] = {
    "A4": A4,
    "LETTER": LETTER,
}


def _load_template(name: str) -> dict[str, Any]:
    """
    Load a JSON template config from the templates directory.

    Raises FileNotFoundError if the template file does not exist.
    """
    path = _TEMPLATES_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Template '{name}' not found. "
            f"Expected file: {path}"
        )
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _hex_to_rgb_color(hex_color: str) -> colors.HexColor:
    """Convert a CSS hex string like '#1a1a2e' to a reportlab HexColor."""
    return colors.HexColor(hex_color)


# ---------------------------------------------------------------------------
# Data contract
# ---------------------------------------------------------------------------


@dataclass
class ReportData:
    """
    Input bundle for a single PDF report.

    player_summaries: one dict per tracked player; each dict should contain
        at minimum 'name'. Optional 'shots' key holds a list of shot dicts
        with 'x', 'y', 'made' for the shot chart.

    coach_summary: optional coach/tactical data dict; if None the coach
        section is skipped entirely.

    play_events: chronological list of event dicts, each with at least
        'timestamp' and 'event_type'.
    """

    title: str
    date: str
    video_info: dict[str, Any]
    player_summaries: list[dict[str, Any]]
    coach_summary: dict[str, Any] | None
    play_events: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

# Court dimensions in reportlab points at 1pt-per-unit
_COURT_THREE_PT_RADIUS_M = 7.24   # NBA 3-point arc radius (approx)
_COURT_WIDTH_M = 15.24            # NBA half-court width
_COURT_LENGTH_M = 14.33           # NBA half-court length (to half-court line)

# Stat columns shown in the player table
_PLAYER_TABLE_COLS = [
    ("Name", "name"),
    ("Min", "minutes_played"),
    ("Shot Load", "shot_load_avg"),
    ("Def Grav", "defensive_gravity"),
    ("PPP", "ppp_overall"),
]


class PDFReportGenerator:
    """
    Generates professional multi-section PDF reports from HoopsVision data.

    Sections (controlled by template config's include_sections):
        cover       — title, date, video info
        players     — player stats table
        shot_chart  — court diagram with shot markers (if data present)
        coach       — ATO efficiency, lineup ratings
        events      — chronological play-by-play
    """

    def __init__(
        self,
        output_dir: str = "./reports",
        template: str = "default",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.template_config = _load_template(template)

        # Resolved from template
        self._page_size = _PAGE_SIZES.get(
            self.template_config.get("page_size", "A4"), A4
        )
        self._margins = self.template_config.get(
            "margins", {"top": 72, "bottom": 72, "left": 54, "right": 54}
        )
        clr = self.template_config.get("colors", {})
        self._color_primary = _hex_to_rgb_color(clr.get("primary", "#1a1a2e"))
        self._color_secondary = _hex_to_rgb_color(clr.get("secondary", "#16213e"))
        self._color_accent = _hex_to_rgb_color(clr.get("accent", "#e94560"))
        self._color_text = _hex_to_rgb_color(clr.get("text", "#333333"))
        self._color_light_text = _hex_to_rgb_color(clr.get("light_text", "#666666"))
        self._font = self.template_config.get("font_family", "Helvetica")
        self._font_size = self.template_config.get("font_size", 10)
        self._title_size = self.template_config.get("title_size", 24)
        self._heading_size = self.template_config.get("heading_size", 16)
        self._sections = self.template_config.get(
            "include_sections", ["cover", "players", "shot_chart", "coach", "events"]
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, data: ReportData, output_path: str | None = None) -> str:
        """
        Build the PDF report for *data* and write it to *output_path*.

        If *output_path* is None, a timestamped filename is generated under
        self.output_dir.  Returns the path to the written PDF.
        """
        if output_path is None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = str(self.output_dir / f"hoopsvision_report_{ts}.pdf")
        else:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        c = rl_canvas.Canvas(output_path, pagesize=self._page_size)
        page_width, page_height = self._page_size
        self._page_width = page_width
        self._page_height = page_height

        page_num = [0]

        def new_page() -> None:
            page_num[0] += 1
            if page_num[0] > 1:
                c.showPage()
            self._draw_page_header(c, data.title, page_num[0])

        # --- Cover page ---
        if "cover" in self._sections:
            new_page()
            self._build_cover_page(c, data)

        # --- Player table ---
        if "players" in self._sections and data.player_summaries:
            new_page()
            self._build_player_table(c, data.player_summaries)

        # --- Shot chart ---
        if "shot_chart" in self._sections:
            shots = self._collect_shots(data.player_summaries)
            if shots:
                new_page()
                self._build_shot_chart(c, shots)

        # --- Coach section ---
        if "coach" in self._sections and data.coach_summary is not None:
            new_page()
            self._build_coach_section(c, data.coach_summary)

        # --- Play-by-play events ---
        if "events" in self._sections and data.play_events:
            new_page()
            self._build_events_section(c, data.play_events)

        # Ensure at least one page exists even for empty data
        if page_num[0] == 0:
            new_page()
            self._build_cover_page(c, data)

        c.save()
        return output_path

    # ------------------------------------------------------------------
    # Section builders
    # ------------------------------------------------------------------

    def _build_cover_page(self, c: rl_canvas.Canvas, data: ReportData) -> None:
        """Render the cover page: title block, date, and video metadata."""
        pw = self._page_width
        ph = self._page_height
        ml = self._margins["left"]
        mr = self._margins["right"]

        content_width = pw - ml - mr

        # Background header band
        band_height = ph * 0.35
        c.setFillColor(self._color_primary)
        c.rect(0, ph - band_height, pw, band_height, fill=1, stroke=0)

        # Title
        c.setFillColor(colors.white)
        c.setFont(f"{self._font}-Bold", self._title_size)
        c.drawCentredString(pw / 2, ph - band_height / 2 + 10, data.title)

        # Date under title
        c.setFont(self._font, self._font_size + 2)
        c.setFillColor(_hex_to_rgb_color("#ffffff"))
        c.drawCentredString(pw / 2, ph - band_height / 2 - 20, data.date)

        # Accent rule
        c.setStrokeColor(self._color_accent)
        c.setLineWidth(3)
        y_rule = ph - band_height - 10
        c.line(ml, y_rule, pw - mr, y_rule)

        # Video info block
        y = y_rule - 30
        c.setFont(f"{self._font}-Bold", self._heading_size)
        c.setFillColor(self._color_primary)
        c.drawString(ml, y, "Video Information")
        y -= 8
        c.setStrokeColor(self._color_secondary)
        c.setLineWidth(1)
        c.line(ml, y, ml + content_width, y)
        y -= 20

        c.setFont(self._font, self._font_size)
        c.setFillColor(self._color_text)
        for key, value in data.video_info.items():
            label = key.replace("_", " ").title()
            c.drawString(ml, y, f"{label}:")
            c.drawString(ml + 150, y, str(value))
            y -= 18
            if y < self._margins["bottom"] + 20:
                break

        # Metadata footer
        meta_y = self._margins["bottom"] + 10
        c.setFont(self._font, 8)
        c.setFillColor(self._color_light_text)
        meta_text = "  |  ".join(f"{k}: {v}" for k, v in data.metadata.items())
        if meta_text:
            c.drawString(ml, meta_y, meta_text)

    def _build_player_table(self, c: rl_canvas.Canvas, players: list[dict[str, Any]]) -> None:
        """Render a player stats table."""
        ml = self._margins["left"]
        mr = self._margins["right"]
        pw = self._page_width
        ph = self._page_height
        mb = self._margins["bottom"]
        mt = self._margins["top"]

        content_width = pw - ml - mr
        y = ph - mt - 40

        # Section heading
        c.setFont(f"{self._font}-Bold", self._heading_size)
        c.setFillColor(self._color_primary)
        c.drawString(ml, y, "Player Statistics")
        y -= 8
        c.setStrokeColor(self._color_accent)
        c.setLineWidth(2)
        c.line(ml, y, ml + content_width, y)
        y -= 20

        # Column widths
        n_cols = len(_PLAYER_TABLE_COLS)
        name_col_w = content_width * 0.35
        stat_col_w = (content_width - name_col_w) / max(n_cols - 1, 1)
        col_widths = [name_col_w] + [stat_col_w] * (n_cols - 1)

        # Header row
        row_height = 18
        c.setFillColor(self._color_secondary)
        c.rect(ml, y - row_height, content_width, row_height, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont(f"{self._font}-Bold", self._font_size - 1)
        x = ml
        for (label, _), w in zip(_PLAYER_TABLE_COLS, col_widths, strict=True):
            c.drawString(x + 4, y - row_height + 5, label)
            x += w
        y -= row_height

        # Data rows
        c.setFont(self._font, self._font_size)
        for idx, player in enumerate(players):
            if y < mb + row_height:
                break  # Simple overflow guard — no pagination within this section
            row_bg = colors.Color(0.95, 0.95, 0.97) if idx % 2 == 0 else colors.white
            c.setFillColor(row_bg)
            c.rect(ml, y - row_height, content_width, row_height, fill=1, stroke=0)

            c.setFillColor(self._color_text)
            x = ml
            for (_, key), w in zip(_PLAYER_TABLE_COLS, col_widths, strict=True):
                raw = player.get(key, "—")
                cell = f"{raw:.2f}" if isinstance(raw, float) else str(raw)
                c.drawString(x + 4, y - row_height + 5, cell)
                x += w
            y -= row_height

        # Grid lines
        c.setStrokeColor(self._color_light_text)
        c.setLineWidth(0.5)

    def _build_shot_chart(self, c: rl_canvas.Canvas, shots: list[dict[str, Any]]) -> None:
        """Render a court diagram with shot markers."""
        ml = self._margins["left"]
        pw = self._page_width
        ph = self._page_height
        mt = self._margins["top"]

        content_width = pw - ml - self._margins["right"]
        y = ph - mt - 40

        # Heading
        c.setFont(f"{self._font}-Bold", self._heading_size)
        c.setFillColor(self._color_primary)
        c.drawString(ml, y, "Shot Chart")
        y -= 30

        # Court area
        court_w = content_width
        court_h = court_w * (_COURT_WIDTH_M / _COURT_LENGTH_M)
        court_x = ml
        court_y = y - court_h

        self._draw_court(c, court_x, court_y, court_w, court_h)

        # Scale factors to map court metres to PDF points
        scale_x = court_w / _COURT_LENGTH_M
        scale_y = court_h / _COURT_WIDTH_M

        for shot in shots:
            sx = shot.get("x", 0.0)
            sy = shot.get("y", 0.0)
            made = shot.get("made", False)

            px = court_x + sx * scale_x
            py = court_y + sy * scale_y
            radius = 4

            if made:
                c.setFillColor(self._color_accent)
                c.setStrokeColor(self._color_accent)
                c.circle(px, py, radius, fill=1, stroke=0)
            else:
                c.setStrokeColor(self._color_accent)
                c.setLineWidth(1)
                c.circle(px, py, radius, fill=0, stroke=1)

        # Legend
        legend_y = court_y - 20
        c.setFillColor(self._color_accent)
        c.circle(ml + 8, legend_y + 4, 4, fill=1, stroke=0)
        c.setFillColor(self._color_text)
        c.setFont(self._font, 8)
        c.drawString(ml + 16, legend_y + 1, "Made")

        c.setStrokeColor(self._color_accent)
        c.setLineWidth(1)
        c.circle(ml + 70, legend_y + 4, 4, fill=0, stroke=1)
        c.drawString(ml + 78, legend_y + 1, "Missed")

    def _build_coach_section(
        self, c: rl_canvas.Canvas, coach: dict[str, Any]
    ) -> None:
        """Render the coaching analytics section."""
        ml = self._margins["left"]
        mr = self._margins["right"]
        pw = self._page_width
        ph = self._page_height
        mt = self._margins["top"]

        content_width = pw - ml - mr
        y = ph - mt - 40

        c.setFont(f"{self._font}-Bold", self._heading_size)
        c.setFillColor(self._color_primary)
        c.drawString(ml, y, "Coaching Analytics")
        y -= 8
        c.setStrokeColor(self._color_accent)
        c.setLineWidth(2)
        c.line(ml, y, ml + content_width, y)
        y -= 25

        c.setFont(self._font, self._font_size)
        c.setFillColor(self._color_text)
        for key, value in coach.items():
            label = key.replace("_", " ").title()
            formatted = f"{value:.3f}" if isinstance(value, float) else str(value)
            c.drawString(ml, y, f"{label}:")
            c.drawString(ml + 180, y, formatted)
            y -= 20

    def _build_events_section(
        self, c: rl_canvas.Canvas, events: list[dict[str, Any]]
    ) -> None:
        """Render a chronological play-by-play event list."""
        ml = self._margins["left"]
        mr = self._margins["right"]
        pw = self._page_width
        ph = self._page_height
        mt = self._margins["top"]
        mb = self._margins["bottom"]

        content_width = pw - ml - mr
        y = ph - mt - 40

        c.setFont(f"{self._font}-Bold", self._heading_size)
        c.setFillColor(self._color_primary)
        c.drawString(ml, y, "Play-by-Play Events")
        y -= 8
        c.setStrokeColor(self._color_accent)
        c.setLineWidth(2)
        c.line(ml, y, ml + content_width, y)
        y -= 20

        c.setFont(self._font, self._font_size)
        for event in events:
            if y < mb + 20:
                break
            ts = event.get("timestamp", event.get("timestamp_ms", "—"))
            ts_str = f"{ts:.1f}s" if isinstance(ts, (int, float)) else str(ts)
            evt_type = str(event.get("event_type", "unknown")).upper()
            involved = event.get("players_involved", [])
            involved_str = ", ".join(str(p) for p in involved) if involved else ""

            c.setFillColor(self._color_light_text)
            c.drawString(ml, y, ts_str)
            c.setFillColor(self._color_accent)
            c.drawString(ml + 60, y, evt_type)
            c.setFillColor(self._color_text)
            if involved_str:
                c.drawString(ml + 150, y, involved_str)
            y -= 16

    # ------------------------------------------------------------------
    # Court drawing
    # ------------------------------------------------------------------

    def _draw_court(
        self,
        c: rl_canvas.Canvas,
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> None:
        """
        Draw an NBA half-court outline.

        All coordinates are in PDF points. The court is oriented with the
        basket on the left edge and the half-court line on the right.

        Draws:
          - Court boundary rectangle
          - Paint / key (restricted area rectangle)
          - Free-throw circle (top arc only)
          - Three-point arc with corner extensions
          - Basket circle and backboard
        """
        c.saveState()

        # Court boundary
        c.setStrokeColor(self._color_secondary)
        c.setLineWidth(1.5)
        c.rect(x, y, width, height, fill=0, stroke=1)

        # Scale factors
        sx = width / _COURT_LENGTH_M
        sy = height / _COURT_WIDTH_M

        # Basket position: 1.575m from baseline, centred vertically
        basket_x = x + 1.575 * sx
        basket_y = y + (_COURT_WIDTH_M / 2) * sy

        # Paint / key
        paint_w = 5.79 * sx   # NBA restricted area length
        paint_h = 4.88 * sy   # NBA key width
        paint_x = x
        paint_y = basket_y - paint_h / 2
        c.rect(paint_x, paint_y, paint_w, paint_h, fill=0, stroke=1)

        # Free-throw circle (top half arc above key)
        ft_cx = x + 5.79 * sx
        ft_cy = basket_y
        ft_r = (4.88 / 2) * sy  # half the key width as radius
        c.arc(ft_cx - ft_r, ft_cy - ft_r, ft_cx + ft_r, ft_cy + ft_r,
              startAng=0, extent=180)

        # Three-point arc
        three_r_pts = _COURT_THREE_PT_RADIUS_M * sx
        # The arc is centred on the basket; draw only the portion that
        # falls within the court boundary using bezier approximation
        # via reportlab's arc (SVG-style ellipse arc)
        three_corner_y_m = _COURT_WIDTH_M / 2 - 0.9  # ~corner 3pt line
        corner_dist_y = three_corner_y_m * sy

        # Corner 3pt lines (straight segments near baseline)
        corner_line_len = 1.575 * sx  # approx baseline to arc start
        # Top corner (positive y side)
        c.line(x, basket_y + corner_dist_y, x + corner_line_len, basket_y + corner_dist_y)
        # Bottom corner (negative y side)
        c.line(x, basket_y - corner_dist_y, x + corner_line_len, basket_y - corner_dist_y)

        # Arc segment (180-degree sweep, left half of a circle)
        arc_cx = basket_x
        arc_cy = basket_y
        c.arc(
            arc_cx - three_r_pts,
            arc_cy - three_r_pts,
            arc_cx + three_r_pts,
            arc_cy + three_r_pts,
            startAng=270 - _angle_deg(corner_dist_y / three_r_pts),
            extent=2 * _angle_deg(corner_dist_y / three_r_pts),
        )

        # Basket circle
        basket_r = 0.23 * sx
        c.setStrokeColor(self._color_accent)
        c.circle(basket_x, basket_y, basket_r, fill=0, stroke=1)

        # Backboard (small rectangle at baseline)
        bb_half = 0.9 * sy
        bb_x = x + 0.5 * sx
        c.setLineWidth(2.5)
        c.line(bb_x, basket_y - bb_half, bb_x, basket_y + bb_half)

        c.restoreState()

    # ------------------------------------------------------------------
    # Page decoration
    # ------------------------------------------------------------------

    def _draw_page_header(
        self, c: rl_canvas.Canvas, title: str, page_num: int
    ) -> None:
        """Draw a thin header bar and page number on each page."""
        pw = self._page_width
        ph = self._page_height
        header_y = ph - self._margins["top"] + 10

        c.setStrokeColor(self._color_primary)
        c.setLineWidth(0.5)
        c.line(self._margins["left"], header_y, pw - self._margins["right"], header_y)

        c.setFont(self._font, 8)
        c.setFillColor(self._color_light_text)
        c.drawString(self._margins["left"], header_y + 4, title)
        c.drawRightString(
            pw - self._margins["right"], header_y + 4, f"Page {page_num}"
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_shots(players: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Gather shot dicts from all player_summaries entries."""
        shots: list[dict[str, Any]] = []
        for player in players:
            for shot in player.get("shots", []):
                shots.append(shot)
        return shots


# ---------------------------------------------------------------------------
# Math helper
# ---------------------------------------------------------------------------


def _angle_deg(sin_val: float) -> float:
    """
    Return the angle in degrees whose sine is *sin_val*.

    Clamps the input to [-1, 1] to prevent domain errors at the corner
    of the three-point line where the geometry approaches the boundary.
    """
    clamped = max(-1.0, min(1.0, sin_val))
    return math.degrees(math.asin(clamped))
