"""
HoopsVision report generation.

Provides PDF, JSON export, and scout comparison modules.
"""

from hoopsvision.reports.json_export import ExportData, HoopsVisionJSONEncoder, JSONExporter
from hoopsvision.reports.pdf import PDFReportGenerator, ReportData
from hoopsvision.reports.scout import ComparisonResult, ScoutComparison

__all__ = [
    "PDFReportGenerator",
    "ReportData",
    "JSONExporter",
    "ExportData",
    "HoopsVisionJSONEncoder",
    "ScoutComparison",
    "ComparisonResult",
]
