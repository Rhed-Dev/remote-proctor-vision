"""Incident timeline reports: self-contained HTML via Jinja2, plus JSON.

The HTML report is a single file with inline CSS and zero external assets,
so it renders identically from disk, from the API, or inside a review tool.
It shows severity-coloured timeline bands per rule, incident cards with
evidence metadata, and the session-analytics panel.
"""

from __future__ import annotations

from jinja2 import Environment, PackageLoader, select_autoescape

from .models import Incident, SessionReport, Severity
from .timefmt import format_mmss

#: Minimum band width in percent so near-instant incidents stay visible.
_MIN_BAND_WIDTH_PCT = 0.8


def _environment() -> Environment:
    env = Environment(
        loader=PackageLoader("remote_proctor_vision", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
    )
    env.filters["mmss"] = format_mmss
    return env


def _timeline_rows(report: SessionReport) -> list[dict[str, object]]:
    duration = max(report.duration_s, 1e-9)
    rows: dict[str, dict[str, object]] = {}
    for incident in report.incidents:
        row = rows.setdefault(
            incident.rule,
            {"rule": incident.rule, "title": incident.title, "bands": []},
        )
        left = min(100.0, 100.0 * incident.start_t / duration)
        width = max(_MIN_BAND_WIDTH_PCT, 100.0 * incident.duration_s / duration)
        width = min(width, 100.0 - left)
        bands = row["bands"]
        assert isinstance(bands, list)
        bands.append(
            {
                "left": round(left, 3),
                "width": round(width, 3),
                "severity": incident.severity.value,
                "label": incident.summary,
            }
        )
    return list(rows.values())


def _sorted_cards(report: SessionReport) -> list[Incident]:
    return sorted(
        report.incidents,
        key=lambda incident: (-incident.severity_score, incident.start_t, incident.rule),
    )


def _severity_counts(report: SessionReport) -> dict[str, int]:
    counts = {severity.value: 0 for severity in Severity}
    for incident in report.incidents:
        counts[incident.severity.value] += 1
    return counts


def render_html(report: SessionReport) -> str:
    """Render the complete incident timeline report as standalone HTML."""
    template = _environment().get_template("report.html.j2")
    return template.render(
        report=report,
        rows=_timeline_rows(report),
        cards=_sorted_cards(report),
        counts=_severity_counts(report),
        session_incidents=[i for i in report.incidents if i.source == "session"],
        vision_incidents=[i for i in report.incidents if i.source == "vision"],
    )


def render_json(report: SessionReport) -> str:
    """The same report as machine-readable JSON."""
    return report.model_dump_json(indent=2)
