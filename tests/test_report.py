"""Report rendering: HTML timeline, severity classes, privacy guarantees."""

from __future__ import annotations

from datetime import UTC, datetime

from remote_proctor_vision.models import (
    AnalyticsSummary,
    Incident,
    PipelineStats,
    SessionReport,
)
from remote_proctor_vision.report import render_html, render_json


def _incident(rule: str, start: float, end: float, score: float, source: str) -> Incident:
    from remote_proctor_vision.scoring import severity_band

    return Incident(
        rule=rule,
        source=source,  # type: ignore[arg-type]
        title=rule.replace("_", " ").title(),
        start_t=start,
        end_t=end,
        severity_score=score,
        severity=severity_band(score),
        confidence=0.9,
        summary=f"{rule} {start:.0f}-{end:.0f}",
        evidence={"window_s": 8.0},
    )


def _report(incidents: list[Incident]) -> SessionReport:
    return SessionReport(
        session_id="report-1",
        candidate_hash="a" * 64,
        generated_at=datetime(2026, 6, 1, 10, 30, tzinfo=UTC),
        duration_s=120.0,
        incidents=incidents,
        max_severity=max((i.severity for i in incidents), default=None, key=lambda s: s.rank),
        pipeline=PipelineStats(total_frames=1200, sampled_frames=140),
        analytics=AnalyticsSummary(entry_count=3, login_count=2, unique_ips=2),
    )


def test_html_report_contains_timeline_and_cards() -> None:
    html = render_html(
        _report(
            [
                _incident("second_person", 41.0, 72.0, 55.0, "vision"),
                _incident("impossible_travel", 0.0, 18.0, 95.0, "session"),
            ]
        )
    )
    assert "report-1" in html
    assert "Second Person" in html
    assert 'class="band high"' in html
    assert 'class="band critical"' in html
    assert "Impossible Travel" in html  # session panel + card
    assert "frames sampled" in html and "140" in html


def test_html_report_shows_only_hash_prefix() -> None:
    html = render_html(_report([]))
    assert "a" * 16 in html
    assert "a" * 64 not in html  # full hash never rendered
    assert "salted hash" in html


def test_empty_report_renders_clean_session() -> None:
    html = render_html(_report([]))
    assert "clean session" in html.lower()


def test_band_geometry_stays_within_track() -> None:
    # An incident at the very end of the session must not overflow 100%.
    html = render_html(_report([_incident("phone_present", 119.5, 120.0, 30.0, "vision")]))
    assert "width: 0.8%" in html or "width: 0.417%" in html


def test_json_report_roundtrips() -> None:
    report = _report([_incident("phone_present", 10.0, 20.0, 41.0, "vision")])
    payload = render_json(report)
    assert SessionReport.model_validate_json(payload).model_dump() == report.model_dump()
