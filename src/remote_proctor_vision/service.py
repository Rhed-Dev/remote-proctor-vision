"""One orchestration entrypoint shared by the API, the CLI, and the demo.

``analyze_session`` wires the layers together: frame pipeline (optional),
temporal scoring, session analytics (optional), report assembly, and
persistence. Keeping it in one place means the HTTP handler and the CLI are
thin shells over identical behaviour.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from .analytics import DEFAULT_MAX_SPEED_KMH, SessionAnalyzer, SessionLog
from .config import Settings
from .detectors.base import Detector
from .geo import GeoProvider, StaticGeoProvider
from .models import (
    AnalyticsSummary,
    FrameEvent,
    Incident,
    PipelineStats,
    RuleConfig,
    SessionReport,
)
from .pipeline import run_pipeline
from .privacy import PrivacyConfig, hash_candidate_id
from .sampling import SamplingConfig
from .scoring import TemporalScorer
from .store import EventStore


def analyze_session(
    *,
    session_id: str,
    candidate_id: str,
    settings: Settings,
    store: EventStore,
    source: Path | None = None,
    fps_hint: float | None = None,
    detectors: Sequence[Detector] = (),
    events: Sequence[FrameEvent] | None = None,
    session_log: SessionLog | None = None,
    geo: GeoProvider | None = None,
    rules: Sequence[RuleConfig] | None = None,
    sampling: SamplingConfig | None = None,
    max_speed_kmh: float = DEFAULT_MAX_SPEED_KMH,
    duration_s: float | None = None,
) -> SessionReport:
    """Analyse one session end-to-end and persist the result.

    Frame events come from running ``detectors`` over ``source`` and/or from
    pre-extracted ``events``; ``session_log`` adds the non-vision checks.
    """
    frame_events: list[FrameEvent] = list(events or [])
    stats: PipelineStats | None = None
    thumbnails: list[tuple[float, bytes]] = []
    total_duration = duration_s or 0.0

    if source is not None:
        result = run_pipeline(
            source=source,
            detectors=detectors,
            sampling=sampling,
            privacy=PrivacyConfig(store_thumbnails=settings.store_thumbnails),
            fps_hint=fps_hint,
        )
        frame_events.extend(result.events)
        stats = result.stats
        thumbnails = result.thumbnails
        total_duration = max(total_duration, result.duration_s)

    incidents: list[Incident] = TemporalScorer(rules).score(frame_events)

    analytics_summary = AnalyticsSummary()
    if session_log is not None:
        analyzer = SessionAnalyzer(geo or StaticGeoProvider.bundled(), max_speed_kmh)
        incidents.extend(analyzer.analyze(session_log))
        analytics_summary = analyzer.summarize(session_log)
    incidents.sort(key=lambda incident: (incident.start_t, incident.rule))

    if frame_events:
        total_duration = max(total_duration, max(event.t for event in frame_events))
    for incident in incidents:
        total_duration = max(total_duration, incident.end_t)
    total_duration = max(total_duration, 1.0)

    active_counts = Counter(
        event.type.value for event in frame_events if event.value >= 1.0
    )
    max_severity = (
        max(incidents, key=lambda incident: incident.severity.rank).severity
        if incidents
        else None
    )

    report = SessionReport(
        session_id=session_id,
        candidate_hash=hash_candidate_id(candidate_id, settings.hash_salt),
        generated_at=datetime.now(UTC),
        duration_s=total_duration,
        incidents=incidents,
        max_severity=max_severity,
        event_counts=dict(active_counts),
        pipeline=stats,
        analytics=analytics_summary,
    )
    store.save(report, events=frame_events, thumbnails=thumbnails)
    return report
