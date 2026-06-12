"""End-to-end orchestration: vision + session signals fused into one report."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from helpers import stream
from remote_proctor_vision.analytics import SessionLog, SessionLogEntry
from remote_proctor_vision.config import Settings
from remote_proctor_vision.geo import GeoPoint, StaticGeoProvider
from remote_proctor_vision.models import EventType
from remote_proctor_vision.service import analyze_session
from remote_proctor_vision.store import EventStore

EXAM_START = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)


def _session_log() -> SessionLog:
    def login(seconds: int, ip: str, token: str) -> SessionLogEntry:
        return SessionLogEntry(
            kind="login",
            t=EXAM_START + timedelta(seconds=seconds),
            ip=ip,
            session_token=token,
            device_fingerprint=f"fp-{token}",
        )

    return SessionLog(exam_start=EXAM_START, entries=[
        login(0, "10.0.0.1", "tok-a"), login(18, "10.0.0.2", "tok-b"),
    ])


GEO = StaticGeoProvider({
    "10.0.0.1": GeoPoint(city="Singapore", lat=1.3521, lon=103.8198),
    "10.0.0.2": GeoPoint(city="New York", lat=40.7128, lon=-74.0060),
})


def test_vision_and_session_incidents_share_one_timeline(
    settings: Settings, store: EventStore
) -> None:
    events = stream("0000011111111111110000", EventType.PHONE_PRESENT, confidence=0.85)
    report = analyze_session(
        session_id="fused-1",
        candidate_id="candidate-007",
        settings=settings,
        store=store,
        events=events,
        session_log=_session_log(),
        geo=GEO,
    )
    rules = [incident.rule for incident in report.incidents]
    assert "phone_present" in rules
    assert "impossible_travel" in rules
    assert report.incidents == sorted(
        report.incidents, key=lambda i: (i.start_t, i.rule)
    )
    assert report.duration_s >= 21.0
    assert report.max_severity is not None
    assert report.event_counts.get("phone_present") == 13
    assert report.analytics.login_count == 2
    # persisted and reloadable
    loaded = store.load_report("fused-1")
    assert loaded is not None
    assert len(loaded.incidents) == len(report.incidents)


def test_raw_candidate_id_never_reaches_the_database(
    settings: Settings, store: EventStore, tmp_path: Path
) -> None:
    raw_id = "alice.super.secret@example.com"
    report = analyze_session(
        session_id="privacy-1",
        candidate_id=raw_id,
        settings=settings,
        store=store,
        events=stream("111111", EventType.PERSON_ABSENT),
    )
    assert raw_id not in report.candidate_hash
    db_bytes = Path(settings.db_path).read_bytes()
    assert raw_id.encode() not in db_bytes
    assert b"alice.super.secret" not in db_bytes


def test_session_log_only_analysis_works_without_frames(
    settings: Settings, store: EventStore
) -> None:
    report = analyze_session(
        session_id="log-only",
        candidate_id="candidate-1",
        settings=settings,
        store=store,
        session_log=_session_log(),
        geo=GEO,
    )
    assert {incident.source for incident in report.incidents} == {"session"}
    assert report.pipeline is None
    assert report.duration_s >= 18.0


def test_report_json_is_loadable_via_model(settings: Settings, store: EventStore) -> None:
    report = analyze_session(
        session_id="json-1",
        candidate_id="candidate-2",
        settings=settings,
        store=store,
        events=stream("11111111", EventType.PERSON_ABSENT),
    )
    payload = json.loads(report.model_dump_json())
    assert payload["session_id"] == "json-1"
    assert payload["schema_version"] == 1
