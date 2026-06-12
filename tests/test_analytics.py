"""Session analytics: haversine, impossible travel, concurrency, device changes."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from remote_proctor_vision.analytics import (
    SessionAnalyzer,
    SessionLog,
    SessionLogEntry,
)
from remote_proctor_vision.geo import GeoPoint, StaticGeoProvider, haversine_km

EXAM_START = datetime(2026, 6, 1, 9, 0, 0, tzinfo=UTC)

SINGAPORE = GeoPoint(city="Singapore", lat=1.3521, lon=103.8198)
NEW_YORK = GeoPoint(city="New York", lat=40.7128, lon=-74.0060)
MANILA = GeoPoint(city="Manila", lat=14.5995, lon=120.9842)


def entry(
    kind: str,
    seconds: float,
    ip: str,
    token: str = "tok-a",
    fingerprint: str = "fp-1",
) -> SessionLogEntry:
    return SessionLogEntry(
        kind=kind,  # type: ignore[arg-type]
        t=EXAM_START + timedelta(seconds=seconds),
        ip=ip,
        session_token=token,
        device_fingerprint=fingerprint,
    )


def make_log(entries: list[SessionLogEntry]) -> SessionLog:
    return SessionLog(exam_start=EXAM_START, entries=entries)


@pytest.fixture
def geo() -> StaticGeoProvider:
    return StaticGeoProvider(
        {"10.0.0.1": SINGAPORE, "10.0.0.2": NEW_YORK, "10.0.0.3": MANILA}
    )


def test_haversine_known_distances() -> None:
    assert haversine_km(SINGAPORE, NEW_YORK) == pytest.approx(15_340, rel=0.02)
    assert haversine_km(SINGAPORE, SINGAPORE) == 0.0


def test_bundled_geo_fixture_loads() -> None:
    provider = StaticGeoProvider.bundled()
    assert len(provider) >= 10
    point = provider.lookup("203.0.113.5")
    assert point is not None and point.city == "Singapore"
    assert provider.lookup("8.8.8.8") is None


def test_impossible_travel_flagged(geo: StaticGeoProvider) -> None:
    log = make_log(
        [entry("login", 0, "10.0.0.1"), entry("login", 18, "10.0.0.2", token="tok-b")]
    )
    incidents = SessionAnalyzer(geo).analyze(log)
    travel = [i for i in incidents if i.rule == "impossible_travel"]
    assert len(travel) == 1
    assert travel[0].severity.value == "critical"
    assert travel[0].evidence["from_city"] == "Singapore"
    assert travel[0].evidence["to_city"] == "New York"
    assert float(travel[0].evidence["speed_kmh"]) > 900.0


def test_plausible_travel_not_flagged(geo: StaticGeoProvider) -> None:
    # Singapore -> Manila (~2,390 km) in 4 hours is ~600 km/h: a flight.
    log = make_log(
        [entry("login", 0, "10.0.0.1"), entry("login", 4 * 3600, "10.0.0.3", token="tok-b")]
    )
    incidents = SessionAnalyzer(geo).analyze(log)
    assert [i for i in incidents if i.rule == "impossible_travel"] == []


def test_same_metro_ip_wobble_ignored() -> None:
    nearby = GeoPoint(city="Singapore-East", lat=1.36, lon=103.99)
    provider = StaticGeoProvider({"10.0.0.1": SINGAPORE, "10.0.0.9": nearby})
    log = make_log(
        [entry("login", 0, "10.0.0.1"), entry("login", 5, "10.0.0.9", token="tok-b")]
    )
    incidents = SessionAnalyzer(provider).analyze(log)
    assert [i for i in incidents if i.rule == "impossible_travel"] == []


def test_unknown_ip_skipped_not_crashed(geo: StaticGeoProvider) -> None:
    log = make_log(
        [entry("login", 0, "172.16.0.9"), entry("login", 10, "10.0.0.2", token="tok-b")]
    )
    assert [
        i for i in SessionAnalyzer(geo).analyze(log) if i.rule == "impossible_travel"
    ] == []


def test_concurrent_sessions_from_different_devices(geo: StaticGeoProvider) -> None:
    log = make_log(
        [
            entry("login", 0, "10.0.0.1", token="tok-a", fingerprint="fp-mac"),
            entry("logout", 40, "10.0.0.1", token="tok-a", fingerprint="fp-mac"),
            entry("login", 10, "10.0.0.2", token="tok-b", fingerprint="fp-win"),
            entry("logout", 30, "10.0.0.2", token="tok-b", fingerprint="fp-win"),
        ]
    )
    concurrent = [
        i for i in SessionAnalyzer(geo).analyze(log) if i.rule == "concurrent_session"
    ]
    assert len(concurrent) == 1
    assert concurrent[0].start_t == 10.0
    assert concurrent[0].end_t == 30.0


def test_reconnect_same_device_is_not_concurrent(geo: StaticGeoProvider) -> None:
    log = make_log(
        [
            entry("login", 0, "10.0.0.1", token="tok-a", fingerprint="fp-mac"),
            entry("heartbeat", 40, "10.0.0.1", token="tok-a", fingerprint="fp-mac"),
            entry("login", 10, "10.0.0.1", token="tok-b", fingerprint="fp-mac"),
            entry("logout", 30, "10.0.0.1", token="tok-b", fingerprint="fp-mac"),
        ]
    )
    incidents = SessionAnalyzer(geo).analyze(log)
    assert [i for i in incidents if i.rule == "concurrent_session"] == []


def test_device_fingerprint_change_mid_session(geo: StaticGeoProvider) -> None:
    log = make_log(
        [
            entry("login", 0, "10.0.0.1", fingerprint="fp-mac-safari"),
            entry("heartbeat", 28, "10.0.0.1", fingerprint="fp-mac-chrome"),
        ]
    )
    changes = [i for i in SessionAnalyzer(geo).analyze(log) if i.rule == "device_change"]
    assert len(changes) == 1
    assert changes[0].start_t == 28.0
    assert changes[0].evidence["previous_fingerprint"] == "fp-mac-safari"


def test_stable_fingerprint_raises_nothing(geo: StaticGeoProvider) -> None:
    log = make_log(
        [
            entry("login", 0, "10.0.0.1"),
            entry("heartbeat", 30, "10.0.0.1"),
            entry("logout", 60, "10.0.0.1"),
        ]
    )
    assert [i for i in SessionAnalyzer(geo).analyze(log) if i.rule == "device_change"] == []


def test_summary_aggregates(geo: StaticGeoProvider) -> None:
    log = make_log(
        [
            entry("login", 0, "10.0.0.1", token="tok-a", fingerprint="fp-mac"),
            entry("login", 18, "10.0.0.2", token="tok-b", fingerprint="fp-win"),
        ]
    )
    summary = SessionAnalyzer(geo).summarize(log)
    assert summary.entry_count == 2
    assert summary.login_count == 2
    assert summary.unique_ips == 2
    assert summary.unique_devices == 2
    assert summary.unique_tokens == 2
    assert summary.cities == ["New York", "Singapore"]


def test_demo_session_log_fixture_triggers_all_three_checks() -> None:
    fixture = Path(__file__).parent.parent / "examples" / "demo_session_log.json"
    log = SessionLog.model_validate(json.loads(fixture.read_text(encoding="utf-8")))
    incidents = SessionAnalyzer(StaticGeoProvider.bundled()).analyze(log)
    assert {i.rule for i in incidents} == {
        "impossible_travel",
        "concurrent_session",
        "device_change",
    }
