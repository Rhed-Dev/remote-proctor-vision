"""Session analytics: non-vision anomaly signals from the login/heartbeat log.

A camera only sees the desk; the session log sees the account. Three
independent checks run over the same schema and emit incidents onto the same
timeline as the vision rules:

* **Impossible travel** -- haversine distance between the geolocated IPs of
  successive logins versus elapsed time; faster than ``max_speed_kmh`` means
  the account was used from two places at once.
* **Concurrent sessions** -- two session tokens whose activity intervals
  overlap while coming from different devices or IPs.
* **Device change** -- the device fingerprint attached to a single token
  changes mid-exam.

Timestamps are converted to seconds since ``exam_start`` so session incidents
land on the same axis as vision incidents.
"""

from __future__ import annotations

from datetime import UTC, datetime
from itertools import combinations, pairwise
from typing import Literal

from pydantic import Field, field_validator

from .geo import GeoProvider, haversine_km
from .models import AnalyticsSummary, Incident, StrictModel
from .scoring import severity_band
from .timefmt import format_mmss

EntryKind = Literal["login", "logout", "heartbeat"]

DEFAULT_MAX_SPEED_KMH = 900.0
#: Ignore IP wobble below this distance (same metro area, CGNAT, VPN egress).
MIN_TRAVEL_DISTANCE_KM = 50.0

_TRAVEL_WEIGHT = 1.0
_CONCURRENT_WEIGHT = 0.9
_CONCURRENT_CONFIDENCE = 0.9
_DEVICE_CHANGE_WEIGHT = 0.75
_DEVICE_CHANGE_CONFIDENCE = 0.85


def _ensure_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


class SessionLogEntry(StrictModel):
    """One row of the session log schema."""

    kind: EntryKind
    t: datetime
    ip: str = Field(min_length=1, max_length=64)
    session_token: str = Field(min_length=1, max_length=128)
    user_agent: str = Field(default="", max_length=512)
    device_fingerprint: str = Field(default="", max_length=128)

    @field_validator("t")
    @classmethod
    def _normalise_t(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class SessionLog(StrictModel):
    """The full non-vision record of one exam session."""

    exam_start: datetime
    entries: list[SessionLogEntry] = Field(default_factory=list)

    @field_validator("exam_start")
    @classmethod
    def _normalise_start(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    def sorted_entries(self) -> list[SessionLogEntry]:
        return sorted(self.entries, key=lambda entry: entry.t)


class SessionAnalyzer:
    """Run all session-log checks against a pluggable geo provider."""

    def __init__(
        self, geo: GeoProvider, max_speed_kmh: float = DEFAULT_MAX_SPEED_KMH
    ) -> None:
        if max_speed_kmh <= 0:
            raise ValueError("max_speed_kmh must be positive")
        self._geo = geo
        self._max_speed_kmh = max_speed_kmh

    def analyze(self, log: SessionLog) -> list[Incident]:
        entries = log.sorted_entries()
        incidents = (
            self._impossible_travel(log, entries)
            + self._concurrent_sessions(log, entries)
            + self._device_changes(log, entries)
        )
        incidents.sort(key=lambda incident: (incident.start_t, incident.rule))
        return incidents

    def summarize(self, log: SessionLog) -> AnalyticsSummary:
        entries = log.entries
        cities = {
            point.city
            for entry in entries
            if (point := self._geo.lookup(entry.ip)) is not None
        }
        return AnalyticsSummary(
            entry_count=len(entries),
            login_count=sum(1 for entry in entries if entry.kind == "login"),
            unique_ips=len({entry.ip for entry in entries}),
            unique_devices=len({e.device_fingerprint for e in entries if e.device_fingerprint}),
            unique_tokens=len({entry.session_token for entry in entries}),
            cities=sorted(cities),
        )

    def _offset(self, log: SessionLog, t: datetime) -> float:
        return max(0.0, (t - log.exam_start).total_seconds())

    def _impossible_travel(
        self, log: SessionLog, entries: list[SessionLogEntry]
    ) -> list[Incident]:
        incidents: list[Incident] = []
        logins = [entry for entry in entries if entry.kind == "login"]
        for previous, current in pairwise(logins):
            origin = self._geo.lookup(previous.ip)
            target = self._geo.lookup(current.ip)
            if origin is None or target is None:
                continue
            distance_km = haversine_km(origin, target)
            if distance_km < MIN_TRAVEL_DISTANCE_KM:
                continue
            elapsed_h = max((current.t - previous.t).total_seconds(), 1.0) / 3600.0
            speed_kmh = distance_km / elapsed_h
            if speed_kmh <= self._max_speed_kmh:
                continue
            confidence = min(0.97, max(0.6, 1.0 - self._max_speed_kmh / speed_kmh))
            score = round(100.0 * _TRAVEL_WEIGHT * confidence, 1)
            start_t = self._offset(log, previous.t)
            end_t = max(start_t, self._offset(log, current.t))
            incidents.append(
                Incident(
                    rule="impossible_travel",
                    source="session",
                    title="Impossible travel",
                    start_t=start_t,
                    end_t=end_t,
                    severity_score=score,
                    severity=severity_band(score),
                    confidence=round(confidence, 3),
                    summary=(
                        f"Logins moved {origin.city} -> {target.city} "
                        f"({distance_km:.0f} km) implying {speed_kmh:.0f} km/h"
                    ),
                    evidence={
                        "from_city": origin.city,
                        "to_city": target.city,
                        "distance_km": round(distance_km, 1),
                        "speed_kmh": round(speed_kmh, 1),
                        "max_speed_kmh": self._max_speed_kmh,
                    },
                )
            )
        return incidents

    def _concurrent_sessions(
        self, log: SessionLog, entries: list[SessionLogEntry]
    ) -> list[Incident]:
        intervals: dict[str, tuple[datetime, datetime]] = {}
        devices: dict[str, set[str]] = {}
        ips: dict[str, set[str]] = {}
        for entry in entries:
            token = entry.session_token
            if token in intervals:
                first, last = intervals[token]
                intervals[token] = (min(first, entry.t), max(last, entry.t))
            else:
                intervals[token] = (entry.t, entry.t)
            if entry.device_fingerprint:
                devices.setdefault(token, set()).add(entry.device_fingerprint)
            ips.setdefault(token, set()).add(entry.ip)

        incidents: list[Incident] = []
        for token_a, token_b in combinations(sorted(intervals), 2):
            start_a, end_a = intervals[token_a]
            start_b, end_b = intervals[token_b]
            overlap_start = max(start_a, start_b)
            overlap_end = min(end_a, end_b)
            if overlap_end <= overlap_start:
                continue
            same_device = bool(devices.get(token_a, set()) & devices.get(token_b, set()))
            same_ip = bool(ips.get(token_a, set()) & ips.get(token_b, set()))
            if same_device or same_ip:
                continue  # a reconnect/refresh, not a second seat
            score = round(100.0 * _CONCURRENT_WEIGHT * _CONCURRENT_CONFIDENCE, 1)
            start_t = self._offset(log, overlap_start)
            end_t = max(start_t, self._offset(log, overlap_end))
            overlap_s = (overlap_end - overlap_start).total_seconds()
            incidents.append(
                Incident(
                    rule="concurrent_session",
                    source="session",
                    title="Concurrent sessions",
                    start_t=start_t,
                    end_t=end_t,
                    severity_score=score,
                    severity=severity_band(score),
                    confidence=_CONCURRENT_CONFIDENCE,
                    summary=(
                        f"Two sessions overlapped {format_mmss(start_t)}-{format_mmss(end_t)} "
                        f"({overlap_s:.0f}s) from different devices"
                    ),
                    evidence={
                        "token_a": token_a,
                        "token_b": token_b,
                        "overlap_s": round(overlap_s, 1),
                    },
                )
            )
        return incidents

    def _device_changes(
        self, log: SessionLog, entries: list[SessionLogEntry]
    ) -> list[Incident]:
        incidents: list[Incident] = []
        by_token: dict[str, list[SessionLogEntry]] = {}
        for entry in entries:
            if entry.device_fingerprint:
                by_token.setdefault(entry.session_token, []).append(entry)
        for token in sorted(by_token):
            for previous, current in pairwise(by_token[token]):
                if previous.device_fingerprint == current.device_fingerprint:
                    continue
                score = round(100.0 * _DEVICE_CHANGE_WEIGHT * _DEVICE_CHANGE_CONFIDENCE, 1)
                start_t = self._offset(log, current.t)
                incidents.append(
                    Incident(
                        rule="device_change",
                        source="session",
                        title="Device fingerprint changed",
                        start_t=start_t,
                        end_t=start_t + 1.0,
                        severity_score=score,
                        severity=severity_band(score),
                        confidence=_DEVICE_CHANGE_CONFIDENCE,
                        summary=(
                            f"Device fingerprint changed mid-session at {format_mmss(start_t)}"
                        ),
                        evidence={
                            "token": token,
                            "previous_fingerprint": previous.device_fingerprint,
                            "new_fingerprint": current.device_fingerprint,
                        },
                    )
                )
        return incidents
