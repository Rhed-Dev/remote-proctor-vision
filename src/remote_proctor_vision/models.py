"""Core domain models shared across pipeline, scoring, storage, and API layers.

Everything that crosses a system boundary is a pydantic model with
``extra="forbid"`` so malformed payloads fail loudly at the edge instead of
deep inside the pipeline.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base model that rejects unknown fields at every boundary."""

    model_config = ConfigDict(extra="forbid")


class Severity(StrEnum):
    """Severity band derived from the numeric severity score."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        """Ordinal used to sort and compare bands (LOW=0 .. CRITICAL=3)."""
        return _SEVERITY_RANK[self]


_SEVERITY_RANK: dict[str, int] = {
    "low": 0,
    "medium": 1,
    "high": 2,
    "critical": 3,
}


class EventType(StrEnum):
    """Typed per-frame observations emitted by the frame pipeline."""

    FACE_COUNT = "face_count"
    PHONE_PRESENT = "phone_present"
    PERSON_ABSENT = "person_absent"
    GAZE_OFFSCREEN = "gaze_offscreen_heuristic"


class BBox(StrictModel):
    """Axis-aligned box in normalised ``[0, 1]`` image coordinates."""

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)

    @property
    def center_x(self) -> float:
        return self.x + self.w / 2.0

    @property
    def center_y(self) -> float:
        return self.y + self.h / 2.0

    @property
    def area(self) -> float:
        return self.w * self.h

    @property
    def aspect(self) -> float:
        """Width/height ratio; low values suggest a turned (profile) face."""
        return self.w / self.h


class Detection(StrictModel):
    """A single raw detector hit on one frame.

    Boxes are normalised so detections stay comparable across detectors and
    frame resolutions. ``source`` is stamped by the pipeline with the name of
    the detector that produced the hit.
    """

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BBox | None = None
    source: str | None = None


class FrameEvent(StrictModel):
    """A typed observation derived from the merged detections of one frame.

    The pipeline emits a *dense* signal: every sampled frame produces one
    event per :class:`EventType`, with ``value`` encoding the observation
    (a count for ``face_count``, ``0/1`` for the binary types). Density is
    what makes windowed ratios in the scorer meaningful.
    """

    t: float = Field(ge=0.0, description="Seconds from session start.")
    type: EventType
    value: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    source: str = "pipeline"


class RuleConfig(StrictModel):
    """Configuration for one temporal scoring rule."""

    name: str
    title: str
    event_type: EventType
    value_min: float = Field(default=1.0, description="Event is 'active' when value >= this.")
    window_s: float = Field(gt=0.0, description="Sliding window length in seconds.")
    enter_ratio: float = Field(gt=0.0, le=1.0, description="Open incident at this active ratio.")
    exit_ratio: float = Field(ge=0.0, lt=1.0, description="Close incident at this active ratio.")
    min_samples: int = Field(default=3, ge=1, description="Samples required before opening.")
    min_duration_s: float = Field(ge=0.0, description="Discard incidents shorter than this.")
    weight: float = Field(gt=0.0, le=1.0, description="Rule weight in the severity formula.")
    cooldown_s: float = Field(ge=0.0, description="Re-activations within this gap are merged.")
    saturation_s: float = Field(
        default=30.0,
        gt=0.0,
        description="Duration at which the severity duration factor saturates at 1.0.",
    )

    @model_validator(mode="after")
    def _check_hysteresis(self) -> RuleConfig:
        if self.exit_ratio >= self.enter_ratio:
            raise ValueError("exit_ratio must be strictly below enter_ratio (hysteresis)")
        return self


class Incident(StrictModel):
    """A stable, scored span on the session timeline.

    Incidents are what reviewers see; they are produced either by the
    temporal scorer (``source="vision"``) or by session analytics
    (``source="session"``).
    """

    rule: str
    source: Literal["vision", "session"]
    title: str
    start_t: float = Field(ge=0.0)
    end_t: float = Field(ge=0.0)
    severity_score: float = Field(ge=0.0, le=100.0)
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str
    evidence: dict[str, str | int | float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_span(self) -> Incident:
        if self.end_t < self.start_t:
            raise ValueError("end_t must be >= start_t")
        return self

    @property
    def duration_s(self) -> float:
        return self.end_t - self.start_t


class AnalyticsSummary(StrictModel):
    """Aggregate view of the non-vision session log."""

    entry_count: int = 0
    login_count: int = 0
    unique_ips: int = 0
    unique_devices: int = 0
    unique_tokens: int = 0
    cities: list[str] = Field(default_factory=list)


class PipelineStats(StrictModel):
    """How much work the adaptive sampler actually did."""

    total_frames: int = Field(ge=0)
    sampled_frames: int = Field(ge=0)


class SessionReport(StrictModel):
    """The complete analysis result for one session.

    This is the single artifact persisted per session and the only thing the
    report endpoints need; it deliberately contains no raw candidate id and
    no frame data.
    """

    schema_version: int = 1
    session_id: str
    candidate_hash: str
    generated_at: datetime
    duration_s: float = Field(gt=0.0)
    incidents: list[Incident] = Field(default_factory=list)
    max_severity: Severity | None = None
    event_counts: dict[str, int] = Field(default_factory=dict)
    pipeline: PipelineStats | None = None
    analytics: AnalyticsSummary = Field(default_factory=AnalyticsSummary)
