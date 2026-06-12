"""Temporal scoring: sliding windows with hysteresis turn noisy per-frame
detections into stable, scored incidents.

Raw detector output flickers -- a Haar cascade can miss the same face every
third frame. Flagging every flicker would bury reviewers in false positives,
so each rule watches the *ratio of active samples* inside a sliding time
window and applies hysteresis:

* an incident **opens** only when the active ratio reaches ``enter_ratio``
  (with at least ``min_samples`` observed), and
* it **closes** only when the ratio falls to ``exit_ratio`` -- strictly below
  the entry bar, so a single missed detection cannot close it.

Incidents shorter than ``min_duration_s`` are discarded, and re-activations
within ``cooldown_s`` of the previous incident are merged into it instead of
spamming the timeline.

Severity is ``100 * weight * mean_confidence * duration_factor`` where
``duration_factor = 0.4 + 0.6 * min(1, duration / saturation_s)`` -- the
floor exists because hysteresis already guarantees a minimum duration, and
the cap keeps a 10-minute absence from drowning out a 30-second phone call.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import fmean

from .models import EventType, FrameEvent, Incident, RuleConfig, Severity
from .timefmt import format_mmss

DEFAULT_RULES: tuple[RuleConfig, ...] = (
    RuleConfig(
        name="person_absent",
        title="Candidate absent",
        event_type=EventType.PERSON_ABSENT,
        value_min=1.0,
        window_s=8.0,
        enter_ratio=0.6,
        exit_ratio=0.25,
        min_samples=3,
        min_duration_s=3.0,
        weight=0.7,
        cooldown_s=10.0,
        saturation_s=30.0,
    ),
    RuleConfig(
        name="second_person",
        title="Second person visible",
        event_type=EventType.FACE_COUNT,
        value_min=2.0,
        window_s=8.0,
        enter_ratio=0.6,
        exit_ratio=0.25,
        min_samples=3,
        min_duration_s=3.0,
        weight=1.0,
        cooldown_s=10.0,
        saturation_s=30.0,
    ),
    RuleConfig(
        name="phone_present",
        title="Phone visible",
        event_type=EventType.PHONE_PRESENT,
        value_min=1.0,
        window_s=6.0,
        enter_ratio=0.5,
        exit_ratio=0.2,
        min_samples=3,
        min_duration_s=2.5,
        weight=0.9,
        cooldown_s=10.0,
        saturation_s=20.0,
    ),
    RuleConfig(
        name="gaze_offscreen",
        title="Gaze off-screen",
        event_type=EventType.GAZE_OFFSCREEN,
        value_min=1.0,
        window_s=6.0,
        enter_ratio=0.5,
        exit_ratio=0.2,
        min_samples=3,
        min_duration_s=2.5,
        weight=0.4,
        cooldown_s=8.0,
        saturation_s=30.0,
    ),
)

#: Severity duration factor floor; hysteresis already enforces a minimum
#: duration, so even the shortest surviving incident keeps 40% of its weight.
_DURATION_FLOOR = 0.4


def severity_score(
    duration_s: float, confidence: float, weight: float, saturation_s: float
) -> float:
    """Numeric severity in ``[0, 100]``: duration x confidence x rule weight."""
    duration_factor = _DURATION_FLOOR + (1.0 - _DURATION_FLOOR) * min(
        1.0, max(0.0, duration_s) / saturation_s
    )
    return round(100.0 * weight * confidence * duration_factor, 1)


def severity_band(score: float) -> Severity:
    """Map a numeric score onto the four reviewer-facing bands."""
    if score >= 70.0:
        return Severity.CRITICAL
    if score >= 45.0:
        return Severity.HIGH
    if score >= 20.0:
        return Severity.MEDIUM
    return Severity.LOW


@dataclass
class _Sample:
    t: float
    active: bool
    confidence: float


@dataclass
class _Draft:
    """An incident still being accumulated."""

    start_t: float
    end_t: float
    confidences: list[float] = field(default_factory=list)


class TemporalScorer:
    """Aggregate a dense event stream into incidents, one rule at a time."""

    def __init__(self, rules: Sequence[RuleConfig] | None = None) -> None:
        self._rules: list[RuleConfig] = list(DEFAULT_RULES if rules is None else rules)

    @property
    def rules(self) -> list[RuleConfig]:
        return list(self._rules)

    def score(self, events: Sequence[FrameEvent]) -> list[Incident]:
        """Score ``events`` against every rule and return sorted incidents."""
        ordered = sorted(events, key=lambda e: e.t)
        incidents: list[Incident] = []
        for rule in self._rules:
            incidents.extend(self._score_rule(rule, ordered))
        incidents.sort(key=lambda incident: (incident.start_t, incident.rule))
        return incidents

    def _score_rule(self, rule: RuleConfig, events: Sequence[FrameEvent]) -> list[Incident]:
        samples = [
            _Sample(t=event.t, active=event.value >= rule.value_min, confidence=event.confidence)
            for event in events
            if event.type == rule.event_type
        ]
        drafts = self._collect_drafts(rule, samples)
        merged = self._merge_cooldown(drafts, rule.cooldown_s)
        return [
            self._finalise(rule, draft)
            for draft in merged
            if draft.end_t - draft.start_t >= rule.min_duration_s
        ]

    @staticmethod
    def _collect_drafts(rule: RuleConfig, samples: Sequence[_Sample]) -> list[_Draft]:
        drafts: list[_Draft] = []
        window: deque[_Sample] = deque()
        open_draft: _Draft | None = None
        for sample in samples:
            window.append(sample)
            while window and window[0].t < sample.t - rule.window_s:
                window.popleft()
            ratio = sum(1 for s in window if s.active) / len(window)
            if open_draft is None:
                if len(window) >= rule.min_samples and ratio >= rule.enter_ratio:
                    actives = [s for s in window if s.active]
                    open_draft = _Draft(
                        start_t=actives[0].t,
                        end_t=actives[-1].t,
                        confidences=[s.confidence for s in actives],
                    )
                continue
            if sample.active:
                open_draft.end_t = sample.t
                open_draft.confidences.append(sample.confidence)
            if ratio <= rule.exit_ratio:
                drafts.append(open_draft)
                open_draft = None
        if open_draft is not None:
            drafts.append(open_draft)
        return drafts

    @staticmethod
    def _merge_cooldown(drafts: Sequence[_Draft], cooldown_s: float) -> list[_Draft]:
        """Fold re-activations within the cooldown gap into the prior draft."""
        merged: list[_Draft] = []
        for draft in drafts:
            if merged and draft.start_t - merged[-1].end_t <= cooldown_s:
                previous = merged[-1]
                previous.end_t = max(previous.end_t, draft.end_t)
                previous.confidences.extend(draft.confidences)
            else:
                merged.append(draft)
        return merged

    @staticmethod
    def _finalise(rule: RuleConfig, draft: _Draft) -> Incident:
        duration = draft.end_t - draft.start_t
        confidence = fmean(draft.confidences) if draft.confidences else 0.0
        score = severity_score(duration, confidence, rule.weight, rule.saturation_s)
        span = f"{format_mmss(draft.start_t)}-{format_mmss(draft.end_t)}"
        return Incident(
            rule=rule.name,
            source="vision",
            title=rule.title,
            start_t=draft.start_t,
            end_t=draft.end_t,
            severity_score=score,
            severity=severity_band(score),
            confidence=round(min(1.0, confidence), 3),
            summary=f"{rule.title} {span} ({duration:.0f}s)",
            evidence={
                "active_samples": len(draft.confidences),
                "window_s": rule.window_s,
                "peak_confidence": round(max(draft.confidences, default=0.0), 3),
            },
        )
