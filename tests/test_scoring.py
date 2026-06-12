"""Temporal scoring: hysteresis, cooldown merging, severity maths.

Every test feeds a crafted event stream (see ``helpers.stream``) so the
window/hysteresis behaviour is pinned down sample by sample.
"""

from __future__ import annotations

from helpers import stream
from remote_proctor_vision.models import EventType, Severity
from remote_proctor_vision.scoring import (
    DEFAULT_RULES,
    TemporalScorer,
    severity_band,
    severity_score,
)

ABSENT_RULE = next(r for r in DEFAULT_RULES if r.name == "person_absent")
SECOND_RULE = next(r for r in DEFAULT_RULES if r.name == "second_person")


def score_absent(pattern: str, **kwargs: float) -> list:  # type: ignore[type-arg]
    scorer = TemporalScorer([ABSENT_RULE])
    return scorer.score(stream(pattern, EventType.PERSON_ABSENT, **kwargs))


def test_flickering_signal_becomes_one_stable_incident() -> None:
    # ~67% duty cycle: a Haar cascade missing every third frame.
    incidents = score_absent("110110110110110110")
    assert len(incidents) == 1
    incident = incidents[0]
    assert incident.rule == "person_absent"
    assert incident.start_t == 0.0
    assert incident.end_t >= 15.0
    assert incident.summary.startswith("Candidate absent")


def test_sparse_noise_never_opens_an_incident() -> None:
    incidents = score_absent("1000010000100001000")
    assert incidents == []


def test_hysteresis_survives_short_gaps_without_closing() -> None:
    # Two missed samples mid-incident must not split it: exit ratio (0.25)
    # is far below the entry ratio (0.6).
    incidents = score_absent("11111111110011111111")
    assert len(incidents) == 1
    assert incidents[0].start_t == 0.0
    assert incidents[0].end_t == 19.0


def test_short_blip_is_discarded_by_min_duration() -> None:
    # Three actives open a candidate (ratio 1.0) but the span is 2s < 3s min.
    incidents = score_absent("1110000000000000")
    assert incidents == []


def test_cooldown_merges_reactivation_into_previous_incident() -> None:
    # 8 actives, 8-sample quiet gap (long enough to close), 8 actives again.
    # The second activation starts 9s after the first closed -> merged.
    incidents = score_absent("11111111" + "00000000" + "11111111")
    assert len(incidents) == 1
    assert incidents[0].start_t == 0.0
    assert incidents[0].end_t == 23.0


def test_gap_beyond_cooldown_yields_two_incidents() -> None:
    incidents = score_absent("11111111" + "0" * 20 + "11111111")
    assert len(incidents) == 2
    assert incidents[0].end_t == 7.0
    assert incidents[1].start_t == 28.0


def test_incident_open_at_stream_end_is_closed_at_last_active() -> None:
    incidents = score_absent("000011111111")
    assert len(incidents) == 1
    assert incidents[0].start_t == 4.0
    assert incidents[0].end_t == 11.0


def test_second_person_rule_reads_face_count_threshold() -> None:
    scorer = TemporalScorer([SECOND_RULE])
    two_faces = stream("1" * 12, EventType.FACE_COUNT, on_value=2.0)
    one_face = stream("1" * 12, EventType.FACE_COUNT, on_value=1.0)
    assert len(scorer.score(two_faces)) == 1
    assert scorer.score(one_face) == []


def test_confidence_aggregates_mean_and_peak() -> None:
    incidents = score_absent("111111111111", confidence=0.8)
    assert incidents[0].confidence == 0.8
    assert incidents[0].evidence["peak_confidence"] == 0.8
    assert incidents[0].evidence["active_samples"] == 12


def test_severity_grows_with_duration_then_saturates() -> None:
    short = severity_score(5.0, 0.9, 1.0, saturation_s=30.0)
    medium = severity_score(20.0, 0.9, 1.0, saturation_s=30.0)
    saturated = severity_score(30.0, 0.9, 1.0, saturation_s=30.0)
    very_long = severity_score(120.0, 0.9, 1.0, saturation_s=30.0)
    assert short < medium < saturated
    assert saturated == very_long  # cap: one long absence cannot dwarf everything


def test_severity_scales_with_confidence_and_weight() -> None:
    assert severity_score(30.0, 0.5, 1.0, 30.0) < severity_score(30.0, 1.0, 1.0, 30.0)
    assert severity_score(30.0, 0.9, 0.4, 30.0) < severity_score(30.0, 0.9, 0.9, 30.0)


def test_severity_bands() -> None:
    assert severity_band(10.0) is Severity.LOW
    assert severity_band(20.0) is Severity.MEDIUM
    assert severity_band(45.0) is Severity.HIGH
    assert severity_band(70.0) is Severity.CRITICAL


def test_incidents_sorted_by_start_time_across_rules() -> None:
    scorer = TemporalScorer()
    events = stream("0000001111111111", EventType.PERSON_ABSENT) + stream(
        "1111111111000000", EventType.PHONE_PRESENT, confidence=0.85
    )
    incidents = scorer.score(events)
    assert [i.rule for i in incidents] == ["phone_present", "person_absent"]
    assert incidents[0].start_t <= incidents[1].start_t
