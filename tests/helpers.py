"""Builders for crafted event streams used across the scoring tests."""

from __future__ import annotations

from remote_proctor_vision.models import EventType, FrameEvent


def stream(
    pattern: str,
    event_type: EventType,
    *,
    dt: float = 1.0,
    t0: float = 0.0,
    confidence: float = 0.9,
    on_value: float = 1.0,
    off_value: float = 0.0,
) -> list[FrameEvent]:
    """Turn ``"110110..."`` into a dense event stream, one sample per ``dt``."""
    events: list[FrameEvent] = []
    for index, char in enumerate(pattern):
        active = char == "1"
        events.append(
            FrameEvent(
                t=t0 + index * dt,
                type=event_type,
                value=on_value if active else off_value,
                confidence=confidence if active else 0.0,
            )
        )
    return events
