"""Deterministic scripted detector for tests and the offline demo.

A :class:`SyntheticDetector` replays a script of timed detections, keyed by
the timestamp of each processed frame. This gives tests full control over
exactly which detections appear when -- flicker, gaps, bursts -- so the
temporal scorer can be exercised against crafted streams with no model in
the loop.
"""

from __future__ import annotations

from bisect import insort
from pathlib import Path

from pydantic import Field

from ..models import BBox, Detection, StrictModel
from .base import ImageArray


class ScriptedSpanSpec(StrictModel):
    """JSON shape of one scripted span (see ``SyntheticDetector.from_script``)."""

    start_t: float = Field(ge=0.0)
    end_t: float = Field(ge=0.0)
    label: str
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    bbox: BBox | None = None


class ScriptFile(StrictModel):
    """JSON shape of a synthetic detector scenario file."""

    spans: list[ScriptedSpanSpec] = Field(default_factory=list)


class ScriptedSpan:
    """One scripted detection that is active during ``[start_t, end_t)``."""

    __slots__ = ("detection", "end_t", "start_t")

    def __init__(self, start_t: float, end_t: float, detection: Detection) -> None:
        if end_t < start_t:
            raise ValueError("end_t must be >= start_t")
        self.start_t = start_t
        self.end_t = end_t
        self.detection = detection

    def __lt__(self, other: ScriptedSpan) -> bool:
        return self.start_t < other.start_t

    def active_at(self, t: float) -> bool:
        return self.start_t <= t < self.end_t


class SyntheticDetector:
    """Replays scripted detections based on frame timestamps.

    The pipeline calls :meth:`observe_time` before :meth:`process` so the
    detector knows the timestamp of the frame it is looking at; standalone
    use can call :meth:`at` directly.
    """

    def __init__(self, spans: list[ScriptedSpan] | None = None) -> None:
        self._spans: list[ScriptedSpan] = []
        for span in spans or []:
            insort(self._spans, span)
        self._current_t = 0.0

    @property
    def name(self) -> str:
        return "synthetic"

    def add(self, start_t: float, end_t: float, detection: Detection) -> SyntheticDetector:
        insort(self._spans, ScriptedSpan(start_t, end_t, detection))
        return self

    def add_face(
        self, start_t: float, end_t: float, cx: float = 0.5, cy: float = 0.45, size: float = 0.22
    ) -> SyntheticDetector:
        """Convenience: script a face centred at ``(cx, cy)``."""
        bbox = BBox(x=max(0.0, cx - size / 2), y=max(0.0, cy - size / 2), w=size, h=size)
        return self.add(
            start_t,
            end_t,
            Detection(label="face", confidence=0.9, bbox=bbox, source=self.name),
        )

    def add_phone(self, start_t: float, end_t: float) -> SyntheticDetector:
        bbox = BBox(x=0.62, y=0.66, w=0.09, h=0.17)
        return self.add(
            start_t,
            end_t,
            Detection(label="phone", confidence=0.82, bbox=bbox, source=self.name),
        )

    @classmethod
    def from_script(cls, path: str | Path) -> SyntheticDetector:
        """Load a scenario JSON file (``{"spans": [...]}``) into a detector."""
        script = ScriptFile.model_validate_json(Path(path).read_text(encoding="utf-8"))
        detector = cls()
        for spec in script.spans:
            detector.add(
                spec.start_t,
                spec.end_t,
                Detection(
                    label=spec.label,
                    confidence=spec.confidence,
                    bbox=spec.bbox,
                    source=detector.name,
                ),
            )
        return detector

    def observe_time(self, t: float) -> None:
        """Record the timestamp of the frame about to be processed."""
        self._current_t = t

    def at(self, t: float) -> list[Detection]:
        """Return the scripted detections active at time ``t``."""
        return [span.detection for span in self._spans if span.active_at(t)]

    def process(self, frame: ImageArray) -> list[Detection]:
        return self.at(self._current_t)
