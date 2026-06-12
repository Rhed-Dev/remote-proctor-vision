"""Detector protocol, registry behaviour, and the deterministic synthetic detector."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from remote_proctor_vision.detectors import (
    Detector,
    HaarFaceDetector,
    SyntheticDetector,
    default_registry,
)
from remote_proctor_vision.models import Detection


def test_default_registry_lists_builtin_detectors() -> None:
    assert default_registry().names() == ["haar", "onnx", "synthetic"]


def test_registry_creates_protocol_compliant_detectors() -> None:
    registry = default_registry()
    for name in ("haar", "synthetic"):
        detector = registry.create(name)
        assert isinstance(detector, Detector)
        assert detector.name == name


def test_registry_unknown_name_lists_available() -> None:
    with pytest.raises(KeyError, match="haar"):
        default_registry().create("yolo11-ultra")


def test_registry_rejects_duplicate_registration() -> None:
    registry = default_registry()
    with pytest.raises(ValueError, match="already registered"):
        registry.register("haar", HaarFaceDetector)


def test_haar_detector_finds_nothing_on_flat_frame() -> None:
    frame = np.full((240, 320, 3), 96, dtype=np.uint8)
    assert HaarFaceDetector().process(frame) == []


def test_synthetic_detector_spans_are_half_open() -> None:
    detector = SyntheticDetector().add_face(2.0, 5.0)
    assert detector.at(1.9) == []
    assert len(detector.at(2.0)) == 1
    assert len(detector.at(4.99)) == 1
    assert detector.at(5.0) == []


def test_synthetic_detector_process_uses_observed_time() -> None:
    detector = SyntheticDetector().add_phone(10.0, 12.0)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    detector.observe_time(11.0)
    assert [d.label for d in detector.process(frame)] == ["phone"]
    detector.observe_time(13.0)
    assert detector.process(frame) == []


def test_synthetic_detector_loads_scenario_file(tmp_path: Path) -> None:
    scenario = {
        "spans": [
            {
                "start_t": 0.0,
                "end_t": 4.0,
                "label": "face",
                "confidence": 0.91,
                "bbox": {"x": 0.3, "y": 0.3, "w": 0.2, "h": 0.3},
            },
            {"start_t": 2.0, "end_t": 3.0, "label": "phone", "confidence": 0.8},
        ]
    }
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario), encoding="utf-8")
    detector = SyntheticDetector.from_script(path)
    labels_at_2_5 = sorted(d.label for d in detector.at(2.5))
    assert labels_at_2_5 == ["face", "phone"]
    assert [d.label for d in detector.at(3.5)] == ["face"]


def test_detection_model_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Detection(label="face", confidence=0.5, raw_frame=b"...")  # type: ignore[call-arg]
