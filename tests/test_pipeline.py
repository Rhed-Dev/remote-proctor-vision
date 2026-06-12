"""Frame pipeline: event derivation, gaze heuristic, end-to-end on an image dir."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from remote_proctor_vision.detectors import SyntheticDetector
from remote_proctor_vision.models import BBox, Detection, EventType
from remote_proctor_vision.pipeline import (
    derive_frame_events,
    iter_frames,
    run_pipeline,
    source_fps,
)
from remote_proctor_vision.privacy import PrivacyConfig


def _face(x: float = 0.4, w: float = 0.2, h: float = 0.3, source: str = "haar") -> Detection:
    return Detection(
        label="face", confidence=0.9, bbox=BBox(x=x, y=0.3, w=w, h=h), source=source
    )


def _events_by_type(detections: list[Detection]) -> dict[EventType, float]:
    return {e.type: e.value for e in derive_frame_events(detections, t=1.0)}


def test_every_sampled_frame_emits_all_four_event_types() -> None:
    values = _events_by_type([])
    assert set(values) == {
        EventType.FACE_COUNT,
        EventType.PERSON_ABSENT,
        EventType.PHONE_PRESENT,
        EventType.GAZE_OFFSCREEN,
    }


def test_face_count_is_max_per_source_not_a_sum() -> None:
    # Two detectors both seeing the same person must not count as two people.
    detections = [_face(source="haar"), _face(source="onnx")]
    assert _events_by_type(detections)[EventType.FACE_COUNT] == 1.0
    two_same_source = [_face(x=0.2), _face(x=0.6)]
    assert _events_by_type(two_same_source)[EventType.FACE_COUNT] == 2.0


def test_person_absent_when_no_faces() -> None:
    values = _events_by_type([])
    assert values[EventType.PERSON_ABSENT] == 1.0
    assert _events_by_type([_face()])[EventType.PERSON_ABSENT] == 0.0


def test_phone_label_variants_flag_phone_present() -> None:
    phone = Detection(label="cell phone", confidence=0.7, source="onnx")
    assert _events_by_type([_face(), phone])[EventType.PHONE_PRESENT] == 1.0
    assert _events_by_type([_face()])[EventType.PHONE_PRESENT] == 0.0


def test_gaze_flagged_when_face_far_off_centre() -> None:
    offset_face = _face(x=0.02, w=0.2)  # centre_x = 0.12 -> offset 0.38
    assert _events_by_type([offset_face])[EventType.GAZE_OFFSCREEN] == 1.0


def test_gaze_flagged_when_face_aspect_suggests_turned_head() -> None:
    narrow_face = _face(x=0.4, w=0.12, h=0.30)  # aspect 0.4 < 0.62
    assert _events_by_type([narrow_face])[EventType.GAZE_OFFSCREEN] == 1.0


def test_gaze_not_flagged_for_centred_frontal_face() -> None:
    assert _events_by_type([_face(x=0.4, w=0.2, h=0.3)])[EventType.GAZE_OFFSCREEN] == 0.0


@pytest.fixture
def frame_dir(tmp_path: Path) -> Path:
    rng = np.random.default_rng(7)
    for index in range(12):
        frame = rng.integers(0, 40, size=(72, 128, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / f"frame_{index:04d}.png"), frame)
    return tmp_path


def test_run_pipeline_on_image_dir_with_synthetic_detector(frame_dir: Path) -> None:
    detector = SyntheticDetector().add_face(0.0, 6.0)
    result = run_pipeline(frame_dir, [detector], fps_hint=1.0)
    assert result.fps == 1.0
    assert result.duration_s == 12.0
    assert result.stats.total_frames == 12
    assert result.stats.sampled_frames == 12  # 1 fps source at 1 fps baseline
    absent = {e.t: e.value for e in result.events if e.type == EventType.PERSON_ABSENT}
    assert absent[0.0] == 0.0 and absent[5.0] == 0.0  # scripted face present
    assert absent[6.0] == 1.0 and absent[11.0] == 1.0  # face gone


def test_thumbnails_disabled_by_default(frame_dir: Path) -> None:
    detector = SyntheticDetector().add_face(0.0, 12.0)
    result = run_pipeline(frame_dir, [detector], fps_hint=1.0)
    assert result.thumbnails == []


def test_thumbnails_only_with_explicit_opt_in(frame_dir: Path) -> None:
    detector = SyntheticDetector().add_face(0.0, 12.0)
    privacy = PrivacyConfig(store_thumbnails=True)
    result = run_pipeline(frame_dir, [detector], privacy=privacy, fps_hint=1.0)
    assert len(result.thumbnails) == 12
    assert all(jpeg.startswith(b"\xff\xd8") for _, jpeg in result.thumbnails)


def test_source_fps_hint_overrides_and_validates(tmp_path: Path) -> None:
    assert source_fps(tmp_path, fps_hint=4.0) == 4.0
    assert source_fps(tmp_path) == 1.0  # image dirs default to 1 fps
    with pytest.raises(ValueError, match="fps_hint"):
        source_fps(tmp_path, fps_hint=0.0)


def test_iter_frames_rejects_missing_and_empty_sources(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(iter_frames(tmp_path / "nope.mp4"))
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no image frames"):
        list(iter_frames(empty))
