"""Frame pipeline: source ingestion, adaptive sampling, detector fan-out.

The pipeline makes two cheap passes over the source. Pass one computes
frame-difference motion scores (downscaled grayscale, no detectors). Pass two
re-reads the source and runs every registered detector only on the sampled
frames, then collapses the raw detections of each sampled frame into a dense
stream of typed :class:`~remote_proctor_vision.models.FrameEvent` objects --
one event per :class:`~remote_proctor_vision.models.EventType` per frame.

Privacy invariant: frames never leave this module. Only events (numbers and
labels) flow onward; the single optional visual artifact is a blurred
thumbnail produced here and only when explicitly enabled.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2

from .detectors.base import Detector, ImageArray
from .models import BBox, Detection, EventType, FrameEvent, PipelineStats
from .privacy import PrivacyConfig, blur_thumbnail
from .sampling import SamplingConfig, compute_motion_scores, select_samples

#: Labels (lowercase) that count toward the face/person tally.
FACE_LABELS = frozenset({"face", "person"})
#: Labels (lowercase) that count as a phone sighting.
PHONE_LABELS = frozenset({"phone", "cell phone", "mobile phone"})
#: Confidence attached to a "nobody visible" observation. Absence has no
#: detector score, so this encodes how much one empty frame should count;
#: temporal smoothing does the rest.
ABSENT_CONFIDENCE = 0.8
#: A face whose centre is further than this from the horizontal midline is
#: treated as looking off-screen.
GAZE_MAX_CENTER_OFFSET = 0.28
#: A face box narrower than this *pixel-space* width/height ratio suggests a
#: turned (profile) head. Frontal faces sit around 0.75-0.85; the normalised
#: box is rescaled by the frame's aspect ratio before comparing so the
#: heuristic behaves identically on 4:3 and 16:9 sources.
GAZE_MIN_ASPECT = 0.62
#: Aspect assumed when the caller does not supply one (4:3 webcam).
DEFAULT_FRAME_ASPECT = 4.0 / 3.0

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp"})
_FALLBACK_VIDEO_FPS = 30.0
_IMAGE_DIR_DEFAULT_FPS = 1.0


@dataclass(frozen=True)
class PipelineResult:
    """Everything one pipeline run produces."""

    events: list[FrameEvent]
    stats: PipelineStats
    fps: float
    duration_s: float
    thumbnails: list[tuple[float, bytes]]


def iter_frames(source: Path) -> Iterator[ImageArray]:
    """Yield BGR frames from a video file or a directory of images."""
    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"no image frames found in directory {source}")
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"unreadable image frame: {path}")
            yield cast("ImageArray", image)
        return
    if not source.exists():
        raise FileNotFoundError(f"frame source does not exist: {source}")
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {source}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield cast("ImageArray", frame)
    finally:
        capture.release()


def source_fps(source: Path, fps_hint: float | None = None) -> float:
    """Frame rate of ``source``; ``fps_hint`` wins, image dirs default to 1 fps."""
    if fps_hint is not None:
        if fps_hint <= 0:
            raise ValueError("fps_hint must be positive")
        return fps_hint
    if source.is_dir():
        return _IMAGE_DIR_DEFAULT_FPS
    capture = cv2.VideoCapture(str(source))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS)) if capture.isOpened() else 0.0
    finally:
        capture.release()
    return fps if fps > 0 else _FALLBACK_VIDEO_FPS


def _largest_face_box(faces: Sequence[Detection]) -> tuple[BBox, float] | None:
    best: tuple[BBox, float] | None = None
    for det in faces:
        if det.bbox is None:
            continue
        if best is None or det.bbox.area > best[0].area:
            best = (det.bbox, det.confidence)
    return best


def derive_frame_events(
    detections: Sequence[Detection],
    t: float,
    frame_aspect: float = DEFAULT_FRAME_ASPECT,
) -> list[FrameEvent]:
    """Collapse one frame's raw detections into the four typed events.

    ``face_count`` is the *maximum per-source* count so running two detectors
    that both see the same person does not double-count them. The output is
    dense: all four event types are emitted for every sampled frame, which is
    what makes windowed active-ratios in the temporal scorer meaningful.
    """
    faces: list[Detection] = []
    faces_per_source: dict[str | None, int] = {}
    phone_confidence = 0.0
    for det in detections:
        label = det.label.lower()
        if label in FACE_LABELS:
            faces.append(det)
            faces_per_source[det.source] = faces_per_source.get(det.source, 0) + 1
        elif label in PHONE_LABELS:
            phone_confidence = max(phone_confidence, det.confidence)

    face_count = max(faces_per_source.values(), default=0)
    face_confidence = max((det.confidence for det in faces), default=0.0)

    gaze_off = False
    gaze_confidence = 0.0
    largest = _largest_face_box(faces)
    if largest is not None:
        bbox, confidence = largest
        offset = abs(bbox.center_x - 0.5)
        pixel_aspect = bbox.aspect * frame_aspect
        if offset > GAZE_MAX_CENTER_OFFSET or pixel_aspect < GAZE_MIN_ASPECT:
            gaze_off = True
            gaze_confidence = confidence

    absent = face_count == 0
    return [
        FrameEvent(
            t=t,
            type=EventType.FACE_COUNT,
            value=float(face_count),
            confidence=face_confidence,
        ),
        FrameEvent(
            t=t,
            type=EventType.PERSON_ABSENT,
            value=1.0 if absent else 0.0,
            confidence=ABSENT_CONFIDENCE if absent else 0.0,
        ),
        FrameEvent(
            t=t,
            type=EventType.PHONE_PRESENT,
            value=1.0 if phone_confidence > 0.0 else 0.0,
            confidence=phone_confidence,
        ),
        FrameEvent(
            t=t,
            type=EventType.GAZE_OFFSCREEN,
            value=1.0 if gaze_off else 0.0,
            confidence=gaze_confidence,
        ),
    ]


def run_pipeline(
    source: Path,
    detectors: Sequence[Detector],
    sampling: SamplingConfig | None = None,
    privacy: PrivacyConfig | None = None,
    fps_hint: float | None = None,
) -> PipelineResult:
    """Run the full two-pass pipeline over ``source``."""
    sampling_cfg = sampling or SamplingConfig()
    privacy_cfg = privacy or PrivacyConfig()
    fps = source_fps(source, fps_hint)
    scores = compute_motion_scores(iter_frames(source))
    if not scores:
        raise ValueError(f"no frames decoded from {source}")
    sampled = set(select_samples(scores, fps, sampling_cfg))

    events: list[FrameEvent] = []
    thumbnails: list[tuple[float, bytes]] = []
    for index, frame in enumerate(iter_frames(source)):
        if index not in sampled:
            continue
        t = index / fps
        height, width = frame.shape[:2]
        frame_aspect = width / height if height else DEFAULT_FRAME_ASPECT
        detections: list[Detection] = []
        for detector in detectors:
            observe = getattr(detector, "observe_time", None)
            if callable(observe):
                observe(t)
            detections.extend(detector.process(frame))
        events.extend(derive_frame_events(detections, t, frame_aspect))
        if privacy_cfg.store_thumbnails and detections:
            thumbnails.append((t, blur_thumbnail(frame, privacy_cfg)))

    return PipelineResult(
        events=events,
        stats=PipelineStats(total_frames=len(scores), sampled_frames=len(sampled)),
        fps=fps,
        duration_s=len(scores) / fps,
        thumbnails=thumbnails,
    )
