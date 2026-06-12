"""Adaptive frame sampling driven by frame-difference motion scores.

Running every detector on every frame of a webcam recording is wasteful: most
exam footage is a person sitting still. The sampler keeps a low baseline rate
(default 1 fps) and switches to burst sampling around motion spikes -- the
moments when someone walks in, a phone appears, or the candidate leaves --
which is exactly where detection evidence lives.

The burst trigger is adaptive: a frame's motion score must exceed
``mean + burst_sigma * std`` of the whole recording (with a floor so silent,
noise-free videos do not burst on tiny fluctuations).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import cast

import cv2
import numpy as np
from pydantic import Field, model_validator

from .detectors.base import ImageArray
from .models import StrictModel


class SamplingConfig(StrictModel):
    """Knobs for the adaptive sampler."""

    base_interval_s: float = Field(default=1.0, gt=0.0)
    burst_interval_s: float = Field(default=0.25, gt=0.0)
    burst_hold_s: float = Field(default=2.0, ge=0.0)
    burst_sigma: float = Field(default=3.0, ge=0.0)
    burst_threshold_floor: float = Field(default=1.5, ge=0.0)

    @model_validator(mode="after")
    def _check_intervals(self) -> SamplingConfig:
        if self.burst_interval_s > self.base_interval_s:
            raise ValueError("burst_interval_s must not exceed base_interval_s")
        return self


def compute_motion_scores(
    frames: Iterable[ImageArray], downscale_width: int = 160
) -> list[float]:
    """Mean absolute grayscale difference between consecutive frames.

    Frames are downscaled first so the motion pass is cheap even on long
    videos; the first frame always scores ``0.0``.
    """
    scores: list[float] = []
    previous: ImageArray | None = None
    for frame in frames:
        gray = cast(
            "ImageArray",
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame,
        )
        height, width = gray.shape[:2]
        if width > downscale_width:
            new_height = max(1, round(height * downscale_width / width))
            gray = cast(
                "ImageArray",
                cv2.resize(gray, (downscale_width, new_height), interpolation=cv2.INTER_AREA),
            )
        if previous is None or previous.shape != gray.shape:
            scores.append(0.0)
        else:
            scores.append(float(cv2.absdiff(previous, gray).mean()))
        previous = gray
    return scores


def burst_threshold(scores: Sequence[float], config: SamplingConfig) -> float:
    """Adaptive spike cutoff: ``max(floor, mean + sigma * std)`` of the scores."""
    if not scores:
        return config.burst_threshold_floor
    array = np.asarray(scores, dtype=np.float64)
    adaptive = float(array.mean() + config.burst_sigma * array.std())
    return max(config.burst_threshold_floor, adaptive)


def select_samples(
    scores: Sequence[float],
    fps: float,
    config: SamplingConfig | None = None,
    threshold: float | None = None,
) -> list[int]:
    """Choose which frame indices to run detectors on.

    Baseline cadence is one frame every ``base_interval_s``; any frame whose
    motion score reaches the burst threshold switches the sampler to
    ``burst_interval_s`` for the next ``burst_hold_s`` seconds, so the frames
    surrounding a spike are densely covered.
    """
    cfg = config or SamplingConfig()
    if fps <= 0:
        raise ValueError("fps must be positive")
    cutoff = burst_threshold(scores, cfg) if threshold is None else threshold
    selected: list[int] = []
    last_sample_t = -math.inf
    burst_until = -math.inf
    for index, score in enumerate(scores):
        t = index / fps
        if score >= cutoff:
            burst_until = max(burst_until, t + cfg.burst_hold_s)
        interval = cfg.burst_interval_s if t <= burst_until else cfg.base_interval_s
        if t - last_sample_t + 1e-9 >= interval:
            selected.append(index)
            last_sample_t = t
    return selected
