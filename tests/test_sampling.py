"""Adaptive sampling: baseline cadence, burst triggering, threshold maths."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from remote_proctor_vision.sampling import (
    SamplingConfig,
    burst_threshold,
    compute_motion_scores,
    select_samples,
)

CFG = SamplingConfig(
    base_interval_s=1.0, burst_interval_s=0.25, burst_hold_s=2.0, burst_threshold_floor=1.5
)


def test_first_frame_always_sampled() -> None:
    assert select_samples([0.0, 0.0, 0.0], fps=1.0, config=CFG, threshold=5.0)[0] == 0


def test_baseline_cadence_without_motion() -> None:
    scores = [0.0] * 100  # 10 seconds at 10 fps, dead still
    samples = select_samples(scores, fps=10.0, config=CFG, threshold=5.0)
    assert samples == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]


def test_burst_sampling_around_motion_spike() -> None:
    scores = [0.0] * 100
    scores[50] = 25.0  # spike at t=5.0s
    samples = select_samples(scores, fps=10.0, config=CFG, threshold=5.0)
    burst_window = [i for i in samples if 50 <= i <= 70]
    # burst cadence is 0.25s for 2s: many more samples than the baseline 1/s
    assert len(burst_window) >= 7
    baseline_window = [i for i in samples if 0 <= i < 50]
    assert len(baseline_window) == 5  # 0,10,20,30,40


def test_burst_hold_expires_back_to_baseline() -> None:
    scores = [0.0] * 150
    scores[50] = 25.0
    samples = select_samples(scores, fps=10.0, config=CFG, threshold=5.0)
    tail = [i for i in samples if i > 80]  # well past spike + 2s hold
    gaps = np.diff(tail)
    assert all(gap >= 10 for gap in gaps)  # back to 1 fps


def test_adaptive_threshold_uses_floor_when_still() -> None:
    assert burst_threshold([0.0] * 50, CFG) == pytest.approx(1.5)


def test_adaptive_threshold_rises_with_motion() -> None:
    scores = [0.5] * 95 + [30.0] * 5
    assert burst_threshold(scores, CFG) > 1.5


def test_invalid_fps_rejected() -> None:
    with pytest.raises(ValueError, match="fps"):
        select_samples([0.0], fps=0.0, config=CFG)


def test_burst_interval_cannot_exceed_base() -> None:
    with pytest.raises(ValidationError):
        SamplingConfig(base_interval_s=0.5, burst_interval_s=1.0)


def test_motion_scores_detect_frame_change() -> None:
    black = np.zeros((90, 160, 3), dtype=np.uint8)
    white = np.full((90, 160, 3), 255, dtype=np.uint8)
    scores = compute_motion_scores([black, black, white])
    assert scores[0] == 0.0
    assert scores[1] == pytest.approx(0.0)
    assert scores[2] > 200.0
