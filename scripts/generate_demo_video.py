"""Render the synthetic demo exam recording with OpenCV.

Draws a cartoon webcam scene (a candidate "face", a second face that appears
mid-exam, a phone) and writes two artifacts:

* ``artifacts/demo/demo_session.avi`` -- MJPG video the real pipeline ingests
  (the Haar detector runs over every sampled frame for real), and
* ``artifacts/demo/scenario.json``    -- the matching synthetic detector
  script, so the demo report is deterministic regardless of how the cascade
  reacts to cartoon faces.

Everything is procedural: no downloads, no assets, fully offline.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 480, 270
FPS = 10
DURATION_S = 48

# Normalised face boxes; the scenario JSON mirrors these exactly.
PRIMARY_BOX = (0.34, 0.30, 0.18, 0.28)
PRIMARY_LEFT_BOX = (0.04, 0.30, 0.16, 0.28)
SECOND_BOX = (0.66, 0.32, 0.17, 0.27)
PHONE_BOX = (0.45, 0.66, 0.10, 0.18)

GAZE_LEFT = (6.0, 10.0)  # candidate looks away (face shifts hard left)
ABSENT = (14.0, 21.0)  # candidate leaves the frame
SECOND_FACE = (26.0, 36.0)  # a second person appears
PHONE = (39.0, 43.0)  # a phone is held up

SKIN = (134, 168, 220)  # BGR
SKIN_2 = (120, 150, 205)


def _draw_face(frame: np.ndarray, box: tuple[float, float, float, float], color) -> None:
    x, y, w, h = box
    cx, cy = int((x + w / 2) * WIDTH), int((y + h / 2) * HEIGHT)
    ax, ay = int(w * WIDTH / 2), int(h * HEIGHT / 2)
    cv2.ellipse(frame, (cx, cy), (ax, ay), 0, 0, 360, color, -1)
    eye_dy, eye_dx = int(ay * 0.25), int(ax * 0.42)
    for ex in (cx - eye_dx, cx + eye_dx):
        cv2.circle(frame, (ex, cy - eye_dy), max(2, ax // 7), (40, 40, 40), -1)
    cv2.ellipse(
        frame, (cx, cy + int(ay * 0.45)), (ax // 3, ay // 8), 0, 0, 180, (60, 60, 90), 2
    )


def _draw_phone(frame: np.ndarray, box: tuple[float, float, float, float]) -> None:
    x, y, w, h = box
    x0, y0 = int(x * WIDTH), int(y * HEIGHT)
    x1, y1 = int((x + w) * WIDTH), int((y + h) * HEIGHT)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (30, 30, 30), -1)
    cv2.rectangle(frame, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), (240, 200, 120), -1)


def _background() -> np.ndarray:
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for row in range(HEIGHT):  # soft vertical gradient: a dim room
        shade = 36 + int(26 * row / HEIGHT)
        frame[row, :] = (shade, shade - 6, shade - 10)
    # desk edge
    cv2.rectangle(frame, (0, int(HEIGHT * 0.88)), (WIDTH, HEIGHT), (50, 42, 38), -1)
    return frame


def _bob(box: tuple[float, float, float, float], t: float) -> tuple[float, float, float, float]:
    """Small sinusoidal head bob so the video has a live motion baseline."""
    x, y, w, h = box
    return (x + 0.006 * math.sin(t * 1.7), y + 0.008 * math.sin(t * 1.1 + 1.3), w, h)


def render_frame(t: float) -> np.ndarray:
    frame = _background()
    if not (ABSENT[0] <= t < ABSENT[1]):
        box = PRIMARY_LEFT_BOX if GAZE_LEFT[0] <= t < GAZE_LEFT[1] else PRIMARY_BOX
        _draw_face(frame, _bob(box, t), SKIN)
    if SECOND_FACE[0] <= t < SECOND_FACE[1]:
        _draw_face(frame, _bob(SECOND_BOX, t + 4.0), SKIN_2)
    if PHONE[0] <= t < PHONE[1]:
        _draw_phone(frame, PHONE_BOX)
    return frame


def _span(start: float, end: float, label: str, conf: float, box) -> dict[str, object]:
    x, y, w, h = box
    return {
        "start_t": start,
        "end_t": end,
        "label": label,
        "confidence": conf,
        "bbox": {"x": x, "y": y, "w": w, "h": h},
    }


def build_scenario() -> dict[str, object]:
    """The synthetic detector script mirroring exactly what gets drawn."""
    spans = [
        _span(0.0, GAZE_LEFT[0], "face", 0.92, PRIMARY_BOX),
        _span(*GAZE_LEFT, "face", 0.9, PRIMARY_LEFT_BOX),
        _span(GAZE_LEFT[1], ABSENT[0], "face", 0.92, PRIMARY_BOX),
        _span(ABSENT[1], float(DURATION_S), "face", 0.92, PRIMARY_BOX),
        _span(*SECOND_FACE, "face", 0.9, SECOND_BOX),
        _span(*PHONE, "phone", 0.88, PHONE_BOX),
    ]
    return {"spans": spans}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/demo"))
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    video_path = out_dir / "demo_session.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT)
    )
    if not writer.isOpened():
        raise RuntimeError("could not open MJPG video writer")
    try:
        for index in range(DURATION_S * FPS):
            writer.write(render_frame(index / FPS))
    finally:
        writer.release()

    scenario_path = out_dir / "scenario.json"
    scenario_path.write_text(json.dumps(build_scenario(), indent=2) + "\n", encoding="utf-8")

    print(f"wrote {video_path} ({DURATION_S}s @ {FPS}fps, {WIDTH}x{HEIGHT})")
    print(f"wrote {scenario_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
