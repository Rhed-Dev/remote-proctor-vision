"""Face detection via OpenCV's bundled Haar cascades.

This is the default detector because it requires nothing beyond the
``opencv-python-headless`` wheel already in the dependency tree: the cascade
XML ships inside the wheel, so the *real* vision path works offline with zero
model downloads. Accuracy is modest by modern standards -- the ONNX detector
is the documented upgrade path -- but the rest of the system (sampling,
temporal scoring, reporting) is identical either way.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import cv2.data

from ..models import BBox, Detection
from .base import ImageArray


class HaarFaceDetector:
    """Frontal-face detector backed by ``haarcascade_frontalface_default``."""

    def __init__(
        self,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size_frac: float = 0.05,
    ) -> None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():  # pragma: no cover - bundled file is always present
            raise RuntimeError(f"failed to load Haar cascade from {cascade_path}")
        self._scale_factor = scale_factor
        self._min_neighbors = min_neighbors
        self._min_size_frac = min_size_frac

    @property
    def name(self) -> str:
        return "haar"

    def process(self, frame: ImageArray) -> list[Detection]:
        height, width = frame.shape[:2]
        if height == 0 or width == 0:
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        min_side = max(8, int(min(width, height) * self._min_size_frac))
        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self._scale_factor,
            minNeighbors=self._min_neighbors,
            minSize=(min_side, min_side),
        )
        detections: list[Detection] = []
        for x, y, w, h in faces:
            detections.append(
                Detection(
                    label="face",
                    # Haar cascades expose no calibrated score; use a fixed
                    # mid-high confidence and let temporal smoothing do the
                    # de-noising it would need to do anyway.
                    confidence=0.75,
                    bbox=BBox(
                        x=float(x) / width,
                        y=float(y) / height,
                        w=max(1.0, float(w)) / width,
                        h=max(1.0, float(h)) / height,
                    ),
                    source=self.name,
                )
            )
        return detections
