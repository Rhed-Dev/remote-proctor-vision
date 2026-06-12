"""Generic ONNX object detector (YOLO-style output) with class mapping.

This is the accuracy upgrade path over the bundled Haar cascade. It is
deliberately optional:

* ``onnxruntime`` lives in the ``[vision]`` extra, never in the core deps.
* Weights are fetched by ``scripts/download_weights.py`` and are never
  committed nor required by tests -- the test suite and the demo run on the
  Haar and synthetic detectors exclusively.

The decoder expects the common YOLOv8 export layout ``(1, 4 + num_classes,
num_candidates)`` with xywh boxes in input-pixel space, but the class-name
mapping is configurable so other single-output detection models work too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import numpy.typing as npt

from ..config import Settings
from ..models import BBox, Detection
from .base import ImageArray

# COCO classes relevant to proctoring, by YOLO class index.
DEFAULT_CLASS_MAP: dict[int, str] = {
    0: "person",
    63: "laptop",
    65: "remote",
    67: "phone",  # COCO "cell phone"
    73: "book",
}


class ONNXDetector:
    """Object detection via an ONNX Runtime session."""

    def __init__(
        self,
        model_path: str | Path,
        class_map: dict[int, str] | None = None,
        confidence_threshold: float = 0.35,
        nms_iou_threshold: float = 0.45,
        input_size: int = 640,
    ) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"ONNX weights not found at {path}. Run scripts/download_weights.py first, "
                "or use the default 'haar' detector which needs no downloads."
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(
                "onnxruntime is not installed. Install the optional extra: "
                'uv pip install -e ".[vision]"'
            ) from exc
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._class_map = DEFAULT_CLASS_MAP if class_map is None else class_map
        self._confidence_threshold = confidence_threshold
        self._nms_iou_threshold = nms_iou_threshold
        self._input_size = input_size

    @classmethod
    def from_default_config(cls) -> ONNXDetector:
        return cls(model_path=Settings.from_env().onnx_model_path)

    @property
    def name(self) -> str:
        return "onnx"

    def process(self, frame: ImageArray) -> list[Detection]:
        height, width = frame.shape[:2]
        if height == 0 or width == 0:
            return []
        tensor, scale, pad_x, pad_y = self._letterbox(frame)
        outputs: list[Any] = self._session.run(None, {self._input_name: tensor})
        raw = np.asarray(outputs[0], dtype=np.float32)
        return self._decode(raw, width, height, scale, pad_x, pad_y)

    def _letterbox(
        self, frame: ImageArray
    ) -> tuple[npt.NDArray[np.float32], float, float, float]:
        """Resize with preserved aspect ratio onto a square gray canvas."""
        size = self._input_size
        height, width = frame.shape[:2]
        scale = min(size / width, size / height)
        new_w, new_h = round(width * scale), round(height * scale)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = cast(
            "npt.NDArray[np.float32]", np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
        )
        return tensor, scale, float(pad_x), float(pad_y)

    def _decode(
        self,
        raw: npt.NDArray[np.float32],
        width: int,
        height: int,
        scale: float,
        pad_x: float,
        pad_y: float,
    ) -> list[Detection]:
        # (1, 4 + C, N) -> (N, 4 + C)
        preds = raw[0].T
        scores = preds[:, 4:]
        class_ids = np.argmax(scores, axis=1)
        confidences = scores[np.arange(len(class_ids)), class_ids]
        keep = confidences >= self._confidence_threshold
        if not bool(np.any(keep)):
            return []
        boxes_xywh = preds[keep, :4]
        class_ids = class_ids[keep]
        confidences = confidences[keep]

        # xywh (centre) in letterboxed pixels -> xyxy in original pixels.
        cx, cy, bw, bh = (boxes_xywh[:, i] for i in range(4))
        x1 = (cx - bw / 2 - pad_x) / scale
        y1 = (cy - bh / 2 - pad_y) / scale
        rects = [
            [float(x1[i]), float(y1[i]), float(bw[i] / scale), float(bh[i] / scale)]
            for i in range(len(class_ids))
        ]
        picked = cv2.dnn.NMSBoxes(
            rects,
            confidences.astype(float).tolist(),
            self._confidence_threshold,
            self._nms_iou_threshold,
        )
        indices = np.asarray(picked).flatten() if len(picked) > 0 else np.array([], dtype=int)

        detections: list[Detection] = []
        for i in indices:
            label = self._class_map.get(int(class_ids[i]))
            if label is None:
                continue
            rx, ry, rw, rh = rects[i]
            bbox = BBox(
                x=float(np.clip(rx / width, 0.0, 1.0)),
                y=float(np.clip(ry / height, 0.0, 1.0)),
                w=float(np.clip(rw / width, 1e-6, 1.0)),
                h=float(np.clip(rh / height, 1e-6, 1.0)),
            )
            detections.append(
                Detection(
                    label=label,
                    confidence=float(confidences[i]),
                    bbox=bbox,
                    source=self.name,
                )
            )
        return detections
