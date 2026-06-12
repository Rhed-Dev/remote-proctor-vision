"""Fetch and export YOLOv8n ONNX weights for the optional ``onnx`` detector.

The weights are **never** committed and **never** required: tests and
``make demo`` run entirely on the bundled Haar cascade and the synthetic
detector. This script exists for people who want the accuracy upgrade path.

Usage:
    uv pip install ultralytics          # one-time, pulls torch
    .venv/bin/python scripts/download_weights.py [--output weights/yolov8n.onnx]

``ultralytics`` downloads the official ``yolov8n.pt`` checkpoint and exports
it to ONNX; the result is moved to ``--output`` (the path the detector reads
via ``RPV_ONNX_MODEL_PATH``).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics checkpoint name.")
    parser.add_argument(
        "--output", type=Path, default=Path("weights/yolov8n.onnx"), help="Where to put the ONNX."
    )
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "ultralytics is not installed. This is intentional: model export is an\n"
            "explicit opt-in, not a project dependency. To fetch weights:\n\n"
            "    uv pip install ultralytics\n"
            "    .venv/bin/python scripts/download_weights.py\n",
            file=sys.stderr,
        )
        return 1

    print(f"downloading + exporting {args.model} -> ONNX (this can take a minute)...")
    exported = Path(YOLO(args.model).export(format="onnx", imgsz=640))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), args.output)
    print(f"wrote {args.output}")
    print(f'enable it with: RPV_ONNX_MODEL_PATH={args.output} and detector name "onnx"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
