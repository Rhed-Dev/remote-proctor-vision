"""Detector protocol and registry.

Every vision backend -- bundled Haar cascades, ONNX models, or the scripted
synthetic detector used in tests -- implements the same two-member protocol.
The pipeline only ever talks to the protocol, so swapping detectors is a
config change, not a code change.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from ..models import Detection

ImageArray = npt.NDArray[np.uint8]

DetectorFactory = Callable[[], "Detector"]


@runtime_checkable
class Detector(Protocol):
    """A vision backend that turns one frame into zero or more detections."""

    @property
    def name(self) -> str:
        """Stable identifier, stamped onto every detection this backend emits."""
        ...

    def process(self, frame: ImageArray) -> list[Detection]:
        """Run the backend on a single BGR frame and return raw detections."""
        ...


class DetectorRegistry:
    """Name -> factory mapping used to build detectors from configuration.

    Factories (not instances) are registered so each pipeline run gets fresh
    detector state -- important for the synthetic detector, which advances an
    internal frame counter.
    """

    def __init__(self) -> None:
        self._factories: dict[str, DetectorFactory] = {}

    def register(self, name: str, factory: DetectorFactory) -> None:
        if name in self._factories:
            raise ValueError(f"detector {name!r} is already registered")
        self._factories[name] = factory

    def create(self, name: str) -> Detector:
        try:
            factory = self._factories[name]
        except KeyError:
            available = ", ".join(sorted(self._factories)) or "<none>"
            raise KeyError(f"unknown detector {name!r}; available: {available}") from None
        return factory()

    def create_many(self, names: Iterable[str]) -> list[Detector]:
        return [self.create(name) for name in names]

    def names(self) -> list[str]:
        return sorted(self._factories)


def default_registry() -> DetectorRegistry:
    """Registry with the built-in detectors.

    ``haar`` is the default real vision path: OpenCV bundles the cascade
    files, so it works offline with zero downloads. ``onnx`` is only
    constructible if weights exist (see ``scripts/download_weights.py``).
    """
    from .haar import HaarFaceDetector
    from .synthetic import SyntheticDetector

    registry = DetectorRegistry()
    registry.register("haar", HaarFaceDetector)
    registry.register("synthetic", SyntheticDetector)

    def _onnx() -> Detector:
        from .onnx import ONNXDetector

        return ONNXDetector.from_default_config()

    registry.register("onnx", _onnx)
    return registry
