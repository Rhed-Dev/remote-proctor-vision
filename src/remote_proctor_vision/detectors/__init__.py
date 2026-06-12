"""Pluggable vision detectors behind a single protocol."""

from .base import Detector, DetectorRegistry, default_registry
from .haar import HaarFaceDetector
from .synthetic import ScriptedSpan, SyntheticDetector

__all__ = [
    "Detector",
    "DetectorRegistry",
    "HaarFaceDetector",
    "ScriptedSpan",
    "SyntheticDetector",
    "default_registry",
]
