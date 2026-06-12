"""Privacy primitives: candidate-id hashing and blurred evidence thumbnails.

Design rules enforced here and honoured by the rest of the codebase:

* Raw frames are never persisted. The only optional visual evidence is a
  heavily blurred, downscaled JPEG thumbnail -- and that toggle is **off**
  by default.
* Candidate identifiers are salted-and-hashed before they touch the event
  store, so a leaked database cannot be joined back to a roster by id.
"""

from __future__ import annotations

import hashlib
from typing import cast

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import Field

from .models import StrictModel

ImageArray = npt.NDArray[np.uint8]


class PrivacyConfig(StrictModel):
    """Knobs for what (little) visual evidence may be retained."""

    store_thumbnails: bool = False
    thumbnail_width: int = Field(default=96, ge=16, le=512)
    blur_sigma: float = Field(default=6.0, gt=0.0)
    jpeg_quality: int = Field(default=70, ge=10, le=95)


def hash_candidate_id(candidate_id: str, salt: str) -> str:
    """Return a salted SHA-256 hex digest of ``candidate_id``.

    The salt is deployment-specific (``RPV_HASH_SALT``); without it the
    digest cannot be reproduced from a candidate roster.
    """
    return hashlib.sha256(f"{salt}|{candidate_id}".encode()).hexdigest()


def blur_thumbnail(image: ImageArray, config: PrivacyConfig | None = None) -> bytes:
    """Downscale ``image`` and Gaussian-blur it into an unidentifiable JPEG.

    The output is intended to show *scene composition* (e.g. "two silhouettes
    were present") without preserving identity.
    """
    cfg = config or PrivacyConfig()
    height, width = image.shape[:2]
    new_w = cfg.thumbnail_width
    new_h = max(1, round(height * new_w / max(width, 1)))
    small = cast("ImageArray", cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA))
    blurred = cast("ImageArray", cv2.GaussianBlur(small, (0, 0), cfg.blur_sigma))
    ok, buffer = cv2.imencode(".jpg", blurred, [int(cv2.IMWRITE_JPEG_QUALITY), cfg.jpeg_quality])
    if not ok:  # pragma: no cover - cv2 only fails here on exotic inputs
        raise RuntimeError("failed to encode thumbnail")
    return bytes(buffer.tobytes())
