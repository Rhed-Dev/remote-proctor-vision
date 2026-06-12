"""Runtime settings, sourced from environment variables with safe defaults.

Every variable is documented in ``.env.example``. Nothing here reaches out to
the network or requires services to be running.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from .models import StrictModel

_TRUTHY = {"1", "true", "yes", "on"}


class Settings(StrictModel):
    """Process-wide configuration."""

    db_path: str = "artifacts/proctor.sqlite"
    hash_salt: str = "dev-only-salt-change-me"
    retention_ttl_s: int = 604_800  # 7 days
    store_thumbnails: bool = False
    onnx_model_path: str = "weights/yolov8n.onnx"
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``env`` (defaults to ``os.environ``)."""
        source: Mapping[str, str] = os.environ if env is None else env
        defaults = cls()
        return cls(
            db_path=source.get("RPV_DB_PATH", defaults.db_path),
            hash_salt=source.get("RPV_HASH_SALT", defaults.hash_salt),
            retention_ttl_s=int(source.get("RPV_RETENTION_TTL_S", str(defaults.retention_ttl_s))),
            store_thumbnails=source.get("RPV_STORE_THUMBNAILS", "0").strip().lower() in _TRUTHY,
            onnx_model_path=source.get("RPV_ONNX_MODEL_PATH", defaults.onnx_model_path),
            host=source.get("RPV_HOST", defaults.host),
            port=int(source.get("RPV_PORT", str(defaults.port))),
        )
