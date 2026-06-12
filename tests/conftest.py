"""Shared fixtures. Everything runs offline: no network, no services, no models."""

from __future__ import annotations

import pytest

from remote_proctor_vision.config import Settings
from remote_proctor_vision.store import EventStore


@pytest.fixture
def settings(tmp_path) -> Settings:  # type: ignore[no-untyped-def]
    return Settings(db_path=str(tmp_path / "test.sqlite"), hash_salt="test-salt")


@pytest.fixture
def store(settings: Settings) -> EventStore:
    return EventStore(settings.db_path)
