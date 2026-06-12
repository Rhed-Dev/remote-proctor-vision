"""Privacy primitives and the SQLite store: hashing, blurring, TTL retention."""

from __future__ import annotations

from datetime import UTC, datetime

import cv2
import numpy as np

from remote_proctor_vision.models import (
    AnalyticsSummary,
    EventType,
    FrameEvent,
    SessionReport,
)
from remote_proctor_vision.privacy import PrivacyConfig, blur_thumbnail, hash_candidate_id
from remote_proctor_vision.store import EventStore


def _report(session_id: str = "sess-1") -> SessionReport:
    return SessionReport(
        session_id=session_id,
        candidate_hash=hash_candidate_id("candidate-42", "salt"),
        generated_at=datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
        duration_s=60.0,
        analytics=AnalyticsSummary(),
    )


def test_hash_is_deterministic_and_salted() -> None:
    a = hash_candidate_id("alice@example.com", "salt-1")
    b = hash_candidate_id("alice@example.com", "salt-1")
    c = hash_candidate_id("alice@example.com", "salt-2")
    assert a == b
    assert a != c
    assert "alice" not in a
    assert len(a) == 64  # sha-256 hex


def test_blur_thumbnail_is_small_unsharp_jpeg() -> None:
    rng = np.random.default_rng(3)
    image = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    jpeg = blur_thumbnail(image, PrivacyConfig(thumbnail_width=96))
    assert jpeg.startswith(b"\xff\xd8")  # JPEG magic
    decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[1] == 96  # downscaled
    # blurring destroys high-frequency detail: variance collapses
    assert float(decoded.var()) < float(image.var()) * 0.5


def test_store_roundtrips_report_and_events(store: EventStore) -> None:
    report = _report()
    events = [
        FrameEvent(t=0.0, type=EventType.FACE_COUNT, value=1.0, confidence=0.9),
        FrameEvent(t=1.0, type=EventType.PHONE_PRESENT, value=1.0, confidence=0.8),
    ]
    store.save(report, events=events, thumbnails=[(0.0, b"\xff\xd8fake")])
    loaded = store.load_report("sess-1")
    assert loaded is not None
    assert loaded.model_dump() == report.model_dump()
    assert store.load_events("sess-1") == events
    assert store.thumbnail_count("sess-1") == 1
    assert store.load_report("missing") is None


def test_save_replaces_existing_session(store: EventStore) -> None:
    store.save(_report(), events=[
        FrameEvent(t=0.0, type=EventType.FACE_COUNT, value=1.0, confidence=0.9)
    ])
    store.save(_report())  # re-analysis: same id, no events
    assert store.load_events("sess-1") == []
    assert len(store.list_sessions()) == 1


def test_retention_sweep_deletes_only_expired_sessions(store: EventStore) -> None:
    now = 1_750_000_000.0
    week = 7 * 24 * 3600
    store.save(_report("old"), events=[
        FrameEvent(t=0.0, type=EventType.FACE_COUNT, value=1.0, confidence=0.9)
    ], created_at=now - week - 10)
    store.save(_report("fresh"), created_at=now - 60)
    deleted = store.sweep_expired(ttl_s=week, now=now)
    assert deleted == 1
    assert store.load_report("old") is None
    assert store.load_events("old") == []  # cascade wiped the children too
    assert store.load_report("fresh") is not None


def test_purge_removes_single_session(store: EventStore) -> None:
    store.save(_report())
    assert store.purge("sess-1") is True
    assert store.purge("sess-1") is False
    assert store.load_report("sess-1") is None
