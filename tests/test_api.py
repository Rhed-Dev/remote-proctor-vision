"""HTTP API: analyze + report endpoints, validation at the boundary."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from remote_proctor_vision.api import create_app
from remote_proctor_vision.config import Settings
from remote_proctor_vision.store import EventStore

PHONE_EVENTS = [
    {"t": float(t), "type": "phone_present", "value": 1.0, "confidence": 0.85}
    for t in range(12)
]


@pytest.fixture
def client(settings: Settings, store: EventStore) -> TestClient:
    return TestClient(create_app(settings=settings, store=store))


def test_healthz(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_analyze_with_events_then_fetch_reports(client: TestClient) -> None:
    response = client.post(
        "/sessions/api-1/analyze",
        json={"candidate_id": "candidate-9", "events": PHONE_EVENTS, "duration_s": 30.0},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == "api-1"
    assert [i["rule"] for i in body["incidents"]] == ["phone_present"]
    assert body["candidate_hash"] != "candidate-9"

    html = client.get("/sessions/api-1/report")
    assert html.status_code == 200
    assert "Phone visible" in html.text

    as_json = client.get("/sessions/api-1/report.json")
    assert as_json.status_code == 200
    assert as_json.json()["session_id"] == "api-1"


def test_report_for_unknown_session_is_404(client: TestClient) -> None:
    assert client.get("/sessions/ghost/report").status_code == 404
    assert client.get("/sessions/ghost/report.json").status_code == 404


def test_analyze_rejects_two_frame_sources(client: TestClient) -> None:
    response = client.post(
        "/sessions/bad-1/analyze",
        json={"candidate_id": "c", "video_path": "/tmp/a.mp4", "frames_dir": "/tmp/frames"},
    )
    assert response.status_code == 422


def test_analyze_rejects_empty_request(client: TestClient) -> None:
    response = client.post("/sessions/bad-2/analyze", json={"candidate_id": "c"})
    assert response.status_code == 422


def test_analyze_rejects_unknown_fields(client: TestClient) -> None:
    response = client.post(
        "/sessions/bad-3/analyze",
        json={"candidate_id": "c", "events": [], "frames": "raw-bytes-please"},
    )
    assert response.status_code == 422


def test_analyze_missing_source_path_is_400(client: TestClient) -> None:
    response = client.post(
        "/sessions/bad-4/analyze",
        json={"candidate_id": "c", "video_path": "/nonexistent/video.mp4"},
    )
    assert response.status_code == 400


def test_analyze_unknown_detector_is_422(client: TestClient, tmp_path: Path) -> None:
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "frame_0000.png"), frame)
    response = client.post(
        "/sessions/bad-5/analyze",
        json={
            "candidate_id": "c",
            "frames_dir": str(tmp_path),
            "detectors": ["does-not-exist"],
        },
    )
    assert response.status_code == 422


def test_session_id_pattern_enforced(client: TestClient) -> None:
    response = client.post(
        "/sessions/bad id!/analyze", json={"candidate_id": "c", "events": []}
    )
    assert response.status_code == 422


def test_analyze_with_frames_dir_and_real_detector(client: TestClient, tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    for index in range(4):
        frame = rng.integers(0, 30, size=(48, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / f"frame_{index:04d}.png"), frame)
    response = client.post(
        "/sessions/vision-1/analyze",
        json={"candidate_id": "c", "frames_dir": str(tmp_path), "detectors": ["haar"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["pipeline"]["total_frames"] == 4
    # nobody in the noise frames -> dense absent events were derived
    assert body["event_counts"].get("person_absent") == 4
