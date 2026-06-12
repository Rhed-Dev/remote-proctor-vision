"""FastAPI surface: analyse sessions and fetch incident reports.

The analyze endpoint accepts either a server-local frame source (video file
or image directory), pre-extracted frame events (how integrations and tests
inject data without moving video around), and/or a session log for the
non-vision checks. Reports come back as standalone HTML or JSON.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi import Path as PathParam
from fastapi.responses import HTMLResponse
from pydantic import Field, model_validator

from . import __version__
from .analytics import SessionLog
from .config import Settings
from .detectors.base import DetectorRegistry, default_registry
from .geo import GeoProvider, StaticGeoProvider
from .models import FrameEvent, SessionReport, StrictModel
from .report import render_html
from .service import analyze_session
from .store import EventStore

_SESSION_ID = PathParam(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")


class AnalyzeRequest(StrictModel):
    """Request body for ``POST /sessions/{session_id}/analyze``."""

    candidate_id: str = Field(min_length=1, max_length=128)
    video_path: str | None = Field(default=None, description="Server-local video file.")
    frames_dir: str | None = Field(default=None, description="Server-local image directory.")
    fps_hint: float | None = Field(default=None, gt=0.0)
    detectors: list[str] = Field(default_factory=lambda: ["haar"])
    events: list[FrameEvent] | None = Field(
        default=None, description="Pre-extracted frame events (alternative to a frame source)."
    )
    session_log: SessionLog | None = None
    duration_s: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _check_inputs(self) -> AnalyzeRequest:
        if self.video_path and self.frames_dir:
            raise ValueError("provide at most one of video_path or frames_dir")
        has_source = bool(self.video_path or self.frames_dir)
        if not has_source and self.events is None and self.session_log is None:
            raise ValueError("provide a frame source, pre-extracted events, or a session_log")
        return self


def create_app(
    settings: Settings | None = None,
    store: EventStore | None = None,
    registry: DetectorRegistry | None = None,
    geo: GeoProvider | None = None,
) -> FastAPI:
    """Build the application with injectable settings/store/registry/geo."""
    cfg = settings or Settings.from_env()
    event_store = store or EventStore(cfg.db_path)
    detector_registry = registry or default_registry()
    geo_provider = geo or StaticGeoProvider.bundled()

    app = FastAPI(
        title="Remote Proctor Vision",
        version=__version__,
        description="Privacy-conscious anomaly detection for remote assessments.",
    )

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/sessions/{session_id}/analyze", response_model=SessionReport)
    def analyze(request: AnalyzeRequest, session_id: str = _SESSION_ID) -> SessionReport:
        source: Path | None = None
        if request.video_path:
            source = Path(request.video_path)
        elif request.frames_dir:
            source = Path(request.frames_dir)
        if source is not None and not source.exists():
            raise HTTPException(status_code=400, detail=f"frame source not found: {source}")
        try:
            detectors = (
                detector_registry.create_many(request.detectors) if source is not None else []
            )
        except KeyError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return analyze_session(
            session_id=session_id,
            candidate_id=request.candidate_id,
            settings=cfg,
            store=event_store,
            source=source,
            fps_hint=request.fps_hint,
            detectors=detectors,
            events=request.events,
            session_log=request.session_log,
            geo=geo_provider,
            duration_s=request.duration_s,
        )

    @app.get("/sessions/{session_id}/report", response_class=HTMLResponse)
    def report_html(session_id: str = _SESSION_ID) -> HTMLResponse:
        report = event_store.load_report(session_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"unknown session: {session_id}")
        return HTMLResponse(render_html(report))

    @app.get("/sessions/{session_id}/report.json", response_model=SessionReport)
    def report_json(session_id: str = _SESSION_ID) -> SessionReport:
        report = event_store.load_report(session_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"unknown session: {session_id}")
        return report

    return app
