"""Command-line interface: analyse sessions, serve the API, sweep retention.

Installed as ``rpv`` (see ``[project.scripts]``); also runnable as
``python -m remote_proctor_vision.cli``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analytics import SessionLog
from .config import Settings
from .detectors.base import Detector, default_registry
from .detectors.synthetic import SyntheticDetector
from .models import SessionReport
from .report import render_html, render_json
from .service import analyze_session
from .store import EventStore
from .timefmt import format_mmss


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rpv",
        description="Privacy-conscious anomaly detection for remote assessments.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Analyse a session and write its report.")
    analyze.add_argument("--session-id", required=True)
    analyze.add_argument("--candidate-id", required=True)
    src = analyze.add_mutually_exclusive_group()
    src.add_argument("--video", type=Path, help="Video file to analyse.")
    src.add_argument("--frames-dir", type=Path, help="Directory of image frames.")
    analyze.add_argument("--fps", type=float, default=None, help="Override source frame rate.")
    analyze.add_argument(
        "--detectors",
        default="haar",
        help="Comma-separated detector names (default: haar).",
    )
    analyze.add_argument(
        "--synthetic-script",
        type=Path,
        default=None,
        help="Scenario JSON for the synthetic detector.",
    )
    analyze.add_argument("--session-log", type=Path, default=None, help="Session log JSON.")
    analyze.add_argument("--db", type=Path, default=None, help="Override the SQLite path.")
    analyze.add_argument("--out", type=Path, default=None, help="Write the HTML report here.")
    analyze.add_argument("--json-out", type=Path, default=None, help="Write the JSON report here.")

    serve = sub.add_parser("serve", help="Run the HTTP API with uvicorn.")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)

    sweep = sub.add_parser("sweep", help="Delete sessions older than the retention TTL.")
    sweep.add_argument("--db", type=Path, default=None)

    sub.add_parser("detectors", help="List registered detector names.")
    return parser


def _build_detectors(names: str, synthetic_script: Path | None) -> list[Detector]:
    registry = default_registry()
    detectors: list[Detector] = []
    for name in [part.strip() for part in names.split(",") if part.strip()]:
        if name == "synthetic" and synthetic_script is not None:
            detectors.append(SyntheticDetector.from_script(synthetic_script))
        else:
            detectors.append(registry.create(name))
    return detectors


def _print_summary(report: SessionReport) -> None:
    print(f"session   {report.session_id}")
    print(f"candidate {report.candidate_hash[:16]}... (salted hash)")
    print(f"duration  {format_mmss(report.duration_s)}")
    print(f"incidents {len(report.incidents)}")
    for incident in report.incidents:
        window = f"{format_mmss(incident.start_t)}-{format_mmss(incident.end_t)}"
        print(
            f"  [{incident.severity.value.upper():8s}] {window}  "
            f"{incident.rule:18s} score={incident.severity_score:<5} {incident.summary}"
        )


def _cmd_analyze(args: argparse.Namespace, settings: Settings) -> int:
    if args.video is None and args.frames_dir is None and args.session_log is None:
        print("error: provide --video, --frames-dir, or --session-log", file=sys.stderr)
        return 2
    source: Path | None = args.video if args.video is not None else args.frames_dir
    session_log = None
    if args.session_log is not None:
        session_log = SessionLog.model_validate_json(
            args.session_log.read_text(encoding="utf-8")
        )
    store = EventStore(args.db if args.db is not None else settings.db_path)
    detectors = _build_detectors(args.detectors, args.synthetic_script) if source else []
    report = analyze_session(
        session_id=args.session_id,
        candidate_id=args.candidate_id,
        settings=settings,
        store=store,
        source=source,
        fps_hint=args.fps,
        detectors=detectors,
        session_log=session_log,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(render_html(report), encoding="utf-8")
        print(f"wrote {args.out}")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(render_json(report) + "\n", encoding="utf-8")
        print(f"wrote {args.json_out}")
    _print_summary(report)
    return 0


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from .api import create_app

    host = args.host if args.host is not None else settings.host
    port = args.port if args.port is not None else settings.port
    uvicorn.run(create_app(settings), host=host, port=port)
    return 0


def _cmd_sweep(args: argparse.Namespace, settings: Settings) -> int:
    store = EventStore(args.db if args.db is not None else settings.db_path)
    deleted = store.sweep_expired(settings.retention_ttl_s)
    print(f"swept {deleted} expired session(s) (ttl={settings.retention_ttl_s}s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.command == "analyze":
        return _cmd_analyze(args, settings)
    if args.command == "serve":
        return _cmd_serve(args, settings)
    if args.command == "sweep":
        return _cmd_sweep(args, settings)
    if args.command == "detectors":
        print("\n".join(default_registry().names()))
        return 0
    return 2  # pragma: no cover - argparse enforces the command set


if __name__ == "__main__":
    raise SystemExit(main())
