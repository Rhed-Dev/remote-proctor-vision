"""Run the full pipeline on the generated demo video and write the sample report.

This is the second half of ``make demo``. It ingests the synthetic exam
recording with the *real* pipeline -- adaptive sampling, the Haar face
detector working on actual pixels, the scripted synthetic detector, temporal
scoring, session analytics from a bundled session log -- then writes the
committed sample report (``examples/demo_report.html`` / ``.json``), which is
genuine pipeline output, not a mock-up.
"""

from __future__ import annotations

import sys
from pathlib import Path

from remote_proctor_vision.analytics import SessionLog
from remote_proctor_vision.config import Settings
from remote_proctor_vision.detectors import HaarFaceDetector, SyntheticDetector
from remote_proctor_vision.report import render_html, render_json
from remote_proctor_vision.service import analyze_session
from remote_proctor_vision.store import EventStore
from remote_proctor_vision.timefmt import format_mmss

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    demo_dir = ROOT / "artifacts" / "demo"
    video = demo_dir / "demo_session.avi"
    scenario = demo_dir / "scenario.json"
    if not video.exists() or not scenario.exists():
        print("run scripts/generate_demo_video.py first (or just `make demo`)", file=sys.stderr)
        return 2

    settings = Settings(db_path=str(demo_dir / "proctor.sqlite"), hash_salt="demo-salt")
    store = EventStore(settings.db_path)
    session_log = SessionLog.model_validate_json(
        (ROOT / "examples" / "demo_session_log.json").read_text(encoding="utf-8")
    )

    report = analyze_session(
        session_id="demo-001",
        candidate_id="demo-candidate-001",
        settings=settings,
        store=store,
        source=video,
        detectors=[HaarFaceDetector(), SyntheticDetector.from_script(scenario)],
        session_log=session_log,
    )

    examples = ROOT / "examples"
    (examples / "demo_report.html").write_text(render_html(report), encoding="utf-8")
    (examples / "demo_report.json").write_text(render_json(report) + "\n", encoding="utf-8")

    print(f"analysed {video.name}: duration {format_mmss(report.duration_s)}")
    if report.pipeline is not None:
        print(
            f"sampled {report.pipeline.sampled_frames}/{report.pipeline.total_frames} frames "
            "(adaptive: 1 fps baseline + motion bursts)"
        )
    print(f"incidents: {len(report.incidents)}")
    for incident in report.incidents:
        window = f"{format_mmss(incident.start_t)}-{format_mmss(incident.end_t)}"
        print(
            f"  [{incident.severity.value.upper():8s}] {window}  "
            f"({incident.source})  {incident.summary}"
        )
    print(f"wrote {examples / 'demo_report.html'}")
    print(f"wrote {examples / 'demo_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
