# Remote Proctor Vision

**Privacy-conscious anomaly detection for remote assessments: pluggable vision detectors, session analytics, incident timelines.**

Remote proctoring tools have two classic failure modes: they drown reviewers in false positives (a face detector blinks for one frame and an "alert" fires), and they hoard invasive data (raw webcam footage of someone's bedroom, kept forever). Remote Proctor Vision is a reference implementation that attacks both. Noisy per-frame detections are smoothed into stable incidents by a windowed hysteresis scorer, fused with non-vision session signals (impossible travel, concurrent logins, device swaps) onto a single reviewable timeline — while storing **no raw frames at all**, hashing candidate identities before they touch disk, and sweeping everything past a retention TTL.

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-vision%20pipeline-5C3EE8?logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2%20strict-E92063?logo=pydantic&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-event%20store-003B57?logo=sqlite&logoColor=white)
![CI](https://img.shields.io/badge/CI-ruff%20%7C%20mypy%20%7C%20pytest-2ea44f)
![License](https://img.shields.io/badge/license-MIT-blue)

## Features

- **Adaptive frame pipeline** — Ingests a video file or frame sequence and samples at a 1 fps baseline, switching to 4 Hz burst sampling around motion spikes detected via frame-difference scores (threshold is adaptive: `mean + 3σ` of the recording's own motion). Sampled frames fan out to every registered detector and collapse into typed, timestamped events: `face_count`, `phone_present`, `person_absent`, and `gaze_offscreen_heuristic` (from face-box position and pixel aspect).
- **Pluggable detector protocol** — Every vision backend implements the same two-member `Detector` protocol. `HaarFaceDetector` is the default because OpenCV bundles the cascade file — the *real* vision path works offline with zero downloads. `ONNXDetector` is the documented accuracy upgrade (YOLOv8-style models, optional `[vision]` extra, weights via `scripts/download_weights.py`), and `SyntheticDetector` replays scripted detections for tests and the demo.
- **Temporal scoring with hysteresis** (the centerpiece) — Sliding windows convert flickering detections into stable incidents like *"second person visible 00:26–00:36"*: an incident opens only when the active ratio in the window clears an entry bar, closes only when it falls below a much lower exit bar, and re-activations inside a per-rule cooldown merge into the previous incident instead of spamming the timeline. Severity = duration × confidence × rule weight. The false-positive math is worked out [below](#1-hysteresis-is-the-difference-between-a-demo-and-a-usable-proctor).
- **Session analytics** — A parallel, non-vision signal path over a login/heartbeat log schema: impossible travel (haversine distance between geolocated IPs vs elapsed time, behind a `GeoProvider` protocol with a bundled deterministic fixture), concurrent sessions from different devices, and mid-exam device-fingerprint changes. All three land on the *same* incident timeline as the vision rules.
- **Privacy by design** — No raw frames are ever persisted; the only optional visual evidence is a heavily blurred, downscaled thumbnail and that toggle is **off by default**. Candidate ids are salted-and-hashed before storage, and a TTL sweep deletes whole sessions past retention. Details in the [privacy section](#privacy-by-design).
- **Reports + API** — A standalone HTML incident report (severity-coloured timeline bands per rule, incident cards with evidence metadata, session-analytics panel) plus JSON, served by FastAPI or written by the CLI. `make demo` renders a synthetic exam video with OpenCV, runs the full real pipeline on it, and writes the committed sample report — [examples/demo_report.html](examples/demo_report.html) is genuine pipeline output.

## Architecture

```mermaid
flowchart LR
    subgraph ingest [Frame pipeline]
        V[video file /<br/>frame sequence] --> MS[motion scoring<br/>frame diffs]
        MS --> AS[adaptive sampler<br/>1 fps + bursts]
    end
    subgraph det [Detector plugins]
        H[HaarFaceDetector<br/>default, offline]
        O[ONNXDetector<br/>optional extra]
        S[SyntheticDetector<br/>tests + demo]
    end
    AS --> det
    det --> EV[typed frame events<br/>face_count / phone / absent / gaze]
    EV --> TS[temporal scorer<br/>windows + hysteresis + cooldown]
    SL[session log<br/>logins, IPs, devices] --> SA[session analytics<br/>travel / concurrency / device swaps]
    GEO[GeoProvider<br/>fixture or real GeoIP] --> SA
    TS --> TL[incident timeline]
    SA --> TL
    TL --> ST[(SQLite event store<br/>hashed ids, TTL sweep)]
    ST --> R[HTML + JSON reports]
    ST --> API[FastAPI]
```

## Tech stack

| Technology | Role | Why |
|---|---|---|
| Python 3.12 | language | modern typing (`StrEnum`, PEP 695-era syntax) under strict mypy |
| opencv-python-headless | decoding, motion scores, Haar cascade, demo rendering | one wheel covers the whole vision path offline; headless keeps servers GUI-free |
| NumPy | frame buffers, score maths | the lingua franca between OpenCV and the detectors |
| Pydantic v2 | every model crossing a boundary, `extra="forbid"` | malformed payloads fail loudly at the edge, not deep in the pipeline |
| FastAPI | HTTP surface | typed request/response models for free from the same pydantic schemas |
| SQLite | event store | embedded, transactional, cascading deletes make the TTL sweep trivial |
| Jinja2 | HTML incident reports | a single self-contained file with zero external assets |
| onnxruntime *(optional)* | `ONNXDetector` inference | the accuracy upgrade path, isolated in a `[vision]` extra |
| uv + ruff + mypy + pytest | toolchain | fast installs, lint/strict-types/tests as the three CI gates |

## Quickstart

```bash
git clone https://github.com/Rhed-Dev/remote-proctor-vision.git
cd remote-proctor-vision

make install   # uv venv --python 3.12 + editable install with dev extras
make demo      # render synthetic exam video + run the FULL pipeline on it (offline)
make test      # pytest (80 tests, no network, no models, no services)
make lint      # ruff check .
make type      # mypy src (strict)
make run       # serve the API at 127.0.0.1:8000
```

`make demo` writes `examples/demo_report.html` / `.json` — open the HTML in a browser to see the severity-coloured timeline. The demo needs **no network and no model downloads**: the video is drawn procedurally with OpenCV, the Haar detector runs over it for real, and the scripted synthetic detector supplies deterministic detections.

Optional ONNX upgrade path:

```bash
uv pip install -e ".[vision]"                 # onnxruntime
uv pip install ultralytics                    # one-time, for the export
.venv/bin/python scripts/download_weights.py  # fetch + export yolov8n.onnx
RPV_ONNX_MODEL_PATH=weights/yolov8n.onnx .venv/bin/rpv analyze \
  --session-id s1 --candidate-id c1 --video exam.mp4 --detectors haar,onnx --out report.html
```

## Configuration

All variables are optional and documented in [`.env.example`](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `RPV_HASH_SALT` | `dev-only-salt-change-me` | deployment-specific salt for candidate-id hashing |
| `RPV_DB_PATH` | `artifacts/proctor.sqlite` | SQLite event store location |
| `RPV_RETENTION_TTL_S` | `604800` (7 days) | sessions older than this are deleted by the sweep |
| `RPV_STORE_THUMBNAILS` | `false` | opt-in blurred evidence thumbnails |
| `RPV_ONNX_MODEL_PATH` | `weights/yolov8n.onnx` | weights for the optional `onnx` detector |
| `RPV_HOST` / `RPV_PORT` | `127.0.0.1` / `8000` | bind address for `rpv serve` |

## API & CLI reference

| Endpoint | Description |
|---|---|
| `POST /sessions/{id}/analyze` | analyse a session: server-local `video_path`/`frames_dir`, pre-extracted `events`, and/or a `session_log` |
| `GET /sessions/{id}/report` | standalone HTML incident report |
| `GET /sessions/{id}/report.json` | the same report as JSON |
| `GET /healthz` | liveness probe |

| CLI | Description |
|---|---|
| `rpv analyze --session-id … --candidate-id … --video …` | run the pipeline, write HTML/JSON reports |
| `rpv serve` | run the API with uvicorn |
| `rpv sweep` | delete sessions past the retention TTL |
| `rpv detectors` | list registered detector names |

```bash
curl -s localhost:8000/sessions/exam-42/analyze -X POST -H 'content-type: application/json' \
  -d '{"candidate_id": "cand-1", "video_path": "/data/exam-42.mp4", "detectors": ["haar"]}'
```

## Implementation highlights

### 1. Hysteresis is the difference between a demo and a usable proctor

A single-frame detector threshold is a false-positive machine. Suppose the phone detector misfires on 5% of frames. At one alert per positive frame, a reviewer sees a bogus alert every 20 sampled frames — a 60-minute exam at 1 fps produces ~180 of them. The scorer instead watches an 8-sample sliding window and only opens an incident when ≥60% of the window is active (`enter_ratio=0.6`, so ≥5 of 8 samples):

```python
ratio = sum(1 for s in window if s.active) / len(window)
if open_draft is None:
    if len(window) >= rule.min_samples and ratio >= rule.enter_ratio:
        actives = [s for s in window if s.active]
        open_draft = _Draft(start_t=actives[0].t, ...)
```

With independent 5% per-frame false positives, the binomial tail `P[X ≥ 5], X ~ B(8, 0.05)` is **1.5 × 10⁻⁵** — about one false incident per 65,000 windows instead of one per 20 frames. Even at a sloppy 10% per-frame rate it is 4.3 × 10⁻⁴. The asymmetric exit bar (`exit_ratio=0.25`) is the other half: a detector with 70% recall during a *real* incident keeps the window above the open bar 81% of the time, but the chance of it dropping to the close bar (≤2 of 8) is just 1.1% — so real incidents do not shatter into confetti. Per-rule cooldowns then merge any re-activation within 10s into the previous incident, and `min_duration_s` discards the blips that survive everything else. Every one of these behaviours is pinned by a crafted-stream unit test in [`tests/test_scoring.py`](tests/test_scoring.py).

### 2. Severity that resists both panic and complacency

```python
duration_factor = _DURATION_FLOOR + (1.0 - _DURATION_FLOOR) * min(
    1.0, max(0.0, duration_s) / saturation_s
)
return round(100.0 * weight * confidence * duration_factor, 1)
```

Severity is `weight × confidence × duration_factor`, mapped to LOW/MEDIUM/HIGH/CRITICAL bands. Two deliberate choices: the duration factor has a **floor of 0.4**, because hysteresis already guarantees a minimum duration — an incident that cleared the entry bar deserves real weight immediately; and it **saturates** at `saturation_s`, because a 10-minute bathroom absence should not drown out a 30-second phone call. Rule weights encode that a second person (1.0) matters more than an off-screen glance (0.4).

### 3. A two-member protocol keeps detectors honest

```python
@runtime_checkable
class Detector(Protocol):
    @property
    def name(self) -> str: ...
    def process(self, frame: ImageArray) -> list[Detection]: ...
```

The pipeline only ever talks to this protocol, so backends are config, not code. The default is the bundled Haar cascade — modest accuracy, but the whole *real* path (decode → sample → detect → score → report) runs offline with zero downloads, which is what CI exercises. `ONNXDetector` slots in for accuracy (generic YOLO-style decoding with a configurable class map; `onnxruntime` lives in the `[vision]` extra and weights are fetched by a documented script, never committed). Because each detector stamps its `source`, the event deriver counts faces as the **max per source**, not the sum — running Haar and ONNX together must not turn one candidate into two people.

### 4. Vision and account signals on one timeline

A camera can't see a second login from another continent. Session analytics runs the non-vision checks over the same `Incident` model, so impossible travel lands next to "second person visible" in the same report:

```python
distance_km = haversine_km(origin, target)
elapsed_h = max((current.t - previous.t).total_seconds(), 1.0) / 3600.0
speed_kmh = distance_km / elapsed_h
if speed_kmh <= self._max_speed_kmh:
    continue
```

GeoIP sits behind a `GeoProvider` protocol; the repo bundles a deterministic fixture table keyed by RFC 5737 documentation IPs so tests and the demo never touch a network, and a MaxMind-backed provider is a drop-in. The concurrency check deliberately requires *different devices or IPs* before flagging overlapping tokens — a browser refresh that re-logs-in from the same fingerprint is a reconnect, not a second seat.

### 5. Privacy is an architecture, not a checkbox

The expensive decision is at the pipeline boundary: frames die inside `run_pipeline`. Only typed events (numbers, labels, timestamps) flow onward, so nothing downstream — store, API, reports — *can* leak footage. Identity is hashed at the same boundary:

```python
def hash_candidate_id(candidate_id: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}|{candidate_id}".encode()).hexdigest()
```

A test asserts the raw id never appears in the database file's bytes. The honest cost accounting: blurred thumbnails (off by default) trade evidence quality for dignity; hashing means a leaked DB can't be joined to a roster, but also means support workflows need the salt-holding service to resolve a hash; and the TTL sweep (`rpv sweep`, cascading deletes) means evidence has a shelf life by design. Those trade-offs are the point — they're cheap here and nearly impossible to retrofit.

### 6. Every external dependency has a deterministic stand-in

Vision models, GeoIP, even time-of-creation in the store are pluggable: `SyntheticDetector` replays scripted spans, `StaticGeoProvider` reads a bundled CSV, `EventStore.save(..., created_at=…)` lets retention tests time-travel. That's why the full suite — sampling bursts, hysteresis edge cases, impossible travel, retention sweeps, API round-trips — runs in about a second with no network, no services, and no weights. The demo applies the same philosophy in reverse: instead of mocking the pipeline, it *renders a real video* and runs the real pipeline over it, so the committed sample report is actual output.

## Project structure

```
remote-proctor-vision/
├── src/remote_proctor_vision/
│   ├── detectors/        # Detector protocol, registry, haar / onnx / synthetic
│   ├── templates/        # Jinja2 incident report
│   ├── data/             # bundled GeoIP fixture (RFC 5737 IPs)
│   ├── sampling.py       # motion scores + adaptive burst sampler
│   ├── pipeline.py       # two-pass ingest, event derivation, gaze heuristic
│   ├── scoring.py        # windows, hysteresis, cooldown, severity
│   ├── analytics.py      # impossible travel, concurrency, device changes
│   ├── geo.py            # GeoProvider protocol + haversine + fixture provider
│   ├── privacy.py        # id hashing, blurred thumbnails (opt-in)
│   ├── store.py          # SQLite event store + TTL sweep
│   ├── report.py         # HTML/JSON rendering
│   ├── service.py        # the one orchestration entrypoint
│   ├── api.py            # FastAPI surface
│   └── cli.py            # rpv analyze / serve / sweep / detectors
├── tests/                # 80 offline tests
├── scripts/              # demo video generator, demo runner, weights fetcher
├── examples/             # session-log fixture + committed demo report (real output)
└── .github/workflows/    # ruff + mypy + pytest on every push
```

## Testing

`make test` runs 80 tests in roughly a second, fully offline. What they pin down:

- **Sampling** — baseline cadence, burst triggering and hold expiry on synthetic motion profiles, the adaptive threshold floor.
- **Temporal scoring** — flicker-in opens one incident, sparse noise opens none, hysteresis survives gaps, short blips are discarded, cooldown merges vs splits, end-of-stream closure, severity monotonicity and saturation — all against hand-crafted event streams.
- **Analytics** — haversine sanity (Singapore→New York ≈ 15,340 km), impossible vs plausible travel, same-metro IP wobble ignored, concurrency requires distinct devices, device-change detection.
- **Privacy & store** — salted hashing, raw id absent from raw DB bytes, blur destroys detail, thumbnails strictly opt-in, retention sweep with cascading deletes.
- **API & reports** — strict-schema rejection of unknown fields, both report formats, timeline band geometry.

The philosophy: anything nondeterministic or networked sits behind a protocol with a deterministic fake, and tests exercise the same code paths production uses — no mocking of internals.

## Roadmap

- Calibrated detector confidences (Haar exposes none; Platt-scale ONNX scores per class)
- A real gaze model (the current heuristic is position/aspect only — honest, but coarse)
- MaxMind `GeoProvider` implementation and CIDR-aware lookups
- Live/streaming mode (the scorer is already incremental; ingestion is not)
- AuthN/AuthZ and per-tenant salts on the API
- Region-of-interest blurring (blur faces only, keep desk context) as a middle privacy tier

## License

[MIT](LICENSE) © 2026 John Rhed Atienza
