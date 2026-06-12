"""SQLite event store with a privacy-first schema and a TTL retention sweep.

What gets persisted per session:

* the finished :class:`~remote_proctor_vision.models.SessionReport` (JSON),
* the dense frame-event stream (numbers and type labels only), and
* optional blurred thumbnails (only when the privacy toggle is on).

What never gets persisted: raw frames, raw candidate identifiers (only the
salted hash arrives here), IP-to-identity joins. Deleting a session cascades
to its events and thumbnails, and :meth:`EventStore.sweep_expired` deletes
whole sessions past the retention TTL.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .models import EventType, FrameEvent, SessionReport

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id     TEXT PRIMARY KEY,
    candidate_hash TEXT NOT NULL,
    created_at     REAL NOT NULL,
    duration_s     REAL NOT NULL,
    report_json    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    t          REAL NOT NULL,
    type       TEXT NOT NULL,
    value      REAL NOT NULL,
    confidence REAL NOT NULL,
    source     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
CREATE TABLE IF NOT EXISTS thumbnails (
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    t          REAL NOT NULL,
    jpeg       BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_thumbnails_session ON thumbnails(session_id);
"""


class EventStore:
    """All persistence behind one small class; SQLite needs no server."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        if self._path.parent != Path():
            self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA)
            conn.commit()

    @property
    def path(self) -> Path:
        return self._path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def save(
        self,
        report: SessionReport,
        events: list[FrameEvent] | None = None,
        thumbnails: list[tuple[float, bytes]] | None = None,
        created_at: float | None = None,
    ) -> None:
        """Persist (or replace) one analysed session atomically."""
        stamp = time.time() if created_at is None else created_at
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (report.session_id,))
            conn.execute(
                "INSERT INTO sessions (session_id, candidate_hash, created_at, duration_s,"
                " report_json) VALUES (?, ?, ?, ?, ?)",
                (
                    report.session_id,
                    report.candidate_hash,
                    stamp,
                    report.duration_s,
                    report.model_dump_json(),
                ),
            )
            conn.executemany(
                "INSERT INTO events (session_id, t, type, value, confidence, source)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (report.session_id, e.t, e.type.value, e.value, e.confidence, e.source)
                    for e in events or []
                ],
            )
            conn.executemany(
                "INSERT INTO thumbnails (session_id, t, jpeg) VALUES (?, ?, ?)",
                [(report.session_id, t, jpeg) for t, jpeg in thumbnails or []],
            )

    def load_report(self, session_id: str) -> SessionReport | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT report_json FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if row is None:
            return None
        return SessionReport.model_validate_json(row[0])

    def load_events(self, session_id: str) -> list[FrameEvent]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT t, type, value, confidence, source FROM events"
                " WHERE session_id = ? ORDER BY t",
                (session_id,),
            ).fetchall()
        return [
            FrameEvent(
                t=row[0],
                type=EventType(row[1]),
                value=row[2],
                confidence=row[3],
                source=row[4],
            )
            for row in rows
        ]

    def thumbnail_count(self, session_id: str) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM thumbnails WHERE session_id = ?", (session_id,)
            ).fetchone()
        return int(row[0])

    def list_sessions(self) -> list[tuple[str, float]]:
        """``(session_id, created_at)`` pairs, newest first."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT session_id, created_at FROM sessions ORDER BY created_at DESC"
            ).fetchall()
        return [(str(row[0]), float(row[1])) for row in rows]

    def purge(self, session_id: str) -> bool:
        """Delete one session and everything attached to it."""
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            return cursor.rowcount > 0

    def sweep_expired(self, ttl_s: int, now: float | None = None) -> int:
        """Delete sessions older than ``ttl_s`` seconds; returns the count."""
        if ttl_s < 0:
            raise ValueError("ttl_s must be non-negative")
        cutoff = (time.time() if now is None else now) - ttl_s
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute("DELETE FROM sessions WHERE created_at < ?", (cutoff,))
            return cursor.rowcount
