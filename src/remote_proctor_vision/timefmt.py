"""Tiny time-formatting helpers shared by scoring, analytics, and reports."""

from __future__ import annotations


def format_mmss(seconds: float) -> str:
    """Render ``seconds`` from session start as ``MM:SS`` (e.g. ``01:07``)."""
    total = max(0, round(seconds))
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"
