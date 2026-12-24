from __future__ import annotations

from datetime import UTC, datetime


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def report_timestamp() -> str:
    """The name of a report written now."""
    return datetime.now(UTC).strftime("%Y-%m-%d-%H%M%S")
