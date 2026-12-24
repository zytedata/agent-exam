from __future__ import annotations

from datetime import UTC, datetime


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def report_timestamp() -> str:
    """The name of a report written now."""
    return datetime.now(UTC).strftime("%Y-%m-%d-%H%M%S")


def epoch_seconds(timestamp: object) -> float | None:
    """The time that *timestamp*, in ISO 8601, stands for; None if it is
    something else."""
    if not isinstance(timestamp, str):
        return None
    try:
        return datetime.fromisoformat(timestamp).timestamp()
    except ValueError:
        return None
