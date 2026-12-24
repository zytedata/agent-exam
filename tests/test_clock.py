from __future__ import annotations

import pytest

from agent_exam.clock import epoch_seconds


@pytest.mark.parametrize(
    ("timestamp", "seconds"),
    [
        ("1970-01-01T00:01:00Z", 60.0),
        ("1970-01-01T00:01:00.500Z", 60.5),
        ("1970-01-01T01:01:00+01:00", 60.0),
        ("yesterday", None),
        (60, None),
        (None, None),
    ],
)
def test_epoch_seconds(timestamp, seconds):
    assert epoch_seconds(timestamp) == seconds
