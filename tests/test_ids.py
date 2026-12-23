from __future__ import annotations

import pytest

from agent_exam.errors import UsageError
from agent_exam.ids import list_run_ids, resolve_run_id


def _runs(tmp_path, *names, recorded=True):
    for name in names:
        (tmp_path / name).mkdir()
        if recorded:
            (tmp_path / name / "run.json").write_text("{}")


def test_runs_of_one_minute_sort_by_their_number(tmp_path):
    base = "run-2026-04-23-1500"
    ids = [base, *(f"{base}-{n}" for n in range(2, 12)), "run-2026-04-23-1501"]
    _runs(tmp_path, *reversed(ids))
    assert list_run_ids(tmp_path) == ids
    assert resolve_run_id(tmp_path, "prev") == f"{base}-11"


def test_aliases_pass_over_a_run_without_run_json(tmp_path):
    _runs(tmp_path, "run-2026-04-23-1500", "run-2026-04-23-1502")
    _runs(tmp_path, "run-2026-04-23-1501", "run-2026-04-23-1503", recorded=False)
    assert resolve_run_id(tmp_path, "latest") == "run-2026-04-23-1502"
    assert resolve_run_id(tmp_path, "prev") == "run-2026-04-23-1500"
    # By its id it is still found, for the command to say what is wrong.
    assert resolve_run_id(tmp_path, "run-2026-04-23-1503") == "run-2026-04-23-1503"


def test_aliases_need_enough_runs(tmp_path):
    _runs(tmp_path, "run-2026-04-23-1500", recorded=False)
    with pytest.raises(UsageError, match="no runs found"):
        resolve_run_id(tmp_path, "latest")
    _runs(tmp_path, "run-2026-04-23-1501")
    with pytest.raises(UsageError, match="no previous run"):
        resolve_run_id(tmp_path, "prev")
