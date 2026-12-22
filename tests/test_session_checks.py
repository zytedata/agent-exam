"""Tests for the staged-skill description check."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING

from agent_exam.providers.claude_code.provider import ClaudeCodeProvider
from agent_exam.providers.claude_code.session_checks import (
    skill_descriptions_in_session,
)

if TYPE_CHECKING:
    from pathlib import Path


def _transcript(tmp_path: Path, listing: str) -> Path:
    p = tmp_path / "transcript.jsonl"
    p.write_text(
        json.dumps(
            {
                "type": "attachment",
                "attachment": {"type": "skill_listing", "content": listing},
            }
        )
        + "\n"
    )
    return p


def test_ok_when_every_staged_skill_is_described(tmp_path):
    transcript = _transcript(
        tmp_path,
        "- alpha: Does alpha.\n- beta: Does beta.\n- builtin: Does builtin things.",
    )
    result = skill_descriptions_in_session(transcript, ["alpha", "beta"])
    assert result.status == "OK"


def test_warns_about_the_skills_listed_without_one(tmp_path):
    transcript = _transcript(
        tmp_path, "- alpha: Does alpha.\n- beta\n- builtin: Does builtin."
    )
    result = skill_descriptions_in_session(transcript, ["alpha", "beta"])
    assert result.status == "WARN"
    assert "1 skill (beta)" in result.hint


def test_unstaged_skills_are_reported_separately(tmp_path):
    result = skill_descriptions_in_session(
        _transcript(tmp_path, "- builtin: Does builtin things."), ["alpha"]
    )
    assert result.status == "WARN"
    assert "did not list alpha at all" in result.hint


def test_skipped_without_a_listing(tmp_path):
    assert (
        skill_descriptions_in_session(_transcript(tmp_path, ""), ["alpha"]).status
        == "WARN"
    )
    assert skill_descriptions_in_session(None, ["alpha"]).status == "WARN"
    transcript = tmp_path / "other.jsonl"
    transcript.write_text('{"type": "user"}\n')
    assert skill_descriptions_in_session(transcript, ["alpha"]).status == "WARN"


def test_skills_the_run_left_out_are_not_missed(tmp_path):
    for name in ("alpha", "beta"):
        (tmp_path / "skills" / name).mkdir(parents=True)
        (tmp_path / "skills" / name / "SKILL.md").write_text("# skill")
    cfg = SimpleNamespace(skills_dirs=[tmp_path / "skills"])
    run_result = SimpleNamespace(
        raw_transcript_path=_transcript(tmp_path, "- alpha: Does alpha.")
    )

    def status(**kwargs) -> str:
        (result,) = ClaudeCodeProvider().session_checks(run_result, cfg, **kwargs)
        return result.status

    assert status() == "WARN"
    assert status(skills_excluded=frozenset({"beta"})) == "OK"


def test_nothing_to_check_without_a_config():
    assert ClaudeCodeProvider().session_checks(SimpleNamespace()) == []
