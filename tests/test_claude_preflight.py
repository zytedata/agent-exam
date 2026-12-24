"""Tests for Claude Code provider preflight checks."""

from __future__ import annotations

import json
import os
import time

import pytest

from agent_exam.providers.claude_code.provider import ClaudeCodeProvider

# --- get_global_skills ------------------------------------------------------


def test_global_skills_probe_failure(monkeypatch, tmp_path):
    """When the clean probe can't spawn claude, return None."""
    monkeypatch.setenv("PATH", str(tmp_path))
    assert ClaudeCodeProvider().get_global_skills() is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX executables")
def test_global_skills_probe_ends_at_the_init_event(fake_cli, tmp_path, monkeypatch):
    """What follows that event is a model turn, which costs tokens."""
    monkeypatch.setenv("CLAUDECODE", "1")
    seen = tmp_path / "seen.json"
    asked = tmp_path / "asked"
    fake_cli(
        "claude",
        f"""
        import json, os, sys, time
        seen = {{"argv": sys.argv[1:], "nested": "CLAUDECODE" in os.environ}}
        with open({str(seen)!r}, "w") as fh:
            json.dump(seen, fh)
        print("not json")
        print(json.dumps({{"type": "system", "subtype": "hook_started"}}))
        init = {{"type": "system", "subtype": "init", "skills": ["a", "plugin:b"]}}
        print(json.dumps(init), flush=True)
        time.sleep(3)
        open({str(asked)!r}, "w").close()
        time.sleep(30)
        """,
    )
    started = time.monotonic()
    assert ClaudeCodeProvider().get_global_skills() == ["a", "plugin:b"]
    assert time.monotonic() - started < 3
    assert not asked.exists()

    probe = json.loads(seen.read_text())
    assert not probe["nested"]
    # What loads into the probe is what loads into a trial.
    argv = probe["argv"]
    assert argv[argv.index("--setting-sources") + 1] == "project,local"
    assert "--strict-mcp-config" in argv


@pytest.mark.skipif(os.name == "nt", reason="POSIX executables")
def test_global_skills_probe_without_an_init_event(fake_cli):
    fake_cli("claude", "raise SystemExit(1)")
    assert ClaudeCodeProvider().get_global_skills() is None


# --- preflight global-skills check ------------------------------------------


def _run_preflight_check(monkeypatch, skills, cfg=None):
    """Helper: mock probe, run preflight, return the global-skills CheckResult."""

    def fake_run(*a, **kw):
        class _Out:
            returncode = 0
            stdout = "claude 0.1.2"
            stderr = ""

        return _Out()

    monkeypatch.setattr(ClaudeCodeProvider, "get_global_skills", lambda self: skills)
    monkeypatch.setattr("subprocess.run", fake_run)
    provider = ClaudeCodeProvider()
    results = provider.preflight(cfg)
    for r in results:
        if r.name == "global claude skills":
            return r
    raise AssertionError("global claude skills check not found")


def test_preflight_global_skills_unknown_warns(monkeypatch):
    result = _run_preflight_check(monkeypatch, None)
    assert result.status == "WARN"
    assert "could not run" in result.hint


def test_preflight_global_skills_without_cfg_warns(monkeypatch):
    """With no cfg, any global skill is reported as a WARN."""
    result = _run_preflight_check(
        monkeypatch, ["scrape-codegen", "plugin:foo"], cfg=None
    )
    assert result.status == "WARN"
    assert "scrape-codegen" in result.hint
    assert "plugin:foo" in result.hint


def test_preflight_global_skills_no_clash_with_staged(monkeypatch, tmp_path):
    """Global skills that don't overlap with staged skills → OK."""
    staged_dir = tmp_path / "staged"
    staged_dir.mkdir()
    (staged_dir / "scrape-codegen").mkdir()
    (staged_dir / "scrape-codegen" / "SKILL.md").write_text("# staged")

    class FakeCfg:
        skills_dirs = [staged_dir]

    result = _run_preflight_check(
        monkeypatch, ["personal-note", "plugin:foo"], cfg=FakeCfg()
    )
    assert result.status == "OK"
    assert "none clash" in result.hint


def test_preflight_global_skills_bare_clash_with_staged_is_warn(monkeypatch, tmp_path):
    """When a global bare skill has the same name as a staged skill → WARN."""
    staged_dir = tmp_path / "staged"
    staged_dir.mkdir()
    (staged_dir / "scrape-codegen").mkdir()
    (staged_dir / "scrape-codegen" / "SKILL.md").write_text("# staged")

    class FakeCfg:
        skills_dirs = [staged_dir]

    result = _run_preflight_check(
        monkeypatch, ["scrape-codegen", "plugin:foo"], cfg=FakeCfg()
    )
    assert result.status == "WARN"
    assert "scrape-codegen" in result.hint
    assert "clash" in result.hint


def test_preflight_global_skills_namespaced_clash_with_staged_is_warn(
    monkeypatch, tmp_path
):
    """When a global namespaced skill strips to a staged bare name → WARN."""
    staged_dir = tmp_path / "staged"
    staged_dir.mkdir()
    (staged_dir / "scrape-codegen").mkdir()
    (staged_dir / "scrape-codegen" / "SKILL.md").write_text("# staged")

    class FakeCfg:
        skills_dirs = [staged_dir]

    result = _run_preflight_check(
        monkeypatch, ["plugin-a:scrape-codegen", "other"], cfg=FakeCfg()
    )
    assert result.status == "WARN"
    # The warning shows the FULL namespaced name so the user knows what to remove.
    assert "plugin-a:scrape-codegen" in result.hint
    assert "clash" in result.hint


def test_preflight_global_skills_ignores_missing_staged_dir(monkeypatch, tmp_path):
    """A missing skills_dir entry is skipped gracefully."""

    class FakeCfg:
        skills_dirs = [tmp_path / "does-not-exist"]

    result = _run_preflight_check(monkeypatch, ["scrape-codegen"], cfg=FakeCfg())
    assert result.status == "OK"
    assert "none clash" in result.hint
