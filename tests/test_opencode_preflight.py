"""Tests for OpenCode provider preflight checks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent_exam.config import ProviderConfig
from agent_exam.providers.opencode.provider import OpenCodeProvider


@pytest.fixture(autouse=True)
def _no_config_of_the_developer(monkeypatch):
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)


# --- get_global_skills ------------------------------------------------------


def test_global_skills_missing_dirs(tmp_path, monkeypatch):
    """When neither global dir exists, return empty list."""
    monkeypatch.setenv("HOME", str(tmp_path))
    provider = OpenCodeProvider()
    assert provider.get_global_skills() == []


def test_global_skills_empty_dirs(tmp_path, monkeypatch):
    """When global dirs exist but are empty, return empty list."""
    home = tmp_path / "home"
    (home / ".config" / "opencode" / "skills").mkdir(parents=True)
    (home / ".claude" / "skills").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    provider = OpenCodeProvider()
    assert provider.get_global_skills() == []


def test_global_skills_discovers_skills(tmp_path, monkeypatch):
    """Discover skills with SKILL.md under both global paths."""
    home = tmp_path / "home"
    opencode_dir = home / ".config" / "opencode" / "skills"
    opencode_dir.mkdir(parents=True)
    (opencode_dir / "scrape-codegen").mkdir()
    (opencode_dir / "scrape-codegen" / "SKILL.md").write_text("# skill")

    claude_dir = home / ".claude" / "skills"
    claude_dir.mkdir(parents=True)
    (claude_dir / "other-skill").mkdir()
    (claude_dir / "other-skill" / "SKILL.md").write_text("# skill")

    monkeypatch.setenv("HOME", str(home))
    provider = OpenCodeProvider()
    skills = provider.get_global_skills()
    assert sorted(skills) == ["other-skill", "scrape-codegen"]


def test_global_skills_in_every_place_opencode_looks(tmp_path, monkeypatch):
    dirs = [
        "home/.agents/skills",
        "home/.claude/skills",
        "xdg/opencode/skill",
        "xdg/opencode/skills",
    ]
    for number, path in enumerate(dirs):
        (tmp_path / path / f"skill-{number}").mkdir(parents=True)
        (tmp_path / path / f"skill-{number}" / "SKILL.md").write_text("# skill")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    provider = OpenCodeProvider()
    assert sorted(provider.get_global_skills()) == [
        f"skill-{number}" for number in range(len(dirs))
    ]
    assert provider.get_global_skills(pure=True) == ["skill-0"]
    # It is instead of the default one.
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(tmp_path / "custom"))
    assert sorted(provider.get_global_skills()) == ["skill-0", "skill-1"]


# --- preflight global-skills check ------------------------------------------


def _run_preflight_check(monkeypatch, tmp_path, global_skills, cfg=None):
    """Helper: set up global skills, mock binary/DB checks, run preflight,
    return the global-skills CheckResult."""

    home = tmp_path / "home"
    opencode_dir = home / ".agents" / "skills"
    opencode_dir.mkdir(parents=True)
    for name in global_skills:
        (opencode_dir / name).mkdir()
        (opencode_dir / name / "SKILL.md").write_text("# skill")
    monkeypatch.setenv("HOME", str(home))

    def fake_run(*a, **kw):
        class _Out:
            returncode = 0
            stdout = "opencode v2.6.7\n"
            stderr = ""

        return _Out()

    def fake_connect(*a, **kw):
        class _Conn:
            def execute(self, *a, **kw):
                class _Cur:
                    def fetchall(self):
                        return [("session_message",), ("session_part",)]

                return _Cur()

            def close(self):
                pass

        return _Conn()

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr("sqlite3.connect", fake_connect)
    provider = OpenCodeProvider()
    results = provider.preflight(cfg)
    for r in results:
        if r.name == "global opencode skills":
            return r
    raise AssertionError("global opencode skills check not found")


def test_preflight_global_skills_without_cfg_warns(monkeypatch, tmp_path):
    """With no cfg, any global skill is reported as a WARN."""
    result = _run_preflight_check(monkeypatch, tmp_path, ["scrape-codegen"], cfg=None)
    assert result.status == "WARN"
    assert "scrape-codegen" in result.hint


def test_preflight_global_skills_clash_with_staged(monkeypatch, tmp_path):
    """When a global skill has the same name as a staged skill → WARN."""
    staged_dir = tmp_path / "staged"
    staged_dir.mkdir()
    (staged_dir / "scrape-codegen").mkdir()
    (staged_dir / "scrape-codegen" / "SKILL.md").write_text("# staged")

    cfg = SimpleNamespace(
        skills_dirs=[staged_dir], provider=lambda name: ProviderConfig()
    )

    result = _run_preflight_check(monkeypatch, tmp_path, ["scrape-codegen"], cfg=cfg)
    assert result.status == "WARN"
    assert "scrape-codegen" in result.hint
    assert "clash" in result.hint


def test_preflight_global_skills_no_clash(monkeypatch, tmp_path):
    """Global skills that don't overlap with staged skills → OK."""
    staged_dir = tmp_path / "staged"
    staged_dir.mkdir()
    (staged_dir / "scrape-codegen").mkdir()
    (staged_dir / "scrape-codegen" / "SKILL.md").write_text("# staged")

    cfg = SimpleNamespace(
        skills_dirs=[staged_dir], provider=lambda name: ProviderConfig()
    )

    result = _run_preflight_check(monkeypatch, tmp_path, ["personal-note"], cfg=cfg)
    assert result.status == "OK"
    assert "none clash" in result.hint


@pytest.mark.parametrize(
    ("version", "status"), [("1.17.18", "FAIL"), ("opencode v2.6.7", "OK")]
)
def test_preflight_wants_a_version_whose_sessions_it_can_read(
    monkeypatch, tmp_path, version, status
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        "subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=version + "\n"),
    )
    result = OpenCodeProvider().preflight()[0]
    assert (result.name, result.status) == ("opencode binary", status)
    assert version in result.hint
