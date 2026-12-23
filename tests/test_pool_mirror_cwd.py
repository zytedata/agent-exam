"""_mirror_cwd archives an attempt's cwd, pruning only the skill-discovery
symlink dirs it stages (e.g. `.agents/skills/`) so archives stay small
without silently dropping unrelated fixture/agent content."""

from __future__ import annotations

import pytest

from agent_exam.pool import _mirror_cwd


@pytest.mark.parametrize("discovery_dir", [".agents", ".pi"])
def test_mirror_cwd_prunes_only_skills_subdir_of_discovery_dirs(
    tmp_path, discovery_dir
):
    src = tmp_path / "src"
    dst = tmp_path / "dst"

    (src / discovery_dir / "skills" / "probe-skill").mkdir(parents=True)
    (src / discovery_dir / "skills" / "probe-skill" / "SKILL.md").write_text("# skill")
    (src / discovery_dir / "notes.txt").write_text("agent deliverable")
    (src / "output.txt").write_text("agent output")

    _mirror_cwd(src, dst)

    assert not (dst / discovery_dir / "skills").exists()
    assert (dst / discovery_dir / "notes.txt").read_text() == "agent deliverable"
    assert (dst / "output.txt").read_text() == "agent output"


def test_mirror_cwd_ignores_nested_dirs_named_like_discovery_dirs(tmp_path):
    """Only the top-level `<discovery-dir>/skills` is pruned — a nested
    directory that happens to share a discovery-dir name is fixture
    content, not something the provider staged, and must be archived."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"

    (src / "some_project" / ".claude" / "skills").mkdir(parents=True)
    (src / "some_project" / ".claude" / "skills" / "marker.txt").write_text("keep me")

    _mirror_cwd(src, dst)

    assert (
        dst / "some_project" / ".claude" / "skills" / "marker.txt"
    ).read_text() == "keep me"


def test_mirror_cwd_archives_agent_created_build_artifacts(tmp_path):
    """Whatever the agent created stays in the archive — a `.venv` from its
    own `uv run` records what actually got installed, which is not always
    what a rebuild would produce, and that's evidence when reconstructing
    what went wrong."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"

    (src / "proj" / ".venv" / "lib").mkdir(parents=True)
    (src / "proj" / ".venv" / "lib" / "installed.so").write_bytes(b"\x00")
    (src / "proj" / "__pycache__").mkdir()
    (src / "proj" / "__pycache__" / "m.cpython-314.pyc").write_bytes(b"\x00")
    (src / "proj" / "items.jsonl").write_text('{"name": "x"}\n')

    _mirror_cwd(src, dst)

    assert (dst / "proj" / ".venv" / "lib" / "installed.so").exists()
    assert (dst / "proj" / "__pycache__" / "m.cpython-314.pyc").exists()
    assert (dst / "proj" / "items.jsonl").read_text() == '{"name": "x"}\n'


def test_mirror_cwd_survives_dangling_symlinks(tmp_path):
    """A timed-out attempt gets killed mid-write, so the cwd can hold a
    symlink whose target never appeared."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"

    (src / "half-built").mkdir(parents=True)
    (src / "half-built" / "lib64").symlink_to("lib")
    (src / "output.txt").write_text("agent output")

    _mirror_cwd(src, dst)

    assert (dst / "output.txt").read_text() == "agent output"
    assert not (dst / "half-built" / "lib64").exists()


def _links(root):
    return {
        str(path.relative_to(root)): path.readlink().as_posix()
        for path in sorted(root.rglob("*"))
        if path.is_symlink()
    }


def test_mirror_cwd_keeps_symlinks_to_what_it_archives(tmp_path):
    """They have to lead somewhere in the archive, which outlives the cwd."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"

    (src / "dist" / "v1").mkdir(parents=True)
    (src / "dist" / "v1" / "notes.md").write_text("notes")
    (src / "AGENTS.md").write_text("instructions")
    (src / "CLAUDE.md").symlink_to("AGENTS.md")
    (src / "ABSOLUTE.md").symlink_to(src / "AGENTS.md")
    (src / "dist" / "latest").symlink_to("v1")

    _mirror_cwd(src, dst)

    assert _links(dst) == {
        "ABSOLUTE.md": "AGENTS.md",
        "CLAUDE.md": "AGENTS.md",
        "dist/latest": "v1",
    }
    assert (dst / "CLAUDE.md").read_text() == "instructions"
    assert (dst / "dist" / "latest" / "notes.md").read_text() == "notes"


def test_mirror_cwd_survives_symlink_cycles(tmp_path):
    """Workspace packages that depend on each other are linked in a circle."""
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    for name, other in ("ab", "ba"):
        modules = src / "packages" / name / "node_modules"
        modules.mkdir(parents=True)
        (modules / other).symlink_to(f"../../{other}")
    (src / "itself").symlink_to("itself")
    (src / "here").symlink_to(".")

    _mirror_cwd(src, dst)

    assert _links(dst) == {
        "here": ".",
        "packages/a/node_modules/b": "../../b",
        "packages/b/node_modules/a": "../../a",
    }


def test_mirror_cwd_copies_what_symlinks_bring_in(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    outside = tmp_path / "outside"
    (outside / "nested").mkdir(parents=True)
    (outside / "data.txt").write_text("data")
    (outside / "again").symlink_to(".")
    src.mkdir()
    (src / "brought-in").symlink_to(outside)

    _mirror_cwd(src, dst)

    assert _links(dst) == {}
    assert sorted(p.name for p in (dst / "brought-in").iterdir()) == [
        "data.txt",
        "nested",
    ]
