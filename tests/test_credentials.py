from __future__ import annotations

from pathlib import Path

import pytest

from agent_exam.providers.credentials import link_into


@pytest.fixture
def home(tmp_path):
    (tmp_path / "home" / "bin").mkdir(parents=True)
    (tmp_path / "home" / "auth.json").write_text("old")
    (tmp_path / "home" / "bin" / "rg").write_text("binary")
    return tmp_path / "home"


def test_what_a_trial_writes_reaches_the_developers_file(home, tmp_path):
    link_into(home / "auth.json", tmp_path / "auth.json")
    (tmp_path / "auth.json").write_text("refreshed")
    assert (home / "auth.json").read_text() == "refreshed"


@pytest.mark.parametrize("may_link", [True, False])
def test_files_and_directories_are_there_either_way(
    home, tmp_path, monkeypatch, may_link
):
    if not may_link:

        def no_privilege(self, *args, **kwargs):
            raise OSError("a required privilege is not held by the client")

        monkeypatch.setattr(Path, "symlink_to", no_privilege)

    link_into(home / "auth.json", tmp_path / "auth.json")
    link_into(home / "bin", tmp_path / "bin")

    assert (tmp_path / "auth.json").read_text() == "old"
    assert (tmp_path / "bin" / "rg").read_text() == "binary"
    assert (tmp_path / "bin").is_symlink() == may_link
