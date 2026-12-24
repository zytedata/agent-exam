"""Sharing the developer's logins with a home directory staged for an attempt."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def link_into(source: Path, target: Path) -> None:
    """Symlink *target* to *source*, a file or a directory, or copy it where
    symlinks need a privilege, as on Windows.

    A link rather than a copy because refreshing an OAuth login replaces its
    refresh token: written to a copy, that would log the developer out.
    """
    source = source.resolve()
    try:
        target.symlink_to(source, target_is_directory=source.is_dir())
    except OSError:
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)
