"""``${VAR}`` references in the configuration of MCP servers."""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

from .errors import UsageError

if TYPE_CHECKING:
    from pathlib import Path

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

PROJECT_ROOT_VAR = "PROJECT_ROOT"


def expand_env_refs(value: str, where: str, project_root: Path) -> str:
    """Substitute ``${VAR}`` references from the parent environment.

    ``${PROJECT_ROOT}`` is a builtin, resolved from *project_root* instead —
    it takes priority over an OS environment variable of the same name, so a
    stdio server's ``command``/``args`` can reference this repo's own root
    without the user having to export anything.
    """

    def replace(match: re.Match) -> str:
        name = match.group(1)
        if name == PROJECT_ROOT_VAR:
            return str(project_root)
        try:
            return os.environ[name]
        except KeyError:
            raise UsageError(
                f"{where}: ${{{name}}} is not set in the environment"
            ) from None

    return _ENV_REF.sub(replace, value)


def env_refs(value: str) -> list[str]:
    """The names of the variables *value* refers to."""
    return _ENV_REF.findall(value)
