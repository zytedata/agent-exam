"""The throwaway pi agent directory each invocation runs under."""

from __future__ import annotations

import contextlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from ..credentials import link_into

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

AGENT_DIR_VAR = "PI_CODING_AGENT_DIR"

_SHARED_ENTRIES = ("auth.json", "models.json", "models-store.json", "bin")
"""What a trial takes from the developer's own agent directory: credentials,
the providers and models they can reach, and the ``rg``/``fd`` binaries pi
would otherwise download again."""

_DEFAULT_MODEL_KEYS = ("defaultProvider", "defaultModel")


def developer_agent_dir(env: Mapping[str, str]) -> Path:
    """The agent directory pi would use under *env*."""
    configured = env.get(AGENT_DIR_VAR)
    return Path(configured).expanduser() if configured else Path.home() / ".pi/agent"


@contextlib.contextmanager
def staged_agent_dir(
    source: Path, mcp_config: Path | None = None, parent: Path | None = None
) -> Iterator[Path]:
    """Yield an agent directory holding only what a trial needs from *source*.

    Everything else pi reads from there shapes the agent's behavior —
    settings, extensions, skills, MCP servers, a global :file:`AGENTS.md` —
    and would make a run depend on whose machine it is on. The default model
    is the exception: a run that names none is meant to get it.

    *mcp_config* becomes the directory's :file:`mcp.json`. It is made in
    *parent*, which a run removes even if it had to end this process.
    """
    staged = Path(tempfile.mkdtemp(dir=parent))
    try:
        for name in _SHARED_ENTRIES:
            if (source / name).exists():
                link_into(source / name, staged / name)
        (staged / "settings.json").write_text(
            json.dumps(_default_model_settings(source / "settings.json")),
            encoding="utf-8",
        )
        if mcp_config is not None:
            link_into(mcp_config, staged / "mcp.json")
        yield staged
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def _default_model_settings(path: Path) -> dict:
    try:
        settings = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(settings, dict):
        return {}
    return {key: settings[key] for key in _DEFAULT_MODEL_KEYS if key in settings}
