from __future__ import annotations

from ..errors import UsageError
from .base import Provider
from .claude_code.provider import ClaudeCodeProvider
from .codex_cli.provider import CodexCliProvider
from .copilot_cli.provider import CopilotCliProvider
from .dummy import DummyProvider
from .opencode.provider import OpenCodeProvider
from .pi.provider import PiProvider

PROVIDERS: dict[str, type[Provider]] = {
    cls.name: cls
    for cls in (
        ClaudeCodeProvider,
        CodexCliProvider,
        CopilotCliProvider,
        OpenCodeProvider,
        PiProvider,
        DummyProvider,
    )
}
"""Every harness by name. Adding one here is all it takes to register it: the
section of its name in task files comes from its `Provider.task_config_model`.
"""


def get_provider(name: str) -> Provider:
    try:
        return PROVIDERS[name]()
    except KeyError:
        raise UsageError(
            f"unknown harness {name!r}; available: {', '.join(sorted(PROVIDERS))}"
        ) from None


__all__ = [
    "PROVIDERS",
    "ClaudeCodeProvider",
    "CodexCliProvider",
    "CopilotCliProvider",
    "DummyProvider",
    "OpenCodeProvider",
    "PiProvider",
    "Provider",
    "get_provider",
]
