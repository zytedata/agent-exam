from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING

from ...mcp import settles_tool_trigger
from .skill_detect import explicit_skill, only_looks_around, skills_read_by
from .tool_names import ToolNames
from .transcripts import message_text

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_KEPT_EVENTS = frozenset(
    {"message_end", "tool_execution_start", "tool_execution_end", "auto_retry_start"}
)
"""The events a trajectory is built from. The rest are partial versions of
these, or repeat them."""


@dataclass
class StreamState:
    """Mutable shared state filled by the reader thread as JSONL events arrive."""

    stderr_tail: deque = field(default_factory=lambda: deque(maxlen=8192))
    events: list[dict] = field(default_factory=list)
    tool_names: ToolNames = field(default_factory=ToolNames)

    # Trigger runs only. `kill_signal` fires once the routing decision is
    # known, so the provider's main thread can cut the run short.
    skill_detection_enabled: bool = False
    target_tool: str | None = None
    negative_trigger_mode: bool = False
    kill_signal: threading.Event = field(default_factory=threading.Event)


def drain_stream(stdout: IO[bytes], state: StreamState, raw_path: Path) -> None:
    """Read pi's JSONL events, keeping a verbatim copy at *raw_path*.

    Lines are split on LF alone, as pi frames them: JSON strings may hold
    other characters that text mode takes for line breaks.
    """
    with raw_path.open("wb") as raw_out:
        for line in stdout:
            raw_out.write(line)
            _dispatch(line, state)


def drain_stderr(stderr: IO[bytes], state: StreamState) -> None:
    while chunk := stderr.read1(4096):  # type: ignore[attr-defined]
        state.stderr_tail.extend(chunk)


def _dispatch(line: bytes | str, state: StreamState) -> None:
    try:
        event = json.loads(line)
    except ValueError:
        return
    if not isinstance(event, dict) or event.get("type") not in _KEPT_EVENTS:
        return
    state.events.append(event)
    if event["type"] == "tool_execution_end":
        details = (event.get("result") or {}).get("details")
        state.tool_names.learn(event.get("toolName") or "", details)
    if (
        state.skill_detection_enabled
        and not state.kill_signal.is_set()
        and _settles_trigger(event, state)
    ):
        state.kill_signal.set()


def _settles_trigger(event: dict, state: StreamState) -> bool:
    """Whether *event* answers what the trigger run is asking.

    A skill case is answered by any skill being loaded, whichever it is: the
    assertions decide whether it was the right one. A negative one is also
    answered by the agent getting down to work without a skill.
    """
    if state.target_tool:
        return any(
            settles_tool_trigger(
                state.tool_names.canonical(name),
                state.target_tool,
                state.negative_trigger_mode,
            )
            for name, _ in _calls(event)
        )
    message = event.get("message") or {}
    if message.get("role") == "user" and explicit_skill(message_text(message)):
        return True
    calls = list(_calls(event))
    if any(skills_read_by(name, args) for name, args in calls):
        return True
    return state.negative_trigger_mode and not all(
        only_looks_around(name, args) for name, args in calls
    )


def _calls(event: dict) -> Iterator[tuple[str, object]]:
    """Yield the name and arguments of each tool call *event* is about.

    A message requests all of its calls before any of them runs. The calls a
    codemode script makes are only announced as they start.
    """
    if event["type"] == "message_end":
        message = event.get("message") or {}
        if message.get("role") == "assistant" and message.get("stopReason") != "error":
            for block in message.get("content") or []:
                if block.get("type") == "toolCall":
                    yield block.get("name") or "", block.get("arguments")
    elif event["type"] == "tool_execution_start":
        yield event.get("toolName") or "", event.get("args")
    elif (event.get("toolName") or "").startswith("mcp__"):
        # The end of a call has no arguments to go by, but it is the first
        # event to spell out the name of a tool that pi had to shorten.
        yield event["toolName"], None
