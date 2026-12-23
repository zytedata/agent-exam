from __future__ import annotations

import json
import posixpath
import re
import shlex
from dataclasses import dataclass, field
from itertools import pairwise
from typing import IO, TYPE_CHECKING, NamedTuple

from ...mcp import join_canonical_tool_name, settles_tool_trigger
from ...schemas import SkillInvocation
from ..harness_run import HarnessState, iter_lines

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

# A glob or a variable in place of the name does not tell which skill it is.
_SKILL_PATH_RE = re.compile(r"(?:^|/)skills/(?P<name>[^/\s\"'*?\[\]{}$]+)/SKILL\.md$")
_READERS = {
    "cat",
    "sed",
    "head",
    "tail",
    "less",
    "more",
    "bat",
    "batcat",
    "awk",
    "nl",
}
_SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}
_SHELL_KEYWORDS = {
    *("if", "then", "elif", "else", "fi", "while", "until", "do", "done"),
    *("!", "{", "}", "time", "command"),
}
_ASSIGNMENT_RE = re.compile(r"\w+=")
_IN_PLACE_RE = re.compile(r"-[A-Za-z]*i|--in-place")
_HEREDOC_RE = re.compile(
    r"(?<!<)(<<-?[ \t]*(['\"]?)([\w.-]+)\2[^\n]*).*?\n[ \t]*\3(?=\n|\Z)", re.DOTALL
)
_SHELL_TOKEN_RE = re.compile(
    r"""
      (?P<redirect> \d* (?: >> | >\| | [<>]& | <<<? -? | <> | [<>] ) | &>>? )
    | (?P<end> [;&|()\n]+ )
    | (?P<word> (?: [^\s;&|()<>'"\\] | \\. | '[^']*' | "(?:[^"\\]|\\.)*" )+ )
    """,
    re.VERBOSE | re.DOTALL,
)


@dataclass
class StreamState(HarnessState):
    """What the reader thread learns from Codex's event stream."""

    thread_id: str | None = None
    events: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0

    detected_skill: SkillInvocation | None = None
    # The tool a tool-target run was cut on, as the session transcript spells
    # it.
    detected_tool: str | None = None
    # When to look at the session transcript for a skill again.
    next_session_poll: float = 0.0


def drain_stream(
    stdout: IO[bytes], state: StreamState, raw_path: Path | None = None
) -> None:
    """Read the JSONL events of *stdout* into *state*, keeping a verbatim copy
    at *raw_path*."""
    for line in iter_lines(stdout, raw_path):
        _dispatch(line, state)


# codex declines to install its helper binaries when CODEX_HOME sits in a
# temp dir, which a staged one always does, and says so on every run before
# carrying on regardless. Keeping it out of the tail leaves that for
# whatever went wrong.
_PATH_ALIAS_WARNING = "could not create PATH aliases"


def strip_path_alias_warning(text: str) -> str:
    """Drop the ``_PATH_ALIAS_WARNING`` line from *text*, so it doesn't
    crowd out whatever else went wrong in a rendered stderr tail.
    """
    return "\n".join(
        line for line in text.splitlines() if _PATH_ALIAS_WARNING not in line
    )


def _dispatch(line: str, state: StreamState) -> None:
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return
    if not isinstance(event, dict):
        return

    state.events.append(event)

    event_type = event.get("type")
    if event_type == "thread.started":
        thread_id = event.get("thread_id")
        if thread_id and state.thread_id is None:
            state.thread_id = thread_id
        return

    if event_type == "turn.completed":
        usage = event.get("usage") or {}
        state.input_tokens = int(usage.get("input_tokens") or 0)
        state.cached_input_tokens = int(usage.get("cached_input_tokens") or 0)
        state.output_tokens = int(usage.get("output_tokens") or 0)
        state.reasoning_output_tokens = int(usage.get("reasoning_output_tokens") or 0)
        if (
            state.skill_detection_enabled
            and state.negative_trigger_mode
            and state.target_tool is None
            and state.detected_skill is None
        ):
            state.kill_signal.set()
        return

    if event_type not in ("item.started", "item.completed"):
        return

    item = event.get("item") or {}
    if not isinstance(item, dict):
        return

    if state.skill_detection_enabled:
        _dispatch_skill_detection(item, state)


def stream_error_messages(events: list[dict]) -> list[str]:
    """Error messages Codex reported on its JSON stream, deduped, in order.

    Codex surfaces fatal API failures (auth, usage limits, …) as `error`
    events — turn-level failures as `turn.failed`, plus non-fatal error
    *items* — on stdout, while stderr stays uninformative. This is the
    only place the actual reason for a non-zero exit is recorded.
    """
    messages: list[str] = []
    for event in events:
        event_type = event.get("type")
        message = None
        if event_type == "error":
            message = event.get("message")
        elif event_type == "turn.failed":
            error = event.get("error")
            message = error.get("message") if isinstance(error, dict) else None
        elif event_type in ("item.started", "item.completed"):
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") == "error":
                message = item.get("message")
        if isinstance(message, str) and message:
            message = _unwrap_error_json(message)
            if message not in messages:
                messages.append(message)
    return messages


def _unwrap_error_json(message: str) -> str:
    """Codex often stuffs the raw API error response into `message` as a
    JSON blob (`{"type":"error","status":400,"error":{"message":...}}`);
    pull out the human-readable part when that's the case."""
    if not message.startswith("{"):
        return message
    try:
        parsed = json.loads(message)
    except json.JSONDecodeError:
        return message
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
    return message


def _dispatch_skill_detection(item: dict, state: StreamState) -> None:
    if state.target_tool:
        name = _tool_name_from_item(item)
        if name and settles_tool_trigger(
            name, state.target_tool, state.negative_trigger_mode
        ):
            state.detected_tool = name
            state.kill_signal.set()
        return

    skills = skills_read(item)
    if skills:
        state.detected_skill = SkillInvocation(
            skill_name=skills[0],
            trigger_kind="skill_md_read",
            triggered_by_tool_use_id=item.get("id"),
        )
        state.kill_signal.set()
        return

    # For negative triggers, non-skill tool work is enough evidence that
    # routing went elsewhere. Plain text alone is not decisive. Commands
    # that only read files are exempt: an agent legitimately inspects files
    # before deciding whether to invoke a skill, mirroring Claude Code's
    # Read exemption for the same reason. Codex's dedicated tools
    # (web_search etc.) are decisive too — e.g. an agent that starts
    # fetching a live URL has routed away from a file-analysis skill;
    # without this it would burn to the trigger timeout instead of being
    # killed on the routing decision.
    if not state.negative_trigger_mode:
        return
    item_type = item.get("type")
    if (
        item_type == "command_execution" and not _only_reads_files(item)
    ) or item_type in ("web_search", "file_change", "mcp_tool_call"):
        state.kill_signal.set()


def _tool_name_from_item(item: dict) -> str | None:
    """The name of the tool call *item* is, if it is one.

    An MCP call names its server and tool separately, spelling out the same
    name the session transcript gives it; Codex's own tools are named after
    the item type.
    """
    item_type = item.get("type")
    if item_type == "mcp_tool_call":
        server, tool = item.get("server"), item.get("tool")
        if isinstance(server, str) and isinstance(tool, str):
            return join_canonical_tool_name(server, tool)
        return None
    if item_type in ("command_execution", "web_search"):
        return item_type
    return None


def skills_read(item: dict) -> list[str]:
    """The skills whose :file:`SKILL.md` a command item reads, in order."""
    names: list[str] = []
    for command in _item_commands(item):
        if not command.only_reads:
            continue
        for arg in command.args:
            path = _resolve_path(arg, command.workdir)
            match = None if arg.startswith("-") else _SKILL_PATH_RE.search(path)
            if match and match["name"] not in names:
                names.append(match["name"])
    return names


def _only_reads_files(item: dict) -> bool:
    return all(
        command.only_reads or (command.piped and not command.writes)
        for command in _item_commands(item)
    )


class _ShellCommand(NamedTuple):
    """One command of a shell script."""

    program: str
    args: list[str]
    workdir: str
    writes: bool
    """Whether its output goes to a file."""
    piped: bool
    """Whether it works on the output of the command before it."""

    @property
    def only_reads(self) -> bool:
        """Whether it shows the agent files and does nothing else."""
        in_place = self.program in ("sed", "awk") and any(
            _IN_PLACE_RE.match(arg) for arg in self.args
        )
        return self.program in _READERS and not self.writes and not in_place


def _item_commands(item: dict) -> list[_ShellCommand]:
    command = item.get("command")
    if item.get("type") != "command_execution" or not isinstance(command, str):
        return []
    workdir = item.get("workdir") or item.get("cwd")
    return list(_shell_commands(command, workdir if isinstance(workdir, str) else ""))


def _shell_commands(script: str, workdir: str) -> Iterator[_ShellCommand]:
    """The commands a shell *script* started in *workdir* runs, in order.

    A shell run on a script of its own (``bash -lc '…'``, which is how Codex
    starts every command) stands for the commands in that script, and a ``cd``
    for the *workdir* of those that follow.
    """
    for words, writes, piped in _split_script(script):
        while words and (words[0] in _SHELL_KEYWORDS or _ASSIGNMENT_RE.match(words[0])):
            del words[0]
        if not words:
            continue
        program = words[0].replace("\\", "/").rsplit("/", 1)[-1].lower()
        inner = _inner_script(words) if program in _SHELLS else None
        if inner is not None:
            yield from _shell_commands(inner, workdir)
        elif program == "cd":
            workdir = _resolve_path(words[-1], workdir)
        else:
            yield _ShellCommand(program, words[1:], workdir, writes, piped)


def _split_script(script: str) -> Iterator[tuple[list[str], bool, bool]]:
    """The words of each command in *script*, with whether it is redirected to
    a file and whether it is piped into. Text that is input to a command (a
    heredoc) is left out."""
    words: list[str] = []
    writes = piped = False
    redirect = ""
    for token in _SHELL_TOKEN_RE.finditer(_HEREDOC_RE.sub(r"\1", script) + "\n"):
        if token["end"]:
            if words:
                yield words, writes, piped
                piped = token["end"].strip() == "|"
            words, writes, redirect = [], False, ""
        elif token["redirect"]:
            redirect = token["redirect"]
        else:
            word = "".join(shlex.split(token["word"]))
            # `cat < file` reads the file just as `cat file` does.
            if redirect in ("", "<"):
                words.append(word)
            elif ">" in redirect and redirect[-1] != "&" and word != "/dev/null":
                writes = True
            redirect = ""


def _inner_script(words: list[str]) -> str | None:
    """The script a shell is given on its command line, if it is."""
    for flag, value in pairwise(words[1:]):
        if not flag.startswith("-"):
            return None
        # A cluster of short options such as `-lc`, not a long one that has
        # the letter in it, such as `--rcfile`.
        if "c" in flag and not flag.startswith("--"):
            return value
    return None


def _resolve_path(path: str, workdir: str) -> str:
    return posixpath.normpath(
        posixpath.join(workdir.replace("\\", "/"), path.replace("\\", "/"))
    )
