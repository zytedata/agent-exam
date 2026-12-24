from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from ...errors import FrameworkError
from ...mcp import canonicalize_tool_names
from ...schemas import (
    ContentBlock,
    Metrics,
    RunResult,
    SkillInvocation,
    TextBlock,
    ThinkingBlock,
    Tokens,
    ToolCallBlock,
    Turn,
)
from ...trajectory_walk import (
    find_skill_invocation,
    record_detected_tool,
    walk_turns,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from ..base import Provider
    from .stream_parser import StreamState


def db_path(env: Mapping[str, str] = os.environ) -> Path:
    """The SQLite database that OpenCode, run under *env*, keeps its sessions
    in."""
    home = env.get("HOME") or Path.home()
    data_home = env.get("XDG_DATA_HOME") or Path(home, ".local", "share")
    # OpenCode takes a relative OPENCODE_DB to be in its data directory; an
    # absolute one replaces what is before it here.
    return Path(data_home, "opencode", env.get("OPENCODE_DB") or "opencode.db")


def build_run_result(
    state: StreamState,
    wall_time_seconds: float,
    stream_detected_skill: SkillInvocation | None = None,
    stream_detected_tool: str | None = None,
    raw_transcript_path: Path | None = None,
    user_prompt: str | None = None,
    env: Mapping[str, str] = os.environ,
    interrupted: bool = False,
) -> RunResult:
    """Build a RunResult from what OpenCode's database has on the session.

    The database has more than the events on stdout do: the reasoning, the
    turns of subagents, and what a run that was cut short was at.

    *env* is what OpenCode was run under. An *interrupted* run, one that was
    killed, may not have got to writing its session: what is missing is then
    left out rather than an error.
    """
    db = db_path(env)

    def load(session_id: str) -> _Session:
        try:
            return _parse_session(_load_messages(db, session_id))
        except sqlite3.Error as exc:
            if interrupted:
                return _Session()
            raise FrameworkError(
                f"cannot read the opencode database at {db}: {exc}"
            ) from exc

    session = load(state.session_id) if state.session_id else _Session()
    trajectory = session.turns
    if (
        state.session_id
        and not interrupted
        and not any(turn.role == "assistant" for turn in trajectory)
    ):
        # Graded as it is, it would satisfy every assertion that something did
        # not happen.
        raise FrameworkError(
            f"the opencode database at {db} has no response in session "
            f"{state.session_id}"
        )
    if user_prompt:
        # As it was given, also if the session has not got to it.
        if trajectory and trajectory[0].role == "user":
            del trajectory[0]
        trajectory.insert(
            0, Turn(role="user", content=[TextBlock(text=user_prompt)], started_at=0.0)
        )
    if stream_detected_tool is not None:
        record_detected_tool(trajectory, stream_detected_tool)
    usage = session.usage + _attach_subagents(session, load, seen={state.session_id})
    # OpenCode reports an MCP call as one `<server>_<tool>` string and
    # nothing else, so the server has to be matched back out of it. After
    # the subagent turns are in, so their calls are named the same way.
    canonicalize_tool_names(trajectory, state.mcp_server_names)
    _record_skill_invocations(trajectory, stream_detected_skill, state.provider)
    return RunResult(
        trajectory=trajectory,
        metrics=_build_metrics(wall_time_seconds, trajectory, usage),
        raw_transcript_path=raw_transcript_path,
        model=next(
            (t.model for t in trajectory if t.role == "assistant" and t.model), None
        ),
        mcp_server_status=state.mcp_server_status,
    )


@dataclass
class _Usage:
    """What a request to the model took: nothing that is known, if it was cut
    short."""

    tokens: Tokens
    cache_write: int
    reasoning: int
    cost: float | None

    @classmethod
    def of(cls, message: dict) -> _Usage:
        tokens = message.get("tokens") or {}
        cache = tokens.get("cache") or {}
        return cls(
            tokens=Tokens(
                input=tokens.get("input", 0),
                output=tokens.get("output", 0),
                cache_read=cache.get("read", 0),
            ),
            cache_write=cache.get("write", 0),
            reasoning=tokens.get("reasoning", 0),
            cost=message.get("cost"),
        )

    @property
    def context(self) -> int:
        tokens = self.tokens
        return (
            tokens.input
            + tokens.output
            + tokens.cache_read
            + self.cache_write
            + self.reasoning
        )


@dataclass
class _Session:
    turns: list[Turn] = field(default_factory=list)
    subagents: list[tuple[ToolCallBlock, str]] = field(default_factory=list)
    """The calls that started a subagent, each with the session of it."""
    usage: list[_Usage] = field(default_factory=list)


def _load_messages(db: Path, session_id: str) -> list[dict]:
    """The messages of a session in order, each with its `type`."""
    uri = f"file:{quote(str(db))}?mode=ro"
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as conn:
        messages = conn.execute(
            "SELECT id, type, data FROM session_message WHERE session_id = ? ORDER BY seq",
            (session_id,),
        ).fetchall()
        parts = conn.execute(
            "SELECT message_id, data FROM session_part WHERE session_id = ? "
            "ORDER BY message_id, ordinal",
            (session_id,),
        ).fetchall()
    contents: dict[str, list[dict]] = {}
    for message_id, data in parts:
        contents.setdefault(message_id, []).append(_json_object(data))
    return [
        {**_json_object(data), "type": type_, "parts": contents.get(message_id, [])}
        for message_id, type_, data in messages
    ]


def _json_object(data: str | None) -> dict:
    try:
        value = json.loads(data or "")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _parse_session(messages: list[dict]) -> _Session:
    session = _Session()
    for message in messages:
        type_ = message["type"]
        # A synthetic message is how the agent hears from its subagents and
        # its background commands.
        if type_ in ("user", "synthetic"):
            session.turns.append(
                Turn(
                    role="user",
                    content=[TextBlock(text=message.get("text", ""))],
                    started_at=_seconds(message.get("time"), "created"),
                )
            )
        elif type_ == "assistant":
            usage = _Usage.of(message)
            session.usage.append(usage)
            content = [
                block
                for part in message["parts"]
                if (block := _content_block(part, session)) is not None
            ]
            if content:
                session.turns.append(_assistant_turn(message, content, usage))
        elif type_ == "compaction":
            session.usage.append(_Usage.of(message))
    return session


def _content_block(part: dict, session: _Session) -> ContentBlock | None:
    """The block for a *part* of a message, noting in *session* the subagent
    that it started."""
    type_ = part.get("type")
    if type_ == "tool":
        block = _tool_call(part)
        metadata = part["state"].get("metadata") or {}
        if block.name == "subagent" and metadata.get("sessionID"):
            session.subagents.append((block, metadata["sessionID"]))
        return block
    text = part.get("text")
    if not text:
        return None
    if type_ == "reasoning":
        return ThinkingBlock(text=text)
    return TextBlock(text=text)


def _assistant_turn(message: dict, content: list[ContentBlock], usage: _Usage) -> Turn:
    model = message.get("model") or {}
    known = usage.context > 0
    return Turn(
        role="assistant",
        content=content,
        context=usage.context if known else None,
        started_at=_seconds(message.get("time"), "created"),
        tokens=usage.tokens if known else None,
        model=f"{model['providerID']}/{model['id']}" if model else None,
    )


def _seconds(time: dict | None, *names: str) -> float | None:
    """The first of the times in *names* that is known."""
    for name in names:
        if time and time.get(name):
            return time[name] / 1000.0
    return None


def _tool_call(part: dict) -> ToolCallBlock:
    state = part["state"]
    status = state["status"]
    result = [
        item["text"] for item in state.get("content") or () if item["type"] == "text"
    ]
    if status == "error":
        error = state["error"]
        interrupted = (state.get("metadata") or {}).get("interrupted")
        if error["type"] == "aborted" or interrupted:
            status = "aborted"
        elif error["type"] == "permission.rejected":
            status = "permission_denied"
        result.insert(0, error["message"])
    elif status == "completed":
        status = "ok"
    else:
        status = "aborted"
    started_at = _seconds(part.get("time"), "ran", "created")
    completed_at = _seconds(part.get("time"), "completed")
    input_ = state.get("input")
    return ToolCallBlock(
        tool_use_id=part["id"],
        name=part["name"],
        # Text while the model is still writing it.
        input=input_ if isinstance(input_, dict) else {},
        status=status,
        result="\n".join(result),
        started_at=started_at,
        duration_ms=(
            round((completed_at - started_at) * 1000)
            if started_at and completed_at
            else None
        ),
    )


def _record_skill_invocations(
    trajectory: list[Turn],
    stream_detected_skill: SkillInvocation | None,
    provider: Provider,
) -> None:
    """Note the skills used in each turn, those of subagents included."""
    for turn in walk_turns(trajectory):
        for block in turn.content:
            if (
                isinstance(block, ToolCallBlock)
                and block.name == "skill"
                and block.input.get("id")
            ):
                turn.skill_invocations.append(
                    SkillInvocation(
                        skill_name=str(block.input["id"]),
                        trigger_kind="skill_tool",
                        triggered_by_tool_use_id=block.tool_use_id,
                    )
                )
    if stream_detected_skill is not None and not find_skill_invocation(
        trajectory, stream_detected_skill.skill_name, provider.is_same_skill
    ):
        _append_to_last_assistant(trajectory, stream_detected_skill)


def _append_to_last_assistant(trajectory: list[Turn], inv: SkillInvocation) -> None:
    for turn in reversed(trajectory):
        if turn.role == "assistant":
            turn.skill_invocations.append(inv)
            return
    trajectory.append(
        Turn(
            role="assistant",
            content=[],
            skill_invocations=[inv],
        )
    )


def _count_tool_statuses(
    trajectory: list[Turn],
) -> tuple[int, int, int, int]:
    total = errors = denied = rejected = 0
    stack = [trajectory]
    while stack:
        turns = stack.pop()
        for turn in turns:
            for block in turn.content:
                if not isinstance(block, ToolCallBlock):
                    continue
                if block.name == "skill":
                    continue
                total += 1
                if block.status == "permission_denied":
                    denied += 1
                elif block.status == "rejected":
                    rejected += 1
                elif block.status == "error":
                    errors += 1
                if block.subagent:
                    stack.append(block.subagent)
    return total, errors, denied, rejected


def _build_metrics(
    wall_time_seconds: float, trajectory: list[Turn], usage: list[_Usage]
) -> Metrics:
    costs = [request.cost for request in usage if request.cost is not None]
    n_tool_calls, n_tool_errors, n_permission_denied, n_tool_rejected = (
        _count_tool_statuses(trajectory)
    )
    return Metrics(
        wall_time_seconds=round(wall_time_seconds, 3),
        tokens=Tokens(
            input=sum(request.tokens.input for request in usage),
            output=sum(request.tokens.output for request in usage),
            cache_read=sum(request.tokens.cache_read for request in usage),
        ),
        cost_usd=round(sum(costs), 6) if costs else None,
        peak_context=max((request.context for request in usage), default=0),
        turn_count=sum(1 for t in trajectory if t.role == "assistant"),
        n_tool_calls=n_tool_calls,
        n_tool_errors=n_tool_errors,
        n_permission_denied=n_permission_denied,
        n_tool_rejected=n_tool_rejected,
        raw={
            "cache_write": sum(request.cache_write for request in usage),
            "reasoning": sum(request.reasoning for request in usage),
        },
    )


def _attach_subagents(
    session: _Session, load: Callable[[str], _Session], seen: set[str | None]
) -> list[_Usage]:
    """Attach the subagents' own turns to the calls of *session* that started
    them.

    A later call can send a follow-up to the subagent of an earlier one, whose
    session then holds the turns of both: it is attached once, to the first.

    Returns what the requests of all subagents attached took.
    """
    usage: list[_Usage] = []
    for block, session_id in session.subagents:
        if session_id in seen:
            continue
        seen.add(session_id)
        subagent = load(session_id)
        if subagent.turns:
            block.subagent = subagent.turns
        usage += subagent.usage
        usage += _attach_subagents(subagent, load, seen)
    return usage
