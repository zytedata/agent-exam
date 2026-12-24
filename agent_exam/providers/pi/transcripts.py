from __future__ import annotations

from typing import TYPE_CHECKING

from ...schemas import (
    Metrics,
    RunResult,
    SkillInvocation,
    TextBlock,
    ThinkingBlock,
    Tokens,
    ToolCallBlock,
    Turn,
)
from ...trajectory_walk import iter_tool_calls
from ..content_blocks import summarize_block
from .skill_detect import explicit_skill, skills_read_by

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from .stream_parser import StreamState
    from .tool_names import ToolNames


def build_run_result(
    state: StreamState,
    wall_time_seconds: float,
    user_prompt: str,
    raw_transcript_path: Path | None = None,
) -> RunResult:
    """Build a RunResult from the events of a pi run.

    The stream is the only record there is: runs use ``--no-session``.
    """
    trajectory = _build_trajectory(state.events, state.tool_names)
    if not any(turn.role == "user" for turn in trajectory):
        trajectory.insert(0, _user_turn(user_prompt))
    messages = assistant_messages(state.events)
    return RunResult(
        trajectory=trajectory,
        metrics=_build_metrics(wall_time_seconds, trajectory, state.events),
        raw_transcript_path=raw_transcript_path,
        model=next(filter(None, map(_model_id, messages)), None),
    )


def assistant_messages(events: list[dict]) -> list[dict]:
    return [
        event["message"]
        for event in events
        if event["type"] == "message_end"
        and (event.get("message") or {}).get("role") == "assistant"
    ]


def message_text(message: dict) -> str:
    """The text of a user message or a tool result."""
    content = message.get("content") or []
    if isinstance(content, str):
        return content
    return "\n".join(
        block.get("text") or ""
        if block.get("type") == "text"
        else summarize_block(block)
        for block in content
    )


def _build_trajectory(events: list[dict], tool_names: ToolNames) -> list[Turn]:
    turns: list[Turn] = []
    # Of the latest assistant message: its turn, its calls by id, and for each
    # of them the block that a call made from within it goes after.
    turn: Turn | None = None
    calls: dict[str, ToolCallBlock] = {}
    last_nested: dict[str, ToolCallBlock] = {}

    for event in events:
        kind = event["type"]
        if kind == "message_end":
            message = event.get("message") or {}
            role = message.get("role")
            if role == "user":
                turns.append(_user_turn(message_text(message), message))
            elif role == "assistant":
                turn = _assistant_turn(message, tool_names)
                turns.append(turn)
                calls = {
                    block.tool_use_id: block
                    for block in turn.content
                    if isinstance(block, ToolCallBlock)
                }
                last_nested = dict(calls)
            elif role == "toolResult":
                call = calls.get(message.get("toolCallId") or "")
                ended = _seconds(message.get("timestamp"))
                if call is not None and ended is not None:
                    call.started_at = ended - (call.duration_ms or 0) / 1000
        elif kind == "auto_retry_start" or event.get("willRetry"):
            # pi drops the failed response from the conversation, or the one cut
            # short, if it retries that after making room with a compaction.
            if turn is not None and turns[-1] is turn:
                turns.pop()
        elif kind == "tool_execution_start":
            parent = event.get("parentToolCallId")
            if turn is None or parent not in last_nested:
                continue
            block = _tool_call(
                turn,
                event.get("toolCallId"),
                event.get("toolName"),
                event.get("args"),
                tool_names,
            )
            turn.content.insert(turn.content.index(last_nested[parent]) + 1, block)
            calls[block.tool_use_id] = last_nested[parent] = block
        elif kind == "tool_execution_end":
            call = calls.get(event.get("toolCallId") or "")
            if call is not None:
                _record_result(call, event)

    return [turn for turn in turns if turn.content]


def _user_turn(text: str, message: dict | None = None) -> Turn:
    skill = explicit_skill(text)
    return Turn(
        role="user",
        content=[TextBlock(text=text)],
        started_at=_seconds((message or {}).get("timestamp")),
        skill_invocations=[
            SkillInvocation(skill_name=skill, trigger_kind="explicit_skill")
        ]
        if skill
        else [],
    )


def _assistant_turn(message: dict, tool_names: ToolNames) -> Turn:
    usage = message.get("usage") or {}
    turn = Turn(
        role="assistant",
        content=[],
        model=_model_id(message),
        tokens=_tokens(usage),
        context=usage.get("totalTokens") or None,
        started_at=_seconds(message.get("timestamp")),
    )
    for block in message.get("content") or []:
        kind = block.get("type")
        if kind == "text" and block.get("text"):
            turn.content.append(TextBlock(text=block["text"]))
        elif kind == "thinking" and block.get("thinking"):
            turn.content.append(ThinkingBlock(text=block["thinking"]))
        elif kind == "toolCall":
            turn.content.append(
                _tool_call(
                    turn,
                    block.get("id"),
                    block.get("name"),
                    block.get("arguments"),
                    tool_names,
                )
            )
    return turn


def _tool_call(
    turn: Turn,
    call_id: str | None,
    name: str | None,
    args: object,
    tool_names: ToolNames,
) -> ToolCallBlock:
    """Build the block of a call made in *turn*, recording there any skill it
    loads. The call counts as aborted until its result shows up.
    """
    call_id, name = call_id or "", name or ""
    turn.skill_invocations.extend(
        SkillInvocation(
            skill_name=skill,
            trigger_kind="skill_md_read",
            triggered_by_tool_use_id=call_id,
        )
        for skill in skills_read_by(name, args)
    )
    return ToolCallBlock(
        tool_use_id=call_id,
        name=tool_names.canonical(name),
        input=args if isinstance(args, dict) else {},
        status="aborted",
        result="",
    )


def _record_result(call: ToolCallBlock, event: dict) -> None:
    duration = event.get("durationMs")
    call.duration_ms = None if duration is None else round(duration)
    call.result = message_text(event.get("result") or {})
    if not event.get("isError"):
        call.status = "ok"
    elif duration is None:
        # Only calls that ran are timed. The others name an unknown tool or
        # have invalid arguments.
        call.status = "rejected"
    else:
        call.status = "error"


def _usages(events: list[dict]) -> Iterator[dict]:
    """Yield the usage of every model call: those of the agent, those its tools
    made, those that summarized a conversation grown too long, and those that
    only kept the prompt cache from expiring."""
    for event in events:
        if event["type"] == "message_end":
            source = event.get("message")
        elif event["type"] == "compaction_end":
            source = event.get("result")
        elif event["type"] == "entry_appended":
            source = event.get("entry")
        else:
            continue
        yield (source or {}).get("usage") or {}


def _build_metrics(
    wall_time_seconds: float, trajectory: list[Turn], events: list[dict]
) -> Metrics:
    usages = list(_usages(events))
    tokens = [_tokens(usage) for usage in usages]
    costs = [
        usage["cost"]["total"]
        for usage in usages
        if (usage.get("cost") or {}).get("total") is not None
    ]
    statuses = [call.status for call in iter_tool_calls(trajectory)]
    return Metrics(
        wall_time_seconds=wall_time_seconds,
        tokens=Tokens(
            input=sum(t.input for t in tokens),
            output=sum(t.output for t in tokens),
            cache_read=sum(t.cache_read for t in tokens),
        ),
        cost_usd=sum(costs) if costs else None,
        # Of the agent's own calls: a tool's usage can add up several.
        peak_context=max((turn.context or 0 for turn in trajectory), default=0),
        turn_count=sum(turn.role == "assistant" for turn in trajectory),
        n_tool_calls=len(statuses),
        n_tool_errors=statuses.count("error"),
        n_tool_rejected=statuses.count("rejected"),
    )


def _tokens(usage: dict) -> Tokens:
    return Tokens(
        input=(usage.get("input") or 0) + (usage.get("cacheWrite") or 0),
        output=usage.get("output") or 0,
        cache_read=usage.get("cacheRead") or 0,
    )


def _model_id(message: dict) -> str | None:
    """The model that wrote *message*, spelled as ``--model`` takes it."""
    provider, model = message.get("provider"), message.get("model")
    return f"{provider}/{model}" if provider and model else model


def _seconds(timestamp_ms: float | None) -> float | None:
    return None if timestamp_ms is None else timestamp_ms / 1000
