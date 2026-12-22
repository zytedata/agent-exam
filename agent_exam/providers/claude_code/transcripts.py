"""Build a normalized RunResult from a Claude Code transcript on disk.

Uses `claude_measure_usage.parse` for per-turn metrics and subagent discovery.
The trajectory itself (content blocks, tool results matched by id, nested
subagents) is walked here so we can keep the full blocks — `parse.py`'s
`turns` output is metrics-oriented and drops block content.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from claude_measure_usage.metrics import model_aware_cost_breakdown
from claude_measure_usage.parse import (
    build_agent_tree,
    find_subagent_transcripts,
    merge_tokens_by_model,
    parse_transcript,
    parse_ts,
    total_from_by_model,
)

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
from ...trajectory_walk import iter_tool_calls, record_detected_tool
from .skill_detect import detect_from_input

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

_SKIP_ENTRY_TYPES = frozenset(
    {
        "ai-title",
        "last-prompt",
        "attachment",
        "queue-operation",
        "file-history-snapshot",
        "system",
    }
)


def config_dir(env: Mapping[str, str]) -> Path:
    """Where a Claude Code started with *env* keeps its settings and sessions."""
    configured = env.get("CLAUDE_CONFIG_DIR")
    return Path(configured) if configured else Path.home() / ".claude"


def find_transcript(session_id: str, env: Mapping[str, str]) -> Path | None:
    """The transcript of a session of a Claude Code started with *env*.

    Transcripts are filed by the working directory of the session, encoded in
    a way of Claude Code's own, but a session id alone tells them apart.
    """
    projects = config_dir(env) / "projects"
    return next(projects.glob(f"*/{session_id}.jsonl"), None)


def _iter_jsonl(path: str):
    with Path(path).open(encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _entry_ts(entry: dict) -> float | None:
    ts = entry.get("timestamp")
    if not ts:
        return None
    try:
        return parse_ts(ts)
    except Exception:
        return None


def _content_list(msg: dict) -> list:
    content = msg.get("content")
    if isinstance(content, list):
        return content
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return []


def _is_tool_result_only(content: list) -> bool:
    if not content:
        return False
    return all(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)


def _summarize_block(block: dict) -> str:
    """Stand in for a tool result block whose payload the trajectory drops,
    naming its type and, when known, its media type and decoded size, so a
    judge can tell that something came back and what it was.
    """
    source = block.get("source")
    source = source if isinstance(source, dict) else block
    details = [d for d in (source.get("media_type") or source.get("mimeType"),) if d]
    data = source.get("data")
    if isinstance(data, str):
        details.append(f"{len(data) * 3 // 4} bytes")
    suffix = f": {', '.join(details)}" if details else ""
    return f"[{block.get('type') or 'content'}{suffix}]"


def _collect_tool_results(entries: list[dict]) -> dict[str, dict]:
    """Map tool_use_id → {result, is_error, ts}."""
    results: dict[str, dict] = {}
    for entry in entries:
        if entry.get("type") != "user":
            continue
        msg = entry.get("message") or {}
        if not isinstance(msg, dict):
            continue
        for block in _content_list(msg):
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            tool_use_id = block.get("tool_use_id")
            if not tool_use_id:
                continue
            content = block.get("content")
            if isinstance(content, list):
                parts = []
                for b in content:
                    if isinstance(b, str):
                        parts.append(b)
                    elif isinstance(b, dict):
                        if b.get("type") == "text":
                            parts.append(b.get("text", ""))
                        else:
                            parts.append(_summarize_block(b))
                result_str = "\n".join(parts) if parts else json.dumps(content)
            elif isinstance(content, str):
                result_str = content
            else:
                result_str = ""
            tur = entry.get("toolUseResult") or {}
            is_error = bool(block.get("is_error")) or bool(
                tur.get("is_error") if isinstance(tur, dict) else False
            )
            results[tool_use_id] = {
                "result": result_str,
                "is_error": is_error,
                "ts": _entry_ts(entry),
            }
    return results


_PERMISSION_DENIAL_PATTERNS = (
    # Raised when a Read/Edit/Write/Bash operation is denied outright.
    "requested permissions",
    # Single-command denial: "This command requires approval".
    "requires approval",
    # Compound-command denial: "The following parts require approval: ...".
    # Needed as a separate pattern because neither subsumes the other:
    # "requires approval" has the `s`; "require approval" (base form)
    # doesn't.
    "require approval",
    # Seen when Claude retried and the user kept declining.
    "permission prompt keeps getting declined",
    # Explicit deny messages from approval prompts.
    "haven't granted it yet",
    # The `auto` mode classifier turned the call down.
    "permission for this action has been denied",
    # `dontAsk` mode, where whatever would prompt is denied.
    "has been denied because claude code is running in",
    # A deny rule on a subagent type.
    "has been denied by permission rule",
)

# A deny rule on a tool: "Permission to use Bash with command <command> has
# been denied." The command can span lines.
_DENIED_TOOL_RE = re.compile(r"permission to use .+ has been denied", re.DOTALL)


def _count_tool_statuses(trajectory) -> tuple[int, int, int, int]:
    """Walk the trajectory and return
    `(total, errors, permission_denied, rejected)` tool-call counts.

    The synthetic `Skill` tool name is Claude Code's internal skill-
    invocation redirect (is_error=true with content `Execute skill: X`);
    we exclude it from all counters since it's not a real tool call.
    Descends into subagent trajectories.
    """
    total = errors = denied = rejected = 0
    stack = [trajectory]
    while stack:
        turns = stack.pop()
        for turn in turns:
            for block in turn.content:
                if not isinstance(block, ToolCallBlock):
                    continue
                if block.name == "Skill":
                    # Harness-internal redirect, not a real tool call.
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


def _is_permission_denial(result_str: str) -> bool:
    """Claude Code marks permission-gated failures with distinctive strings
    in the tool_result; we lift them to a normalized `permission_denied`
    status so provider-agnostic assertions can flag them.
    """
    if not result_str:
        return False
    low = result_str.lower()
    return any(p in low for p in _PERMISSION_DENIAL_PATTERNS) or bool(
        _DENIED_TOOL_RE.search(low)
    )


# Signals that a tool call was rejected by Claude Code's input
# validation before the tool ran — bad argument types, missing required
# fields, etc. Empirically captured from a probe run:
# `<tool_use_error>InputValidationError: Edit failed due to the
# following issue: The required parameter `new_string` is missing
# </tool_use_error>`
_REJECTION_PATTERNS = (
    "<tool_use_error>",
    "inputvalidationerror",
)


def _is_harness_rejection(result_str: str) -> bool:
    """Claude Code wraps schema-validation failures in a distinctive
    `<tool_use_error>InputValidationError: ...</tool_use_error>`
    envelope. Distinct from both tool-side errors (tool ran and failed)
    and permission denials (policy block).
    """
    if not result_str:
        return False
    low = result_str.lower()
    return any(p in low for p in _REJECTION_PATTERNS)


def classify_tool_error(
    result: str,
) -> Literal["error", "permission_denied", "rejected"]:
    """See `Provider.classify_tool_error`."""
    if _is_permission_denial(result):
        return "permission_denied"
    if _is_harness_rejection(result):
        return "rejected"
    return "error"


def _block_from_content(
    block: dict,
    tool_results: dict[str, dict],
    turn_ts: float | None,
    zero_ts: float | None,
):
    btype = block.get("type")
    if btype == "text":
        return TextBlock(text=block.get("text", ""))
    if btype == "thinking":
        return ThinkingBlock(text=block.get("thinking", block.get("text", "")))
    if btype == "tool_use":
        tool_use_id = block.get("id", "")
        result_info = tool_results.get(tool_use_id)
        if result_info is None:
            status = "aborted"
            result_str = ""
            duration_ms: int | None = None
        else:
            result_str = result_info["result"]
            status = (
                classify_tool_error(result_str) if result_info["is_error"] else "ok"
            )
            if turn_ts is not None and result_info["ts"] is not None:
                duration_ms = int(max(0.0, result_info["ts"] - turn_ts) * 1000)
            else:
                duration_ms = None
        started = (
            (turn_ts - zero_ts)
            if (turn_ts is not None and zero_ts is not None)
            else None
        )
        return ToolCallBlock(
            tool_use_id=tool_use_id,
            name=block.get("name", "unknown"),
            input=dict(block.get("input") or {}),
            status=status,
            result=result_str,
            started_at=started,
            duration_ms=duration_ms,
        )
    return None


def build_trajectory(transcript_path: str, zero_ts: float | None = None) -> list[Turn]:
    """Produce a normalized list of Turn dataclasses for one transcript,
    leaving out what its subagents did.

    `zero_ts` is the reference epoch used for `started_at` values; when None,
    the first-entry timestamp of this transcript is used.
    """
    entries = list(_iter_jsonl(transcript_path))
    if zero_ts is None:
        for entry in entries:
            ts = _entry_ts(entry)
            if ts is not None:
                zero_ts = ts
                break

    tool_results = _collect_tool_results(entries)
    turns: list[Turn] = []

    current_msg_id: str | None = None
    current_turn: Turn | None = None
    current_turn_entry_ts: float | None = None

    def _flush_assistant():
        nonlocal current_turn, current_msg_id, current_turn_entry_ts
        if current_turn is not None:
            turns.append(current_turn)
        current_turn = None
        current_msg_id = None
        current_turn_entry_ts = None

    for entry in entries:
        etype = entry.get("type")
        if etype in _SKIP_ENTRY_TYPES:
            continue
        msg = entry.get("message")
        if not isinstance(msg, dict):
            continue
        if entry.get("isMeta"):
            continue
        content = _content_list(msg)
        ts = _entry_ts(entry)

        if etype == "user":
            if _is_tool_result_only(content):
                continue  # already captured by _collect_tool_results
            _flush_assistant()
            text_parts = [
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            user_text = "\n".join(text_parts) if text_parts else ""
            turns.append(
                Turn(
                    role="user",
                    content=[TextBlock(text=user_text)] if user_text else [],
                    started_at=(ts - zero_ts)
                    if (ts is not None and zero_ts is not None)
                    else None,
                )
            )
            continue

        if etype != "assistant":
            continue

        msg_id = msg.get("id")
        usage = msg.get("usage") or {}
        output_tokens = usage.get("output_tokens", 0) or 0
        if current_turn is None or msg_id != current_msg_id:
            _flush_assistant()
            tokens = Tokens(
                input=usage.get("input_tokens", 0) or 0,
                output=output_tokens,
                cache_read=usage.get("cache_read_input_tokens", 0) or 0,
            )
            ctx = (
                (usage.get("input_tokens", 0) or 0)
                + (usage.get("cache_read_input_tokens", 0) or 0)
                + (usage.get("cache_creation_input_tokens", 0) or 0)
            )
            current_turn = Turn(
                role="assistant",
                content=[],
                model=msg.get("model"),
                tokens=tokens,
                context=ctx,
                started_at=(ts - zero_ts)
                if (ts is not None and zero_ts is not None)
                else None,
            )
            current_msg_id = msg_id
            current_turn_entry_ts = ts
        else:
            # A message is written one content block per entry, each with the
            # output tokens counted so far.
            current_turn.tokens.output = max(current_turn.tokens.output, output_tokens)

        for block in content:
            if not isinstance(block, dict):
                continue
            built = _block_from_content(
                block,
                tool_results,
                current_turn_entry_ts,
                zero_ts,
            )
            if built is not None:
                current_turn.content.append(built)
                if isinstance(built, ToolCallBlock):
                    skill, trigger_kind = detect_from_input(built.name, built.input)
                    if skill:
                        current_turn.skill_invocations.append(
                            SkillInvocation(
                                skill_name=skill,
                                trigger_kind=trigger_kind or "unknown",
                                triggered_by_tool_use_id=built.tool_use_id,
                            )
                        )

    _flush_assistant()
    return turns


def _sonnet_equiv_to_usd(total_sonnet_equiv_tokens: float) -> float:
    # Sonnet input is $3 per million tokens; the measure-usage cost breakdown
    # expresses everything in Sonnet-input-equivalent tokens.
    return round(total_sonnet_equiv_tokens * 3.0 / 1_000_000.0, 6)


def _spawning_calls(
    main_parsed: dict, subagent_infos: list[dict]
) -> Iterator[tuple[str, str]]:
    """Yield, for each subagent, the id of the call that spawned it, whichever
    agent made that call, and the path of its transcript.

    The result of a call names its subagent. One that did not return, as when
    the session was cut short, is told by the description it shares with the
    subagent, or else as the last to precede it.
    """
    parsed = [main_parsed, *(parse_transcript(i["path"]) for i in subagent_infos)]
    named: dict[str, str] = {}
    for transcript in parsed:
        named.update(transcript["agent_id_to_tool_use"])
    unreturned = {
        call["tool_use_id"]: call
        for transcript in parsed
        for call in transcript["agent_calls"]
        if call["name"] == "Agent" and call["tool_use_id"] not in named.values()
    }
    for info in subagent_infos:
        tool_use_id = named.get(_agent_id_from_path(info["path"]))
        if tool_use_id is None:
            description = info["meta"].get("description")
            call = max(
                (c for c in unreturned.values() if c["ts"] <= info["start_ts"]),
                key=lambda c: (c["description"] == description, c["ts"]),
                default=None,
            )
            if call is None:
                continue
            tool_use_id = call["tool_use_id"]
            del unreturned[tool_use_id]
        yield tool_use_id, info["path"]


def _attach_subagents(trajectory: list[Turn], subagents: dict[str, list[Turn]]) -> None:
    """Attach *subagents*, keyed by the id of the call that spawned each, to
    the calls of *trajectory* and of one another.

    Each is attached once, to the outermost call of its id, so that this stays
    a tree even if a transcript repeats a call of another one.
    """
    pending = [trajectory]
    for turns in pending:
        for call in iter_tool_calls(turns, include_subagents=False):
            call.subagent = subagents.pop(call.tool_use_id, None)
            if call.subagent:
                pending.append(call.subagent)


def load_run_result(
    transcript_path: Path,
    wall_time_seconds: float,
    explicit_cost_usd: float | None = None,
    stream_detected_skill: SkillInvocation | None = None,
    stream_detected_tool: str | None = None,
    mcp_server_status: dict[str, str] | None = None,
) -> RunResult:
    """Parse a transcript on disk into a RunResult (trajectory + metrics).

    `stream_detected_skill` is provided when the run was cut short by
    `stop_on_first_trigger`: the transcript may lack the triggering tool_use
    (we killed before the tool ran) so the provider hands us what it
    observed on the stream. We append it to the last assistant turn's
    skill_invocations if the retrospective walk didn't already pick it up.
    `stream_detected_tool` is the same story for a trigger task whose
    target is a tool: the name of the call the kill landed on.
    """
    main_parsed = parse_transcript(str(transcript_path))
    main_zero = main_parsed.get("first_entry_ts")

    subagent_infos = find_subagent_transcripts(str(transcript_path), main_zero or 0)
    trajectory = build_trajectory(str(transcript_path), zero_ts=main_zero)
    _attach_subagents(
        trajectory,
        {
            tool_use_id: build_trajectory(path, zero_ts=main_zero)
            for tool_use_id, path in _spawning_calls(main_parsed, subagent_infos)
        },
    )

    if stream_detected_tool is not None:
        record_detected_tool(trajectory, stream_detected_tool)

    # Aggregate metrics across main + subagents.
    all_tokens_by_model = dict(main_parsed["tokens_by_model"])
    peak_context = main_parsed.get("peak_context_tokens", 0)
    tree = build_agent_tree(str(transcript_path), main_parsed, subagent_infos)

    def _walk_tree(nodes):
        for node in nodes:
            yield node
            yield from _walk_tree(node["children"])

    for node in _walk_tree(tree):
        all_tokens_by_model = merge_tokens_by_model(
            all_tokens_by_model, node["tokens_by_model"]
        )
        if node.get("peak_context_tokens", 0) > peak_context:
            peak_context = node["peak_context_tokens"]

    totals = total_from_by_model(all_tokens_by_model)
    tokens = Tokens(
        input=totals.get("input_tokens", 0),
        output=totals.get("output_tokens", 0),
        cache_read=totals.get("cache_read_input_tokens", 0),
    )

    if explicit_cost_usd is not None:
        cost_usd = float(explicit_cost_usd)
    else:
        cost = model_aware_cost_breakdown(all_tokens_by_model)
        cost_usd = _sonnet_equiv_to_usd(cost["total"])

    (
        n_tool_calls,
        n_tool_errors,
        n_permission_denied,
        n_tool_rejected,
    ) = _count_tool_statuses(trajectory)

    metrics = Metrics(
        wall_time_seconds=round(wall_time_seconds, 3),
        tokens=tokens,
        cost_usd=cost_usd,
        peak_context=peak_context,
        turn_count=main_parsed.get("turn_count", 0),
        n_tool_calls=n_tool_calls,
        n_tool_errors=n_tool_errors,
        n_permission_denied=n_permission_denied,
        n_tool_rejected=n_tool_rejected,
        raw={
            "tokens_by_model": all_tokens_by_model,
            "tokens_breakdown": {
                k: totals.get(k, 0)
                for k in (
                    "cache_creation_input_tokens",
                    "ephemeral_5m_input_tokens",
                    "ephemeral_1h_input_tokens",
                )
            },
            "main_turn_count": main_parsed.get("turn_count", 0),
            "subagent_count": sum(1 for _ in _walk_tree(tree)),
        },
    )

    if stream_detected_skill is not None:
        already = any(
            si.skill_name == stream_detected_skill.skill_name
            for turn in trajectory
            for si in turn.skill_invocations
        )
        if not already:
            # Attach to the last assistant turn; if there are no assistant
            # turns (kill happened before the first usage-carrying event),
            # synthesize one carrying only the invocation.
            for turn in reversed(trajectory):
                if turn.role == "assistant":
                    turn.skill_invocations.append(stream_detected_skill)
                    break
            else:
                trajectory.append(
                    Turn(
                        role="assistant",
                        content=[],
                        skill_invocations=[stream_detected_skill],
                    )
                )

    return RunResult(
        trajectory=trajectory,
        metrics=metrics,
        raw_transcript_path=transcript_path,
        mcp_server_status=mcp_server_status,
    )


def _agent_id_from_path(path: str) -> str:
    name = Path(path).name
    if name.startswith("agent-") and name.endswith(".jsonl"):
        return name[len("agent-") : -len(".jsonl")]
    return ""


def skill_listing(transcript_path: Path) -> str | None:
    """Return a session's ``skill_listing`` attachment content, or None if the
    transcript can't be read. Empty string when it holds no listing."""
    try:
        for line in transcript_path.open(encoding="utf-8"):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("type") != "attachment":
                continue
            att = entry.get("attachment") or {}
            if isinstance(att, dict) and att.get("type") == "skill_listing":
                return att.get("content") or ""
    except OSError:
        return None
    return ""
