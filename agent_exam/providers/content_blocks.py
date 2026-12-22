from __future__ import annotations


def summarize_block(block: dict) -> str:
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
