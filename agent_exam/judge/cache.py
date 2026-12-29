from __future__ import annotations

import hashlib
import json
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def _sha16(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def cwd_hash(cwd: Path) -> str:
    """Stable 16-hex-char hash of a directory's content manifest.

    Walks ``cwd`` in sorted order and folds (relative path, file
    content) pairs into a SHA-256. Empty / missing directories hash to
    the empty input. Symlinks are skipped (their targets may sit
    outside the archive and aren't part of the attempt's recorded
    state). Stable across machines so the same archived attempt
    rescored elsewhere produces the same hash.
    """
    h = hashlib.sha256()
    if cwd.is_dir():
        for path in sorted(cwd.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(cwd).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\x00")
            try:
                h.update(hashlib.sha256(path.read_bytes()).digest())
            except OSError:
                # Unreadable file → record the path with an empty
                # content hash so the manifest is still stable.
                h.update(hashlib.sha256(b"").digest())
            h.update(b"\x00")
    return h.hexdigest()[:16]


def tools_signature(tools: tuple[str, ...] | list[str]) -> str:
    """Stable 8-hex-char hash of a tool list. Order-insensitive."""
    return hashlib.sha256(",".join(sorted(tools)).encode("utf-8")).hexdigest()[:8]


def options_signature(provider_options: dict | None) -> str:
    """Stable serialization of non-empty judge provider options.

    An empty dict and ``{"extra_args": []}`` both normalize to ``""`` so
    default runs keep the same cache key.
    """
    if not provider_options:
        return ""
    normalized = {
        k: v for k, v in provider_options.items() if not (k == "extra_args" and not v)
    }
    if not normalized:
        return ""
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"))


def key_for(prompt: str, provider: str, model: str, *environment: str) -> str:
    """Cache key of a judge call: everything its verdict depends on.

    *prompt* is the prompt as sent, which holds the criterion and all the judge
    is told of the attempt. *environment* is what an agentic judge can see
    besides, the content of its working directory and its tools.
    """
    return _sha16(prompt, provider, model, *environment)


class JudgeCache:
    """Additive per-run judge-verdict cache.

    File: `evals/runs/<run-id>/judge-cache.json`. Rewritten in full on every
    write (small file, atomic replace). Entries never evicted — if an old
    criterion is reintroduced during a rescore, its old verdict is still
    there.
    """

    def __init__(self, path: Path):
        self.path = path
        self._entries: dict[str, dict] = {}
        # Serializes concurrent put()s now that scoring dispatches
        # judges in a thread pool. get() reads are safe without the
        # lock (dicts allow concurrent reads during writes in CPython).
        self._lock = threading.Lock()
        if path.exists():
            try:
                self._entries = json.loads(path.read_text())
                if not isinstance(self._entries, dict):
                    self._entries = {}
            except (OSError, json.JSONDecodeError):
                self._entries = {}

    def get(self, key: str) -> dict | None:
        return self._entries.get(key)

    def put(self, key: str, criterion: str, verdict: str, reasoning: str) -> None:
        with self._lock:
            self._entries[key] = {
                "criterion": criterion,
                "verdict": verdict,
                "reasoning": reasoning,
            }
            self._flush()

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w") as fh:
            json.dump(self._entries, fh, indent=2)
            fh.write("\n")
        tmp.replace(self.path)

    def __len__(self) -> int:
        return len(self._entries)
