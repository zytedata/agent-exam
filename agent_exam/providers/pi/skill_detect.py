"""Skill-invocation detection shared by the stream reader and the trajectory
builder.

pi has no skill tool. It lists each skill's :file:`SKILL.md` path in the system
prompt and the model loads the ones it wants with ``read``, or now and then
with a shell command. A ``/skill:<name>`` prompt is expanded into the user
message instead.

A skill goes by its directory name, which is what suites refer to it by, and
only counts under a directory pi discovers project skills in: reading some
other :file:`SKILL.md` is ordinary file work.
"""

from __future__ import annotations

import posixpath
import re
import shlex

SKILL_DIRS = (".pi/skills", ".agents/skills")

_SKILL_PATH_RE = re.compile(
    r"(?:^|/)\.(?:pi|agents)/skills/(?:[^/]+/)*?([^/*]+)/SKILL\.md$"
)
_EXPLICIT_SKILL_RE = re.compile(r'<skill name="([^"]+)" location="([^"]+)">')

_COMMAND_SEPARATORS_RE = re.compile(r"[;&|\n]+")
_REDIRECT_RE = re.compile(r"\d*>+\s*[^\s>]+")

_READERS = frozenset({"awk", "bat", "cat", "head", "less", "more", "nl", "sed", "tail"})
_LOOKERS = _READERS | {
    "cd",
    "echo",
    "file",
    "find",
    "grep",
    "ls",
    "printf",
    "pwd",
    "rg",
    "stat",
    "tree",
    "wc",
}
_LOOKING_TOOLS = frozenset({"codemode", "find", "grep", "ls", "read", "tool_search"})


def skills_read_by(tool_name: str, args: object) -> list[str]:
    """Names of the skills a call to *tool_name* with *args* loads."""
    if not isinstance(args, dict):
        return []
    if tool_name == "read":
        paths = [str(args.get("path") or "")]
    elif tool_name == "bash":
        paths = _paths_read_by(str(args.get("command") or ""))
    else:
        return []
    matches = (_SKILL_PATH_RE.search(path.replace("\\", "/")) for path in paths)
    return [match.group(1) for match in matches if match]


def only_looks_around(tool_name: str, args: object) -> bool:
    """Whether a call says nothing yet about where the agent is headed.

    An agent may list and read files before it decides to load a skill. A
    codemode script is judged by the calls it makes, which are reported on
    their own.
    """
    if tool_name in _LOOKING_TOOLS:
        return True
    if tool_name != "bash" or not isinstance(args, dict):
        return False
    parts = _simple_commands(str(args.get("command") or ""))
    return all(posixpath.basename(words[0]) in _LOOKERS for words in parts)


def explicit_skill(user_text: str) -> str | None:
    """Name of the skill a ``/skill:<name>`` prompt expanded to, if any."""
    match = _EXPLICIT_SKILL_RE.match(user_text)
    if match is None:
        return None
    name, location = match.groups()
    found = _SKILL_PATH_RE.search(location.replace("\\", "/"))
    return found.group(1) if found else name


def _simple_commands(command: str) -> list[list[str]]:
    """Split a shell command line into the words of each command in it."""
    parts = _COMMAND_SEPARATORS_RE.split(_REDIRECT_RE.sub(" ", command))
    return [words for words in map(_words, parts) if words]


def _words(part: str) -> list[str]:
    try:
        return shlex.split(part)
    except ValueError:
        # A quoted separator splits a string in two, leaving each half with
        # an unbalanced quote.
        return [word.strip("\"'") for word in part.split()]


def _paths_read_by(command: str) -> list[str]:
    paths: list[str] = []
    workdir = ""
    for words in _simple_commands(command):
        if words[0] == "cd" and len(words) > 1:
            workdir = posixpath.join(workdir, words[1])
            continue
        # The reader need not come first: `do cat …`, `$(cat …)`, `xargs cat …`.
        names = [posixpath.basename(word.lstrip("$(`")) for word in words]
        reader = next((i for i, name in enumerate(names) if name in _READERS), None)
        if reader is None:
            continue
        paths.extend(
            posixpath.normpath(posixpath.join(workdir, word.rstrip(")`")))
            for word in words[reader + 1 :]
        )
    return paths
