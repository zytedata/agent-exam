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
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Iterator

SKILL_DIRS = (".pi/skills", ".agents/skills")

# A name with a wildcard or a variable in it is not one that is known.
_SKILL_PATH_RE = re.compile(
    r"(?:^|/)\.(?:pi|agents)/skills/(?:[^/]+/)*?([^/*?$`{}]+)/SKILL\.md$"
)
_EXPLICIT_SKILL_RE = re.compile(r'<skill name="([^"]+)" location="([^"]+)">')

_TOKEN_RE = re.compile(
    r"""
      (?P<comment> \#[^\n]* )
    | (?P<redirect> (?:\d+|&)? (?: >[>|&]? | <[<&>]* ) )
    | (?P<separator> [;&|()\n]+ )
    | (?P<word> (?: '[^']*'? | "(?:\\.|[^"\\])*"? | \\. | [^\s;&|<>()'"\\] )+ )
    """,
    re.VERBOSE | re.DOTALL,
)
_QUOTED_RE = re.compile(r"""'([^']*)'?|"((?:\\.|[^"\\])*)"?|\\(.)""", re.DOTALL)
_EXPANSION_RE = re.compile(r"\$(\w+)|\$\{(\w+)\}|\{([^{}]*,[^{}]*)\}")
_CAPTURE_RE = re.compile(r"\w+=\$")
_SED_IN_PLACE_RE = re.compile(r"-[nrEsuz]*i|--in-place")

_KEYWORDS = frozenset(
    {"!", "do", "done", "elif", "else", "fi", "if", "then", "until", "while", "{", "}"}
)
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
    return not any(
        command.writes or not _only_looks(command.words)
        for command in _simple_commands(str(args.get("command") or ""))
    )


def _only_looks(words: list[str]) -> bool:
    if not words or words[0] == "for":
        return True
    name, args = posixpath.basename(words[0]), words[1:]
    if name == "sed":
        return not any(map(_SED_IN_PLACE_RE.match, args))
    if name == "find":
        return "-delete" not in args and all(
            _only_looks(args[i + 1 :])
            for i, arg in enumerate(args)
            if arg in ("-exec", "-execdir", "-ok", "-okdir")
        )
    return name in _LOOKERS


def explicit_skill(user_text: str) -> str | None:
    """Name of the skill a ``/skill:<name>`` prompt expanded to, if any."""
    match = _EXPLICIT_SKILL_RE.match(user_text)
    if match is None:
        return None
    name, location = match.groups()
    found = _SKILL_PATH_RE.search(location.replace("\\", "/"))
    return found.group(1) if found else name


class _Command(NamedTuple):
    words: list[str]
    writes: bool
    """Whether its output goes to a file."""


def _simple_commands(line: str) -> Iterator[_Command]:
    """Yield each command in a shell command line, wherever it is in a list, a
    pipeline, a loop or a substitution."""
    words: list[str] = []
    writes = False
    redirect = ""
    for token in _TOKEN_RE.finditer(line.replace("\\\n", " ") + "\n"):
        kind, text = token.lastgroup, token.group()
        if kind == "redirect":
            redirect = text
        elif kind == "word":
            word = _QUOTED_RE.sub(lambda m: next(filter(None, m.groups()), ""), text)
            if ">" not in redirect:
                if words or word not in _KEYWORDS:
                    words.append(word)
            elif not (redirect.endswith("&") and word in ("1", "2", "-")):
                writes = writes or not word.startswith("/dev/")
            redirect = ""
        elif kind == "separator":
            if words or writes:
                yield _Command(words, writes)
            words, writes, redirect = [], False, ""


def _paths_read_by(line: str) -> list[str]:
    paths: list[str] = []
    workdir = ""
    loops: dict[str, list[str]] = {}
    captured = False
    for words, _ in _simple_commands(line):
        # The agent does not get to see what goes into a variable: `x=$(cat …)`.
        unseen, captured = captured, bool(words and _CAPTURE_RE.fullmatch(words[-1]))
        if unseen:
            continue
        if words[0:1] == ["for"] and words[2:3] == ["in"]:
            values = [v for word in words[3:] for v in _expand(word, loops)]
            loops[words[1]] = [value for value in values if "$" not in value]
            continue
        if words[0:1] == ["cd"] and len(words) > 1:
            workdir = posixpath.join(workdir, words[1])
            continue
        # The reader need not come first: `xargs cat …`, "`cat …`".
        names = [posixpath.basename(word.lstrip("`")) for word in words]
        reader = next((i for i, name in enumerate(names) if name in _READERS), None)
        if reader is None:
            continue
        paths.extend(
            posixpath.normpath(posixpath.join(workdir, path))
            for word in words[reader + 1 :]
            for path in _expand(word.rstrip("`"), loops)
        )
    return paths


def _expand(word: str, loops: dict[str, list[str]]) -> list[str]:
    """Return all that *word* stands for, given the values of loop variables,
    and with brace lists such as ``{a,b}`` written out."""
    for match in _EXPANSION_RE.finditer(word):
        plain, braced, choices = match.groups()
        values = choices.split(",") if choices else loops.get(plain or braced)
        if values:
            head, tail = word[: match.start()], word[match.end() :]
            return [w for value in values for w in _expand(head + value + tail, loops)]
    return [word]
