from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Iterable

Verdict = Literal["YES", "NO", "UNCLEAR"]

# A verdict opens its line, so that one quoted within a sentence is not taken
# for the judge's own, and is not the start of the `YES | NO | UNCLEAR` list of
# the prompt's template.
_VERDICT_RE = re.compile(
    r"[\s#]*VERDICT\s*:\s*(YES|NO|UNCLEAR)\b(?!\s*[|/])", re.IGNORECASE
)
_MARKDOWN_EMPHASIS = str.maketrans("", "", "*_`")


def parse_verdict(response: str) -> tuple[Verdict | None, str]:
    """Parse a judge response into (verdict, reasoning).

    - Looks for the *last* line with a `VERDICT:` marker. Judges are
      asked to put the verdict on the final line, but they sometimes state it
      mid-response and then keep writing (a trailing summary paragraph); taking
      the last match honours the intended verdict instead of losing it
      because a prose line came after it.
    - Everything before that line is reasoning (whitespace-trimmed).
    - If there is no such line, the verdict is None and the reasoning is the
      raw response (for debugging).
    """
    lines = response.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        match = _VERDICT_RE.match(lines[i].translate(_MARKDOWN_EMPHASIS))
        if match:
            verdict: Verdict = match.group(1).upper()  # type: ignore[assignment]
            reasoning = "\n".join(lines[:i]).strip()
            return verdict, reasoning

    return None, response.strip()


def verdict_passes(verdict: Verdict, pass_on: Iterable[str]) -> bool:
    """Whether *verdict* starts with an entry of *pass_on*, in any case."""
    prefixes = (entry.strip().upper() for entry in pass_on)
    return verdict.startswith(tuple(p for p in prefixes if p))
