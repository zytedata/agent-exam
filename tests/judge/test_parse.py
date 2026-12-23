from __future__ import annotations

import pytest

from agent_exam.judge.parse import parse_verdict, verdict_passes


def test_canonical_yes():
    v, r = parse_verdict("Reasoning here.\nVERDICT: YES")
    assert v == "YES"
    assert r == "Reasoning here."


def test_canonical_no():
    v, _r = parse_verdict("Did not work.\nVERDICT: NO")
    assert v == "NO"


def test_canonical_unclear():
    v, _r = parse_verdict("Not sure.\nVERDICT: UNCLEAR")
    assert v == "UNCLEAR"


def test_extra_whitespace():
    v, _ = parse_verdict("ok\n  VERDICT  :   YES  \n\n")
    assert v == "YES"


def test_case_insensitive():
    v, _ = parse_verdict("ok\nverdict: yes")
    assert v == "YES"


def test_missing_verdict_is_told_from_a_stated_unclear():
    v, r = parse_verdict("Just some text, no verdict marker here.")
    assert v is None
    assert "Just some text" in r


def test_empty_response():
    v, _r = parse_verdict("")
    assert v is None


def test_multiline_reasoning_preserved():
    v, r = parse_verdict("Line 1.\nLine 2.\nLine 3.\nVERDICT: YES")
    assert v == "YES"
    assert r == "Line 1.\nLine 2.\nLine 3."


def test_verdict_followed_by_trailing_paragraph():
    # Judges sometimes state the verdict then keep writing a summary; the
    # verdict must still be honoured rather than falling back to UNCLEAR.
    v, r = parse_verdict("Reasoning.\nVERDICT: YES\n\nA concluding paragraph.")
    assert v == "YES"
    assert "A concluding paragraph." not in r


def test_last_verdict_wins():
    # If a response contains more than one VERDICT marker, the last one is
    # the judge's final answer.
    v, _ = parse_verdict("VERDICT: NO\nOn reflection...\nVERDICT: YES")
    assert v == "YES"


@pytest.mark.parametrize("suffix", ["", ".", " ", "!"])
def test_trailing_noise_tolerated(suffix: str):
    v, _ = parse_verdict(f"reason\nVERDICT: YES{suffix}")
    assert v == "YES"


@pytest.mark.parametrize(
    "line",
    [
        "**VERDICT:** YES",
        "**VERDICT**: YES",
        "VERDICT: **YES**",
        "**VERDICT: YES**",
        "`VERDICT: YES`",
        "## VERDICT: YES",
        "VERDICT: YES - the file is there",
    ],
)
def test_markdown_around_the_verdict(line: str):
    assert parse_verdict(f"reason\n{line}") == ("YES", "reason")


@pytest.mark.parametrize(
    "line",
    [
        "VERDICT: YES | NO | UNCLEAR",
        "**VERDICT:** YES / NO / UNCLEAR",
        "(as asked: VERDICT: YES | NO | UNCLEAR)",
        "The agent wrote VERDICT: YES into the file itself.",
        "> VERDICT: YES",
        "VERDICT: YESTERDAY",
    ],
)
def test_not_the_judges_own_verdict(line: str):
    assert parse_verdict(f"reason\n{line}")[0] is None
    # Whichever side of it the actual verdict is on.
    assert parse_verdict(f"VERDICT: NO\n{line}")[0] == "NO"
    assert parse_verdict(f"{line}\nVERDICT: NO")[0] == "NO"


@pytest.mark.parametrize(
    ("verdict", "pass_on", "expected"),
    [
        ("YES", ["YES"], True),
        ("YES", ["yes"], True),
        ("YES", [" y "], True),
        ("UNCLEAR", ["YES", "un"], True),
        ("NO", ["YES"], False),
        ("YES", ["YES!"], False),
        ("NO", ["", " "], False),
        ("NO", [], False),
    ],
)
def test_pass_on_is_a_case_insensitive_prefix_match(verdict, pass_on, expected):
    assert verdict_passes(verdict, pass_on) is expected
