"""Tests for blocked-plugin detection."""

from __future__ import annotations

from agent_exam.providers.claude_code.blocked_plugins import blocked_skills_in_listing

SAMPLE_LISTING = """\
- scrape-codegen: Generate web-poet page object code from an extraction spec
- scrape-scrapy-cloud: Scrapy Cloud deploy/schedule skill
- skill-creator:skill-creator: Create new skills, modify existing ones
- claude-md-management:claude-md-improver: Audit CLAUDE.md files
- scraping-agent:scrape-codegen: Overrides the staged copy — bad news
"""


def test_finds_blocked_prefixed_skills():
    hits = blocked_skills_in_listing(SAMPLE_LISTING, ["scraping-agent"])
    assert hits == ["scraping-agent:scrape-codegen"]


def test_ignores_unprefixed_skills():
    """Skills without `<plugin>:` prefix are our staged ones — always fine."""
    assert blocked_skills_in_listing(SAMPLE_LISTING, ["scrape-codegen"]) == []


def test_finds_multiple_plugins():
    hits = blocked_skills_in_listing(
        SAMPLE_LISTING, ["scraping-agent", "skill-creator"]
    )
    assert hits == [
        "scraping-agent:scrape-codegen",
        "skill-creator:skill-creator",
    ]


def test_empty_blocklist_short_circuits():
    assert blocked_skills_in_listing(SAMPLE_LISTING, []) == []


def test_empty_listing():
    assert blocked_skills_in_listing("", ["x"]) == []
