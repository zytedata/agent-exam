"""Detect blocked Claude Code plugins that would contaminate eval runs.

Attempts load only project-level settings, which leaves out the plugins the
developer has enabled. One can still get in some other way: through managed
settings, a fixture's own `.claude/settings.json` or `extra_args`. If it ships
the skills under evaluation, both `<plugin>:<skill>` and the staged `<skill>`
load, and `--without-skill` can't touch the plugin's copy.
"""

from __future__ import annotations


def blocked_skills_in_listing(skill_listing_text: str, blocked: list[str]) -> list[str]:
    """Return `<plugin>:<skill>` entries from a skill_listing attachment
    whose plugin name is in `blocked`.

    The `skill_listing` attachment lists one skill per line as
    `- <name>: <description>`. Plugin-loaded skills are prefixed
    `<plugin>:<skill>`; `.claude/skills/` walk-up-loaded skills are
    unprefixed.
    """
    if not blocked or not skill_listing_text:
        return []
    blocked_set = set(blocked)
    hits: list[str] = []
    for raw_line in skill_listing_text.splitlines():
        line = raw_line.strip()
        if not line.startswith("- "):
            continue
        body = line[2:]
        # "<name>:<description>" — the name is up to the first ": ".
        name_part = body.split(":", 2)
        if len(name_part) < 2:
            continue
        # A plugin-loaded skill has a second colon: "plugin:skill: desc".
        # A bare skill has: "skill: desc" — name_part[0] is the whole name.
        if len(name_part) >= 3:
            plugin, _skill, _rest = name_part[0], name_part[1], name_part[2]
            if plugin in blocked_set:
                hits.append(f"{plugin}:{_skill}")
    return sorted(set(hits))
