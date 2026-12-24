=============
Trigger tasks
=============

A *trigger task* tests what the agent reaches for given a natural-language
prompt, separately from whether it then does the job. Its target is one of:

- a **skill**: does the right one fire? What is under test is the skill's
  description.
- an **MCP tool**: is the right one called? What is under test is the name and
  the description of the tool, next to those of all the others.

The runner stops the agent as soon as the decision is made. For a skill, that is
one short turn without skill execution. For a tool it takes a bit longer, see
:ref:`tool-triggers`.

Per prompt that is cheap, but a trigger task is many prompts times many attempts,
and sweeps add up. The :ref:`batched, cache-friendly dispatch
<trigger-dispatch>` keeps the aggregate manageable; do not assume "trigger"
means "free".

Trigger tasks use a **batched format**: one task per skill or tool, containing
many short prompts, some marked should-trigger and some should-not. Each prompt
is a *case*. That is more compact than one task per case, since the cases share
most of their context — just a prompt and the expectation.

What needs a trigger task
=========================

The general question is who is expected to make the choice. If a user's prompt
is what should lead to the skill or the tool, you want positive and negative
coverage.

Not every skill is meant to be triggered by a user prompt. Some are
**implementation details** invoked by other skills. For those:

- **Skip positive cases entirely** — no realistic user prompt should make them
  fire on their own.
- **Write a trigger task with negative cases only** if there is a risk of
  accidental triggering: prompts that look adjacent to the skill's domain should
  not fire it.
- Or skip the trigger task altogether if the skill is unambiguous and unlikely to
  be confused with anything user-facing.

Not every MCP tool needs one either. A positive case is graded on the *first*
MCP call, so it only suits tools that a request leads to directly. For one that
is called with the results of another, such as an ``update_ticket`` that needs an
id from ``search_tickets``, use ``mcp_tool_called`` in an execute task. Of the
rest, cover those that agents could confuse with another tool of the server, a
tool of another server or a native one.

Format
======

For a skill:

.. code-block:: yaml

    # evals/suites/github-release/tasks/trigger.yaml
    kind: trigger
    skill: github-release   # the skill expected to fire (or not)

    positive:
      # Cutting a release
      - Cut a release for this repo.
      - Ship v2.1 and publish the release notes.
      # Drafts
      - Which releases are still in draft?
      - Publish the draft release for 2.0.
      # Assets
      - Attach the built wheel to the latest GitHub release.

    negative:
      # Local git, not GitHub releases
      - Tag this commit as v2.1 and push the tag.
      - What changed since the last tag?
      # Changelog authoring (a different skill)
      - Write the changelog entry for this pull request.
      # Domain-overlap distractor
      - How do GitHub release assets differ from artifacts?

For an :ref:`MCP server's <mcp-servers>` tool, with ``mcp_tool:`` in place of
``skill:``:

.. code-block:: yaml

    # evals/suites/tickets/tasks/trigger-search.yaml
    kind: trigger
    mcp_tool: search_tickets   # the tool expected to be called (or not)

    positive:
      - has anyone reported the login page being slow?
      - which tickets do we have about the export button?

    negative:
      # Another tool of the server, count_tickets
      - how many tickets are open right now?
      # Domain-overlap distractor
      - how should I word a bug report so that it gets picked up?

If several servers have a tool of that name, tell which one is meant with
``mcp_tool: {server: tickets, tool: search_tickets}``.

Each list entry is a plain string prompt. Per-case structural overrides such as
a fixture or a timeout are not supported; split into separate tasks if you need
different setup.

A top-level ``setup.fixture:`` is allowed and applies to every case. It is
useful when a skill's description tells the agent to read a file before
deciding to fire — reads are exempt from the routing early-kill. Trigger tasks
with a fixture forfeit the :ref:`shared-cwd cache win <trigger-dispatch>`.

.. code-block:: yaml

    kind: trigger
    skill: github-release
    setup:
      fixture: repo-with-changelog
    positive:
      - Ship it.
      - Cut the release.

Harness blocks work the same as on execute tasks; see
:ref:`harness-specific-blocks`.

Run trigger tasks with ``-k 3`` or higher when checking for routing flakiness —
the default ``k=1`` gives one shot per prompt and can miss that a skill fires,
or a tool is called, only nine times out of ten. During rapid iteration ``k=1``
is fine as a smoke test.

**Coverage target** for skills and tools that get a trigger task: three to five
positive and three to five negative cases is a reasonable starting point. Grow
when triggering bugs actually appear, not pre-emptively. skill-creator's anchor
of eight to ten of each is reasonable once you are already hitting triggering
ambiguities.

The negatives are the valuable part — they tune description precision. Do
*not* use obviously irrelevant negatives ("what's the weather?"); they never
trigger and teach the description nothing. Save the negative slots for
near-misses that share real domain language.

.. _tool-triggers:

How tool cases differ
=====================

Cases with an ``mcp_tool`` target fan out like those with a ``skill`` target, but
are graded with ``first_mcp_tool`` and ``mcp_tool_not_called``.

**When a case ends.** Positive cases are about which tool the agent picks, so the
first MCP call cuts the attempt whichever tool it is, and a case that reaches for
another tool first fails — the counterpart of grading skills on
``first_skill``. Native tools are ignored throughout: an agent greps and reads
before deciding, and cutting on that would settle every case before the routing
decision is observable. For a negative case even an MCP call decides nothing —
the agent can call one tool and still reach for the target afterwards — so the
only decisive signal is the turn ending without the call.

**Tools can run.** Claude Code and Copilot CLI see a call announced before it
runs; Codex CLI cuts as it starts and OpenCode once it is over, so on those two
the tool of a positive case does run. In a negative case, any tool other than the
target runs on every harness: a prompt to close a ticket does close it. Have the
server work on data that this cannot hurt, and use records that no other task
relies on.

**Fair negative cases.** A negative case fails if the target is called at any
point of the turn, so it has to be a request for which that would be wrong.
"Close TCK-40, the fix went out" is not one for ``search_tickets``: an agent that
looks the ticket up first is only being careful.

**Timeouts.** Tool cases get the whole ``default_task_timeout_seconds`` rather
than the 60-second trigger default. That default assumes a skill fires
immediately; here the agent looks around first, and an ``npx``-booted stdio
server can spend a good part of a minute just starting.

Author bias is a real problem
=============================

Twenty prompts from one author tend to look alike. A trigger suite biased that
way passes when the description matches the author's style and misses
descriptions that do not. Counter-measures, in order of preference:

- **Source from real transcripts** — your own sessions, user reports, support
  tickets. Highest signal, and not biased towards the eval author.
- **Have a second author review** the trigger task and add cases. Fresh
  phrasings catch what the original normalized away.
- **Use LLM-generated variants** of seed prompts as a starting point. They have
  biases of their own, so treat the output as a candidate list.

None of these is mandatory. Just know that "prompts I wrote in 20 minutes" is a
thin sample of how users actually phrase requests.

.. _trigger-dispatch:

How the framework runs them
===========================

Trigger tasks get three optimizations on top of the normal attempt loop. They
are transparent — nothing to configure — but knowing they exist explains some
otherwise surprising behavior.

**Early termination scoped to the routing decision.** Positive cases kill the
agent the moment it invokes a skill, be it the target or another one: they are
graded on the first skill to fire. Negative cases kill as soon as the routing
is observably elsewhere: either the agent reaches for a non-skill tool, or its
first turn ends with no skill fired. On Claude Code, ``Read`` is exempt,
because some skills inspect files before routing; on Codex CLI, so are shell
commands that only read files. Codex CLI exposes skill use as an announcement
and a read of :file:`.agents/skills/<name>/SKILL.md`, and agent-exam uses those
stream signals for the same early kill. Either way the skill body
normally does not execute, and you pay for one short routing turn. The negative
half of this is a skill-target optimization: with an ``mcp_tool`` target,
positives cut on the first MCP call and negatives run the turn out.

**Shared working directory across attempts, for trigger tasks with a skill
target and no fixture.** All of their attempts in a run share one working
directory. Claude Code embeds the working-directory path in its system prompt, so
a shared directory means a shared cache prefix and a sharp drop in input cost.
Tasks with a fixture need isolation, and with an ``mcp_tool`` target the agent has
the time to leave files behind. Those get a per-attempt directory like execute
tasks, forfeiting the cache win.

**Batched dispatch in runs of nothing but those.** The runner dispatches the
first attempt of every case as a single parallel batch, and waits for it before
starting all the others. Across cases both batches fan out fully; within a
case, the later attempts hit the cache the first one populated. This is skipped
for runs with any other task, whose own path kills the shared prefix.
