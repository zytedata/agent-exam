==========
agent-exam
==========

agent-exam grades agent skills and MCP servers. You give it a library of skills,
an MCP server or both, and a set of YAML tasks; it runs each task against a real
agent CLI — Claude Code, Codex CLI, Copilot CLI or OpenCode — and reports
per-assertion verdicts alongside cost, token and wall-time metrics.

Use it to check that agents pick the right skill or tool for a request, use it
correctly and get the job done.

The harnesses run as subprocesses against your existing subscription or login,
so no pay-per-token API key is involved.

Why evals
=========

A skill is a prompt, and so is much of an MCP server: agents choose its tools by
their names and descriptions, fill in arguments by the schemas, and go on from
whatever the calls return. You cannot develop either if you cannot tell whether
it is getting better or worse. Without evals you tweak a :file:`SKILL.md` or a
tool description, the case in front of you starts working, and you ship —
without knowing whether you broke three other cases, whether the skill still
triggers or the tool is still called on the right prompts, or whether the new
phrasing doubled token cost.

Manual dogfooding catches the loud failures and misses everything else. Agent
behavior is non-deterministic, so one good run is not a green light, and "feels
worse after my edit" is not a regression report. The moment you start changing
skills or tools based on real user feedback, you need a frozen set of tasks you
can re-run on every change and read the diff off.

The tests of an MCP server do not cover this. They tell that a call returns the
right thing, not that an agent makes the call, gets its arguments right, or
understands what comes back.

Evals also encode what "good" means. Two people reading the same
:file:`SKILL.md`, or the same tool description, often disagree about edge-case
behavior; a task that fails on the disputed case forces the question into the
open.

Cross-harness portability adds another reason. "I tested it in Claude Code"
tells you nothing about how the skill or the server does in Codex CLI, with
another model and other native tools to compete with. The only realistic way to
keep them portable is to run the same task suite on every harness you care about
and compare the results.

The cost of evals is upfront — writing them, maintaining them. The benefits
compound: every regression caught automatically, every model swap shipped in a
day, every "did this prompt change save tokens?" question answered concretely.

Intended use
============

Interactive development of skills and MCP servers: edit a skill or a tool
description, run the relevant suite or a single task, read the report, iterate.
Automating runs against subscription-backed CLIs may stretch a harness's terms,
and LLM evals are slow and expensive enough that running every suite on every
change buys little extra signal.

.. toctree::
   :caption: Getting started
   :hidden:

   quick-start
   concepts
   workflows

.. toctree::
   :caption: Design
   :hidden:

   design/suite-design
   design/triggers
   design/mcp-servers
   design/network
   design/judges

.. toctree::
   :caption: Reference
   :hidden:

   reference/cli
   reference/task-yaml
   reference/config-yaml
   reference/file-layout

.. toctree::
   :caption: All the rest
   :hidden:

   changelog

:doc:`quick-start`
    Install, wire :file:`evals/` into the repo of your skills or MCP server, run
    a task, read the report.

:doc:`concepts`
    Suite, task, case, assertion, fixture, run, attempt, harness, transcript,
    verdict.

:doc:`workflows`
    Adding evals, triaging failures, rescoring, acting on metric drift.

:doc:`design/suite-design`
    What good looks like: sizing, coverage, prompt realism, task clarity.

:doc:`design/triggers`
    Testing whether the right skill fires, or the right MCP tool is called, for
    a prompt.

:doc:`design/mcp-servers`
    Tool selection, arguments, results, errors, and whether the server is worth
    having.

:doc:`design/network`
    Environment, concurrency and per-harness permission settings.

:doc:`design/judges`
    What ``judge:`` and ``judge_agent:`` see, and what good criteria look like.

:doc:`reference/cli`
    Every subcommand and flag.

:doc:`reference/task-yaml`
    The complete task schema.

:doc:`reference/config-yaml`
    Every :file:`evals/config.yaml` field.

:doc:`reference/file-layout`
    What lives on disk, in and out.
