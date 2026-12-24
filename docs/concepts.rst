========
Concepts
========

A short tour of the vocabulary used throughout the rest of this guide.

Suites
======

A **suite** is a collection of evaluation tasks, typically for one skill or one
MCP server. Each suite is a directory under :file:`evals/suites/<name>/`,
conventionally named after the skill or the server it evaluates.

What a suite evaluates is available to the agent in every attempt. **Skills** are
staged from the ``skills_dirs`` of :file:`evals/config.yaml`, :file:`skills/` by
default, and **MCP servers** are attached if they are declared under
``mcp_servers`` in the same file. A project needs one or the other, and can have
both.

Tasks
=====

A **task** is one test, defined as a YAML file under the suite's
:file:`tasks/` directory. A task has:

- A **kind** — either ``execute`` (run the agent to the end and grade the
  outcome) or ``trigger`` (stop at the first skill invocation or MCP tool call,
  and only check that it is the right one).

- A **prompt** — what the agent is asked to do. A trigger task has many instead,
  the prompts that should and those that should not lead to its skill or tool.
  Each of them is a **case**, run and reported on its own.

- A list of **assertions** — checks on what the agent did and what it produced.
  They can look at the response text, the transcript (which tools were called,
  in what order, with what arguments) and the working directory the agent wrote
  to. Two families: *deterministic* (``skill_invoked``, ``mcp_tool_called``,
  ``file_exists``, ``no_permission_errors``, …) and *judge* (a free-form
  criterion graded by an LLM — ``judge`` for transcript-only, ``judge_agent``
  for criteria that need to read the working directory).

- An optional **fixture** — a directory under :file:`evals/fixtures/` copied
  into the attempt's working directory before the agent starts. Reusable across
  tasks.

Runs and attempts
=================

A **run** is one invocation of ``agent-exam``. A run executes one or more tasks
— a single task with ``<suite>::<task>``, a whole suite with ``<suite>``, every
suite with ``*``. For each task, and each case of a trigger task, it produces one
or more **attempts**: ``-k 3`` makes three of them to expose non-determinism. Run
artifacts land under :file:`evals/runs/<run-id>/`.

The runtime that actually runs the agent is the **harness** — Claude Code,
Codex CLI, Copilot CLI or OpenCode. agent-exam stages the same skills into each
harness's project-skill discovery path, attaches the same MCP servers in the way
that harness configures them, and normalizes the resulting transcript. You will
see the word *provider* in ``--provider`` and in a few literal YAML and config
keys; that is the internal name for the adapter that talks to a harness, so read
it as "harness".

Each attempt saves two things:

- A **transcript** — the per-turn record of what happened: user and assistant
  turns, tool calls, tool results. Stored in a normalized form so assertions
  and judges work the same on every harness, alongside a path to the harness's
  raw form. A few literal names, such as :file:`trajectory.json` and
  ``include_trajectory``, call it a *trajectory*.

- The **working directory** — the filesystem state the agent wrote to during
  the attempt, archived as-is. This is what ``file_exists`` and
  ``file_contains`` assertions read from.

Eval results
============

Each attempt ends with a **verdict**: ``pass``, ``fail``, ``timeout``, ``error``,
``known_issue`` or ``unexpected_pass``. The full results of a run — the verdicts
of its attempts and of every assertion — land in JSON under
:file:`evals/runs/<run-id>/reports/`.

Two of them are worth calling out:

``known_issue``
    Marks an assertion, or a whole task, as expected to fail today — a known
    bug you have not fixed yet. It does not gate the suite. See
    :ref:`assertion-meta-fields`.

``unexpected_pass``
    A task marked as a ``known_issue`` passed; a hint that the annotation can be
    removed. Informational. When only an assertion is marked, that assertion is
    shown as ``[UNEXPECTED-PASS]`` instead.
