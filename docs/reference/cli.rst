=============
CLI reference
=============

Every ``agent-exam`` subcommand and its flags. Run any of them with ``--help``
for the same information inline.

Conventions
===========

Suite spec
    ``<suite>`` runs every task in the suite. ``<suite>::<task>`` runs one
    task. ``<suite>::<task>::<n>`` runs a single fanned-out trigger case
    (0-based, positives first and then negatives — the ``<task>-<n>`` shown in
    reports). A suite of ``*`` stands for every suite that matches, so ``*``
    alone runs everything and ``*::trigger`` runs the trigger task of every
    suite that has one.

Run-id aliases
    ``show``, ``diff`` and ``rescore`` all accept ``latest`` (the most recent
    run) and ``prev`` (the one before it) in place of a run id. A run that was
    killed before it wrote its :file:`run.json` does not count for either.

A bare ``agent-exam`` prints help. A first positional argument that is not a
reserved verb is treated as a suite spec and dispatched to ``run``, so
``agent-exam my-suite`` and ``agent-exam run my-suite`` are the same thing.

``run`` — execute tasks
=======================

.. code-block:: bash

    agent-exam <suite>                      # one suite, k=1, default model
    agent-exam <suite>::<task>              # one specific task
    agent-exam suite-a suite-b::task-x      # several specs at once
    agent-exam '*'                          # every suite

``--provider <name>``
    Harness to invoke. Defaults to ``default_harness`` in
    :file:`evals/config.yaml`. One of ``claude_code``, ``codex_cli``,
    ``copilot_cli``, ``opencode`` or ``dummy``.

``--model <id>``
    Model id, or an alias declared in ``model_aliases``. Defaults to the
    harness's ``default_model``.

``-k <int>``
    Attempts per task, or per case of a trigger task. At least 1, which is the
    default.

``-n <int>``
    Parallelism cap. Defaults to 10; use ``-n 1`` for a fully serial run.

``--without-skill``
    Reality-check mode: run the suite without staging the skills it evaluates.
    Defaults to ``-k 1``, skips trigger tasks, and exits 0
    whatever the assertions say. The skills to exclude come from
    ``evaluated_skills`` in :file:`suite.yml`, or the suite name when that file
    is absent. Refused when ``skills_dirs`` has none of them, since the run
    would be a normal one.

``--no-skills``
    Reality-check mode with *every* skill removed, not just the suite's, so the
    harness runs as a plain agent. Same semantics otherwise, and also refused when
    there are no skills to remove. Mutually exclusive with ``--without-skill``.

``--no-mcp``
    Reality-check mode with the skills in place but no MCP server attached, so
    what the servers were doing for the suite shows up as the difference. Skips
    trigger tasks with an ``mcp_tool`` target, which have no MCP call left to
    make. ``mcp_tool_called`` and ``first_mcp_tool`` assertions of the other
    tasks fail.
    Exits 0 whatever the assertions say. Refused when no server is declared,
    and mutually exclusive with the two above — a run that withholds both
    cannot say which of the two the difference is down to.

``--no-triggers``
    Skip ``kind: trigger`` tasks and run only execute tasks. Implied by the two
    skill-withholding modes; pass it explicitly on a normal run to produce a
    with-skill run over the same task set for comparison.

``--tag <name>``
    Include the tasks wearing a tag configured ``exclude_by_default``.
    Repeatable.

``--exclude-tag <name>``
    Drop the tasks wearing ``<name>``, whether or not the tag is excluded by
    default. Repeatable, and it applies to every spec, including a task named
    on the command line.

``--all-tags``
    Lift every default exclusion at once. ``--exclude-tag`` still applies.

A run skips the tasks wearing a tag configured ``exclude_by_default`` in
:file:`evals/config.yaml`, the more narrowly it asked the less of that applies —
see :ref:`tags` for the three cases. The header line reports what was skipped,
and so does ``config.tasks_excluded_by_tag`` in the run's :file:`run.json`.

.. _run-exit-codes:

Exit codes
----------

.. list-table::
   :header-rows: 1

   * - Code
     - Meaning
   * - 0
     - Every attempt passed, not counting known issues. In a reality check: none
       ended as ``error``.
   * - 1
     - An attempt ended as ``fail``, ``timeout`` or ``error``. In a reality
       check, only an ``error`` counts.
   * - 2
     - The run could not start, or could not go on.
   * - 3
     - The rate limit of the harness or the judge did not lift.
   * - 130
     - Interrupted with Ctrl-C.
   * - 143
     - Terminated with SIGTERM.

An attempt that breaks down — the harness crashes, an MCP server or its token
endpoint is down — is an ``error``, and the others go on.

A run that is cut short, with one of the last four codes, stops the agents it
has started and still writes the report of the attempts that finished.
``incomplete`` in its :file:`run.json` says so. Agents get two seconds to exit
by themselves; press Ctrl-C again to not wait for them.

``runs`` — list recent runs
===========================

.. code-block:: bash

    agent-exam runs

One row per run, newest first: run id, age, mode (``run``, ``without-skill``,
``no-skills`` or ``no-mcp``), the pass/fail/known-issue/timeout tally, total
cost and duration. A run that was cut short, by an interrupt or an exhausted
rate limit, has the number of attempts it finished next to its duration;
``incomplete`` in its :file:`run.json` holds the reason.

``--limit <int>``
    Maximum rows to show. Defaults to 20.

``show`` — inspect a run or attempt
===================================

.. code-block:: bash

    agent-exam show <run-id>                                    # run summary
    agent-exam show latest                                      # most recent
    agent-exam show <run-id>::<suite>                           # suite summary
    agent-exam show <run-id>::<suite>::<task>                   # every attempt
    agent-exam show <run-id>::<suite>::<task>::attempt-2        # one attempt

The spec defaults to ``latest``.

The summary table includes a ``Δ vs prev`` column comparing each attempt to the
same attempt in the last run that had the task, in the same mode and on the same
harness and model; it is empty when there is none. The per-task view prints each
assertion's verdict and reason, judge reasoning inline, and the path to the raw
harness transcript.

``--report <timestamp>``
    Show only what is in one report file, instead of the latest verdict of each
    attempt. Useful after ``rescore`` has written new reports.

``--no-issues``
    Do not list problematic tool calls (permission denials, rejections,
    errors).

``history`` — task trends across runs
=====================================

.. code-block:: bash

    agent-exam history <suite>::<task>    # this task's attempts, per run
    agent-exam history <suite>            # all tasks in the suite, per run

One row per run, newest first. For a task, that is the harness and model, how
many attempts passed, the assertions each of them passed, and the median cost,
wall time and peak context of the attempts, with their range when they differ.
``Δ vs prev`` highlights where a median moved since the last run in the same
mode, on the same harness and model. For a suite, it is how many attempts
passed, their total cost and their highest wall time and peak context. For
trends across every suite, use ``runs``.

Attempts that ended as ``known_issue`` or ``unexpected_pass`` are counted apart,
as ``+N known``.

``--limit <int>``
    Maximum rows to show. Defaults to 10.

``--all``
    Show every run that graded this scope, ignoring ``--limit``.

``diff`` — compare two runs
===========================

.. code-block:: bash

    agent-exam diff <run-a> <run-b>
    agent-exam diff prev latest

A text diff of verdict changes, metric deltas and grader changes. Attempts that
only one of the runs has are listed as not compared. A warning says when the
runs differ in mode, harness or model, which can explain a change as well as the
skill does.

``--report-a <timestamp>`` / ``--report-b <timestamp>``
    Pick a specific report within each run.

``--scope <spec>``
    Restrict the comparison to ``<suite>`` or ``<suite>::<task>``.

``show``, ``history`` and ``diff`` point out deltas above hard thresholds (±15%
cost, ±20% peak context, ±25% wall) even when assertions pass.

.. _cli-rescore:

``rescore`` — re-grade archived attempts
========================================

.. code-block:: bash

    agent-exam rescore <run-id>                     # whole run
    agent-exam rescore <run-id>::<suite>            # one suite
    agent-exam rescore latest::<suite>::<task>      # one task

Re-grades archived attempts against the *current* assertion definitions,
without invoking the skill again. Each rescore writes a new
:file:`reports/<timestamp>.json` alongside the original, with the attempts in
scope. ``runs``, ``show``, ``history`` and ``diff`` go by the newest verdict of
each attempt, so rescoring one task leaves the others as they were; the
``--report`` flags of ``show`` and ``diff`` reach a single report.

- An attempt that timed out or broke down keeps its ``timeout`` or ``error``:
  there is no finished work to grade.
- An attempt that cannot be graded, because its archive is incomplete or a judge
  call failed, becomes an ``error``, and the others are still graded.
- A trigger case is found in the task file by its prompt, so reordering the
  prompts is fine. A case whose prompt is gone is skipped, with a notice.

The exit code is that of ``run``: ``1`` when an attempt failed, not counting
known issues, and ``0`` for a reality-check run whatever its verdicts.

What replay costs:

- Deterministic assertions are pure functions of the archived state, so they
  are free.
- Judge assertions need an LLM call per judge per attempt in scope, but
  verdicts are cached per run on everything the judge goes by: its whole prompt
  — the criterion, the response and the transcript — with the harness and model
  it runs on, and for ``judge_agent`` the working directory. Unchanged judges
  are cache hits, so rescoring after changing one criterion only pays for that
  criterion, even when you rescore the whole run. A judge that did not state a
  verdict is asked again.

Rescoring works on reality-check runs too.

``mcp login`` — log in to an MCP server
=======================================

.. code-block:: bash

    agent-exam mcp login <server>

Runs the browser login of the server named under ``mcp_servers`` in
:file:`evals/config.yaml` and stores the resulting login in
:file:`~/.config/agent-exam/mcp-oauth.json`, keyed by server URL, for runs to
refresh unattended. The command prints the login URL and opens it in the
browser; the authorization server sends the browser back to a listener on
``localhost``, and the command waits up to five minutes for that. See
:ref:`mcp-servers` for the ``oauth`` block that selects this flow.

``doctor`` — preflight checks
=============================

.. code-block:: bash

    agent-exam doctor              # full checks
    agent-exam doctor --no-llm     # no token cost

Verifies the project root, the config, harness auth and the judge model, and
makes a real round-trip call to confirm the harness is reachable and replies,
using the judge model. When ``judge.provider`` puts the judge on another
harness, that one is checked and called too. Run it first after installing.

It also validates every suite statically: each task's YAML parses, every
assertion's type and config are well formed, and every referenced fixture
exists on disk. The runner makes the same call and aborts before spending
tokens when a suite fails it.

Where trigger tasks target MCP tools, doctor asks each server the tasks attach
for its tools and checks that every target is among them, so a misspelled
``mcp_tool:`` shows up here rather than as every positive case failing. A
server that cannot be asked, or that lists no tools, is a warning, and the
targets it may serve go unchecked. So is a missing target of a task with
``setup.env``, as a server may offer other tools with it. The runner makes the
same check before it starts.

If ``pre_run_hook`` is configured in :file:`pyproject.toml`, doctor invokes it
the same way the runner does, which is what projects that build their skills on
demand need. A "skills available" check then reports how many skills were
discovered across the configured ``skills_dirs``; it fails when the hook ran
but produced none, and warns when no ``skills_dirs`` are configured at all.

``--no-llm``
    Skip only the round-trip probe. Everything else still runs, so this is the
    cheap, fast form: no token cost, exit ``0`` or ``2`` for pass or fail.

``--provider <name>``
    Harness to check. Defaults to ``default_harness``.
