===========
File layout
===========

Where things live on disk, both the inputs you write and the outputs runs
produce.

Inputs
======

agent-exam finds the project root by walking up from the current directory to
the nearest :file:`pyproject.toml`, and reads its suites from :file:`evals/`
next to it. Point it somewhere else with ``evals_dir``:

.. code-block:: toml

    [tool.agent-exam]
    evals_dir = "qa/evals"

.. code-block:: text

    evals/
      config.yaml                 # default harness, judge model, concurrency
                                  # groups, default timeout, skills_dirs,
                                  # mcp_servers, …
      config.local.yaml           # personal overrides — gitignored

      suites/<suite>/             # typically one per skill or MCP server
        suite.yml                 # optional suite-level config
        tasks/
          <task>.yaml             # one task per file

      fixtures/<fixture>/         # starting working directory for tasks that
        ...                       # opt in via setup.fixture

:file:`config.local.yaml` is deep-merged over :file:`config.yaml` at load time.
Dict keys merge recursively, so you only need to write what you want to
override; lists are replaced outright rather than appended. Typical uses are
changing the harness for your own runs:

.. code-block:: yaml

    # evals/config.local.yaml
    default_harness: opencode

or overriding a single key inside a provider block, or in the entry of an MCP
server, without repeating the whole block:

.. code-block:: yaml

    providers:
      claude_code:
        default_model: claude-opus-5-5
    mcp_servers:
      tickets:
        url: http://localhost:8000/mcp

Task files end in :file:`.yaml`. :file:`tasks/*.yml`, :file:`suite.yaml` and
:file:`config.yml` are rejected rather than ignored, and so are two files that
make a task of the same name: :file:`trigger-0.yaml` and the first case of :file:`trigger.yaml`.

Suites and fixtures are committed. **All fixtures live in version control** —
evals have to be reproducible across machines and team members, so fixtures
cannot be gitignored or regenerated locally. Prefer small plain-text fixtures
where that is realistic, but do not reject a large one that is genuinely needed
(a 5 MB HTML page to test how a skill handles big input, say). If repository
size becomes a problem, Git LFS is a reasonable escape hatch for the largest
files.

Fixtures are shared across suites, so give them descriptive, scoped names to
avoid collisions.

``suite.yml``
-------------

A suite may carry an optional :file:`suite.yml` declaring suite-level metadata.
A suite that evaluates an MCP server only needs one for its tags:

.. code-block:: yaml

    # evals/suites/<suite>/suite.yml
    evaluated_skills:
      - github-release
    tags:
      - expensive

``evaluated_skills``
    The skills this suite evaluates. ``--without-skill`` excludes them from the
    bundle handed to the harness. Defaults to the suite name alone.

``tags``
    Tags every task in the suite wears, on top of its own. Each must be
    declared in :file:`evals/config.yaml`; see :ref:`tags`.

Using :file:`suite.yml` is worthwhile even for a single-skill suite: it makes
the skill-to-suite mapping explicit. Use it in earnest when a suite covers
several related skills — a primary skill plus internal helpers — so the reality
check removes the full set. ``--no-skills`` ignores the field entirely and
removes every skill under ``skills_dirs``.

Outputs
=======

Each run creates one directory under :file:`evals/runs/<run-id>/`, with
timestamp-based run ids:

.. code-block:: text

    evals/runs/<run-id>/
      run.json                    # run-level metadata: timestamps, config,
                                  # whether it is incomplete. written once

      artifacts/                  # what the skill produced. frozen once the
                                  # run completes; rescoring does not touch it
        <suite>/<task>/attempt-1/
          trajectory.json         # normalized per-turn record
          raw_stream.jsonl        # the harness's own transcript
          cwd/                    # archived working tree the agent wrote
          attempt.json            # harness, model, timestamps, metrics, the
                                  # raw transcript path, and whether it ended
                                  # in a timeout or an error

      reports/                    # how the run was graded. one file per report
        2026-04-23-142300.json    # initial report — every attempt
        2026-04-23-150000.json    # rescore — only the attempts in scope

The current verdict of an attempt is the one in the newest report that has it.

``incomplete`` in :file:`run.json` is ``null`` for a run that got to its end.
For one that was cut short, it has the ``reason`` (``interrupted``,
``terminated``, or the error that ended the run), and the numbers of
``attempts_planned`` and ``attempts_finished``.

:file:`raw_stream.jsonl` is a copy of the transcript in the format of the
harness, which :file:`attempt.json` refers to as ``raw_transcript_path``. For
Claude Code, run ``claude-measure-usage <path>`` on it.

Symlinks to something within the working tree are archived as symlinks, and
what others lead to is copied.

:file:`evals/runs/` is **gitignored**: runs are your local lab notebook, not a
shared artifact. They are mostly reproducible from committed inputs and usually
fine to share, but be a little careful with transcripts — skills are written to
keep secrets out of the agent's context, and mistakes happen. Skim before
posting one externally.

Nothing prunes :file:`evals/runs/` automatically. Delete old runs when your
disk complains. They feed the per-task ``history`` view, so they stay useful
for trend analysis until then.
