=======
Changes
=======

0.3.1 (unreleased)
==================

Some fixes change how runs are graded: an eval that passed because of a bug may
now fail, and token, context and cost numbers may differ from those of earlier
runs.

Requirements
------------

-   Dropped support for Python 3.10, which no longer gets security fixes.

-   Added support for Python 3.15.

-   New dependencies: ``anyio``, ``httpx2`` and ``mcp``. ``pydantic`` 2.12 or
    later is now required. As ``mcp`` has to be 2.2.0 or later, agent-exam can no
    longer be installed in the same environment as a project that needs
    ``mcp`` 1.x.

All harnesses
-------------

-   Commands an agent leaves running are stopped along with it, unless they have
    moved out of the working directory, and an agent stops if ``agent-exam``
    itself dies.

-   Agents no longer read the standard input of ``agent-exam``, and all of them
    get their prompt through their own, so that long prompts and prompts that
    start with a dash work.

-   A used-up plan ends the run with exit code 3 on Codex CLI and OpenCode too,
    and rate limits are retried on every harness.

-   A run that is cut short, by Ctrl+C or a used-up plan, reports the attempts
    it finished. ``runs`` and ``show`` tell how far it got, and ``incomplete``
    in :file:`run.json` why it stopped. A ``SIGTERM`` now does the same as
    Ctrl+C, with exit status 143.

-   After Ctrl+C, agents get up to two seconds to stop what they started. A
    second Ctrl+C stops them at once.

-   An attempt that breaks down is reported as an error, and the others still
    run. The exit status is then 1, also with ``--without-skill``,
    ``--no-skills`` and ``--no-mcp``.

-   A session retried because of a rate limit starts in a clean directory.

-   ``--without-skill`` and ``--no-skills`` are refused if there is no skill to
    withhold, and so is any run with a directory in ``skills_dirs`` that does not
    exist.

-   A run that fails to start no longer leaves a directory behind, which
    ``latest`` then referred to.

-   Trigger cases for MCP tools no longer share a working directory, and
    ``PWD`` and ``OLDPWD`` no longer tell agents where ``agent-exam`` was
    started.

-   Symlinks that an agent makes within its working directory are archived.

Configuration
-------------

-   These mistakes, which had no effect or caused a traceback, are now reported:

    -   unknown harnesses under ``providers`` and unknown keys in
        ``[tool.agent-exam]``,

    -   an ``oauth`` key with nothing after it,

    -   a concurrency group of less than 1, and ``-k`` with less than 1,

    -   files named :file:`tasks/*.yml`, :file:`suite.yaml` or
        :file:`config.yml`, which are not read,

    -   two files that make a task of the same name,

    -   invalid YAML or TOML.

-   ``default_model`` can be an alias from ``model_aliases``.

-   ``known_issue`` works in trigger files, as documented.

-   Booleans in ``setup.env`` reach the agent as ``true`` and ``false``.

-   ``*`` leaves out the tasks that their tags exclude by default also when
    there is a single suite, and ``*::<task>`` includes them, as naming a task
    does.

MCP servers
-----------

-   ``doctor`` and the runner now check that the tools ``kind: trigger``
    tasks target exist, by asking each MCP server the tasks attach for its
    tools. A target no attached server serves is a FAIL, with the closest
    names suggested, and a run refuses to start on one; a server that cannot
    be asked is a warning, and the targets it may serve go unchecked. A missing
    target of a task with ``setup.env`` is a warning too, as the server may go by
    that.

    This replaces the guess from the name alone, which failed a bare
    ``mcp_tool:`` whenever it began with an attached server's name — every
    tool named after its server, such as ``notion-search`` on a server called
    ``notion``, tripped it.

-   MCP tools with a dot or another special character in their name, such as
    ``docs.search``, can be named the way the server announces them on every
    harness. Claude Code and OpenCode call that one ``docs_search``, which was
    the only name that matched there. Both now do.

-   An OAuth token endpoint that answers with something other than JSON is now
    reported as such, instead of ending ``doctor`` or the run with a traceback.

-   Access tokens are renewed if they would not last for an attempt.

-   Refreshing a login is safe with several runs at the same time, which could
    get the login revoked. A file of logins that cannot be read is reported
    instead of overwritten.

-   A project needs skills or MCP servers, and either is enough. Without skills, a
    run used to stop until ``skills_dirs`` was set to an empty list.

-   The documentation covers MCP servers on par with skills, with a new page on
    :doc:`evaluating them <design/mcp-servers>`.

-   ``mcp login`` supports ``${VAR}`` in ``client_id`` and ``scope``, and the
    check of server commands before a run supports it in ``command``.

Grading and reports
-------------------

-   ``rescore`` keeps timeouts and errors instead of grading what is left of
    those attempts, reports attempts it cannot grade as errors, and has the exit
    codes of ``run``.

-   ``runs``, ``show``, ``history`` and ``diff`` use the newest verdict of each
    attempt, that is, the rescored one if there is one.

-   ``history <suite>::<task>`` covers all attempts of a task, with medians and
    ranges. Its change column only compares runs of the same mode, harness and
    model.

-   ``diff`` warns when the runs differ in harness or model, and lists the
    attempts that only one of them has.

-   ``latest`` and ``prev`` skip runs that did not get to writing
    :file:`run.json`.

-   The judge cache takes the whole prompt, the harness and the model into
    account. Verdicts cached by earlier versions are not reused.

-   A judge that answers nothing is an error, not a failed criterion. Verdicts
    in bold or italics are understood, and only count at the start of a line.

-   ``judge.include_trajectory`` now takes effect, and ``judge.pass_on`` ignores
    case.

-   Paths in assertions must be inside the working directory of the attempt:
    absolute paths and ``..`` are rejected. ``file_contains`` requires a
    non-empty pattern, and an expected ``1`` no longer matches ``true``.

-   ``doctor`` checks the configured judge, and fails if it does not reply.

-   ``show`` exits with status 2 if the run does not have the given suite.

-   Messages use the same words as the documentation: "harness" instead of
    "provider", as in the header of a run, and "attempt" instead of "trial".

Claude Code
-----------

-   Negative trigger cases no longer pass as soon as the agent reads a file.

-   Nested subagents, and those that did not finish, are part of the trajectory.

-   ``no_permission_errors`` recognizes more kinds of denial.

-   ``CLAUDE_CONFIG_DIR`` is supported.

-   Removed a warning about blocked plugins at the start of a run. Runs do not
    load the plugins of the developer; ``doctor`` still reports them.

Codex CLI
---------

-   ``prefix_rules`` now take effect. They were ignored, including the
    ``forbidden`` ones.

-   Calls that were refused or that failed are no longer reported as successful,
    so ``no_permission_errors`` can fail where it used to pass.

-   Skills are detected when the agent reads them as part of a longer command.

-   Context size is that of the largest model call, not the sum of all of them.

-   Refreshing the login during a run with MCP servers no longer risks logging
    the developer out.

-   Judges run in a read-only sandbox, without network access or web search.

Copilot CLI
-----------

-   Attempts with MCP servers no longer end in an error because of the servers
    that come with Copilot CLI, which every run disables.

-   Positive trigger cases fail if another skill fires first.

-   Timeouts keep what the agent did until then, and errors keep their text.

-   Tools in ``allowed_tools`` are allowed in full.

-   Fixed the count of premium requests.

-   More directories are searched for personal skills that clash with the staged
    ones.

OpenCode
--------

-   OpenCode 2 is supported, and needed: with OpenCode 1, ``doctor`` asks to
    update it.

    OpenCode 2 has renamed some tools, which matters for assertions that name
    them: ``bash`` is now ``shell``, and ``task`` is now ``subagent``.
    ``allowed_tools`` and ``permission`` take the old names as well.

-   ``pure``, which is on by default, now keeps all of your own OpenCode setup
    out of runs, and not only plugins: also :file:`opencode.json`,
    :file:`AGENTS.md`, and the skills of OpenCode and Claude Code. Set it to
    ``false`` if evals use a provider that your :file:`opencode.json` defines.

-   ``permission`` can deny any tool with a bare ``deny``.

-   A run whose session cannot be read is an error, instead of one with an empty
    trajectory.

-   ``OPENCODE_DB`` is supported. ``OPENCODE_DATA_DIR``, which OpenCode itself
    does not know, is no longer read.

-   ``extra_args`` are passed on.

-   Skills used by subagents, as well as nested and resumed subagents, are part
    of the trajectory.

0.3.0 (2026-10-20)
==================

-   Added MCP support.

    With Claude Code, use 2.1.221 or later: earlier versions start the agent
    before the MCP servers finish connecting.

-   Added ``judge.provider`` and ``judge.model``, to judge a run with a
    different harness and model than the one under evaluation.

-   Ctrl+C now stops a run at once, and exits with status 130.

-   Fixed runs on Windows, where the agent subprocess survived a timeout or a
    cancellation, and where a long prompt overran the command-line length
    limit.

-   Judges now see a marker, such as ``[image: image/png, 1024 bytes]``, for
    each image or other non-text block in a Claude Code tool result. Those
    blocks were dropped when the result also had text, and dumped as raw JSON
    otherwise.

-   A crash while scoring an attempt no longer takes down the whole run.

-   Improved the hint about skill descriptions Claude Code ignored.

0.2.0 (2026-08-17)
==================

-   Added tags, so that a run covering every suite can leave the costly evals
    out.

    Declare every tag in :file:`evals/config.yaml`, marking the ones to skip
    with ``exclude_by_default: true``; suites wear them through ``tags:`` in
    :file:`suite.yml`, tasks through ``tags:`` in their own YAML. Naming a
    suite or a task in the run spec brings back what it is tagged as, and
    ``--tag``, ``--all-tags`` and ``--exclude-tag`` override the defaults
    outright. The header line and ``run.json`` report what a run left out.

-   Fixed a crash on Windows consoles, where printing reports, diffs or
    trajectories raised ``UnicodeEncodeError`` on the arrows and box characters
    they contain.

-   Judges now see more of each tool result, and are told that the elisions in
    an abridged trajectory hide content that was really there.

    Tool results were trimmed hard enough that the values a criterion asks
    about often fell inside the elided part, and judges read that absence as
    the agent not having done the work.

-   Judges now see the full tool input of each call, and keep the trajectory
    being graded when a long one has to be cut down.

    Tool inputs are the action under evaluation, such as a command line or the
    body of a written file, and 600 characters cut most of them off mid-value.
    A trajectory over the size limit now drops the bodies of subagent runs
    first, leaving a note of how many turns were omitted, and only truncates
    the parent turns if it still does not fit; the final report at the end of
    a run no longer disappears because a subagent filled up the budget.

-   Fixed a crash in the middle of a run when archiving the working directory
    of an attempt failed, e.g. because a killed agent left a symlink pointing
    nowhere behind.

    An attempt that fails unexpectedly is now reported as an error, with the
    reason on standard error, and the remaining attempts still run. Errors
    that apply to the whole run, such as an invalid configuration or an
    exhausted rate limit, keep aborting it.

0.1.0 (2026-08-12)
==================

Initial release.
