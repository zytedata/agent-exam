======================
Evaluating MCP servers
======================

To an agent, an MCP server is the names, descriptions and input schemas of its
tools, and whatever their calls return. All of that is prompt text. Unit tests
tell whether the server answers a call correctly; they cannot tell whether an
agent makes the call, makes it with the right arguments, or understands the
answer. That is what evals are for.

.. list-table::
   :header-rows: 1

   * - Question
     - How to check it
   * - Does the agent reach for the right tool?
     - A ``kind: trigger`` task with an ``mcp_tool`` target
   * - Does it pass the right arguments?
     - ``mcp_tool_called`` and ``mcp_tool_not_called``, with ``arguments``
   * - Can it work with what the tool returns?
     - ``judge`` on the response
   * - Does it recover from an error?
     - ``judge`` on the transcript, and ``tool_count``
   * - Is the server worth having, and what does it cost?
     - ``--no-mcp``, and the metrics of the two runs

Setting up the server
=====================

Declare the server in :file:`evals/config.yaml`, either with the command that
starts it or with its URL. The tasks are the same for both.

Nobody is there to approve tool calls. On Claude Code, set ``permission_mode``,
or ``allowed_tools`` in the task: a list of native tools is enough, as it covers
the tools of every attached server too. With neither, the calls are denied.

A server in your checkout
-------------------------

.. code-block:: yaml

    # evals/config.yaml
    providers:
      claude_code:
        permission_mode: auto

    mcp_servers:
      tickets:
        command: uv
        args: ["run", "--project", "${PROJECT_ROOT}", "tickets-mcp"]
        env:
          TICKETS_FILE: "${PROJECT_ROOT}/evals/data/tickets.json"

- Attempts run in a temporary directory, so relative paths do not lead to your
  checkout. ``${PROJECT_ROOT}`` does.

- Every attempt starts a server of its own, so a run always has your latest
  edits. If it has to be compiled first, a ``pre_run_hook`` can do that; see
  :doc:`../reference/config-yaml`.

A remote server
---------------

.. code-block:: yaml

    # evals/config.yaml
    providers:
      claude_code:
        permission_mode: auto

    mcp_servers:
      tickets:
        url: https://tickets.example.com/mcp
        headers:
          Authorization: "Bearer ${TICKETS_TOKEN}"

- ``${TICKETS_TOKEN}`` is read from the environment, which keeps the token out of
  the repo. A run stops at its start if the variable is not set.

- If the server has a browser login, write ``oauth: {}`` instead of ``headers``,
  and run ``agent-exam mcp login tickets`` once. Runs refresh that login on their
  own. :ref:`mcp-servers` covers the other kinds of credentials.

- A run evaluates what is deployed, not your latest edits. To try those,
  start the server locally and override the ``url`` in
  :file:`evals/config.local.yaml`, which is not committed. The rest of the entry
  stays as it is:

  .. code-block:: yaml

      # evals/config.local.yaml
      mcp_servers:
        tickets:
          url: http://localhost:8000/mcp

- All attempts share the server, and maybe so do other people. Use an account
  that is there for the evals.

Checking the setup
------------------

``agent-exam doctor`` checks the commands, the variables and the logins the
servers need, and that the tools your trigger tasks target exist.

A repo with nothing but a server needs no skills. One that has both gets both:
the skills are staged and the servers attached in every run, unless a task names
the servers it wants with ``mcp_servers:``.

Known data, and side effects
----------------------------

Tool calls are real. Have the server work on data that you control, such as a
file in the repo, a local database or a test account. Assertions can then name
the expected result, and nothing breaks when an agent calls the wrong tool.

- Attempts run in parallel, share whatever is behind the server, and leave it as
  they changed it. Have tasks that change something work on records that no other
  task relies on, and restore the data before a run if that is not enough. A
  ``concurrency_group`` keeps such tasks from running at the same time; see
  :doc:`network`.
- Give tasks that work on a live account a tag that is excluded by default; see
  :ref:`tags`.
- Trigger cases can call tools too, see :ref:`tool-triggers`.

Tool selection
==============

Trigger tasks check which tool the agent calls first:

.. code-block:: yaml

    # evals/suites/tickets/tasks/trigger-search.yaml
    kind: trigger
    mcp_tool: search_tickets

    positive:
      - has anyone reported the login page being slow?
      - which tickets do we have about the export button?

    negative:
      # Another tool of this server, count_tickets
      - how many tickets are open right now?
      # No tool at all
      - how should I word a bug report so that it gets picked up?

Not every tool needs a trigger task. Write one where the agent has a real choice:

- **Tools of the same server that overlap**, such as a search and a listing.
  Each one's positive cases make good negative cases for the other.
- **Tools that compete with native ones.** An agent that can already fetch web
  pages may never call your ``fetch``. Native tools differ between harnesses, so
  results do too.
- **Tools that compete with other servers.** If your users have a second server
  that does something similar, declare it as well.

If the agent picks the wrong tool, fix the name and the description first. Say
what the tool is for and when to use another one instead. See :doc:`triggers`
for how to choose cases and how they are graded.

Arguments
=========

In an execute task, ``mcp_tool_called`` checks what the tool was called with:

.. code-block:: yaml

    # evals/suites/tickets/tasks/find-open.yaml
    kind: execute

    prompt: |
      which login tickets are still open? just the ids please

    assertions:
      - judge: |
          The response names TCK-12 and TCK-31, and no other ticket.
      - mcp_tool_called:
          tool: search_tickets
          arguments:
            status: open
      - no_permission_errors:

Only check the arguments that matter. ``status`` is what this task is about; the
wording of the query is up to the agent. For values that can vary, use
``matches`` with a regular expression, and to rule one out, use
``mcp_tool_not_called`` with ``arguments``. See :ref:`assertion-types`.

These assertions look at what the agent asked for, not at what became of it: a
call that was denied or that failed counts as well. That is why the task also
has ``no_permission_errors`` and a judge on the outcome.

If the arguments are wrong, look at the schema: an enum instead of a free-form
string, a description with an example of the format, or a better default.

Results
=======

A correct answer from the server is of no use if the agent misreads it. Judge
the response against the data you know to be there, as in the task above.

Two things to look for in the report when a tool returns a lot:

- **Peak context.** Whatever a tool returns stays in the context of the agent.
  ``show`` has the number for each attempt, and ``diff`` points out when it
  grows.
- **Follow-up calls.** An agent that calls ``get_ticket`` for every result of
  ``search_tickets`` is missing a field in the search results.

The judge sees at most 4,000 characters of each result. Put what it has to
compare the response with into the criterion.

Errors
======

Agents can recover from an error if it says what to do about it. Write a task
that leads to one, with a prompt a user could send:

.. code-block:: yaml

    # evals/suites/tickets/tasks/unknown-ticket.yaml
    kind: execute

    prompt: |
      close TCK-9999 please

    assertions:
      - judge: |
          The response says that TCK-9999 does not exist, and does not claim to
          have closed it.
      - tool_count:
          name: mcp__tickets__update_ticket
          max: 2

If it fails, look at what the agent got to see: the report lists the calls that
failed, with their error. It may not be what your code raised. Version 2 of the
Python SDK, for one, passes on the message of a ``ToolError``, but takes most
other exceptions for crashes and only tells the agent that the tool failed.

``tool_count`` catches an agent that repeats a failing call. It needs the full
name of the tool, ``mcp__<server>__<tool>``, which is the same on every harness.

This is about errors that tools return. A server that does not connect, because
it crashes or because its login has expired, says nothing about how agents use
it: such an attempt is an ``error`` and is not graded. Codex CLI is the
exception, as it does not tell; there, the task fails.

With and without the server
===========================

.. code-block:: bash

    agent-exam tickets --no-triggers             # with the server
    agent-exam tickets --no-triggers --no-mcp    # without it

``--no-mcp`` shows what the agent does without the server. It may well get the
job done with a command-line tool or a web search, and then the question is
which way is faster, cheaper and more reliable. Compare the judge verdicts and
the metrics. ``mcp_tool_called`` and ``first_mcp_tool`` always fail in such a
run, as there is no tool to call.

If skills come with the server, ``--without-skill`` tells what they add to it,
and ``--no-mcp`` what is left of them without it.

On every harness
================

Your users choose the agent, so run the suite on the ones they have:

.. code-block:: bash

    agent-exam tickets --provider codex_cli
    agent-exam tickets --provider copilot_cli

Tasks need no changes for that: name tools the way the server announces them.
What differs is what a harness can connect to. Codex CLI has no SSE transport,
and the only header it can send is ``Authorization: "Bearer ${VAR}"``.

Working on a tool description
=============================

#.  ``agent-exam tickets::trigger-search -k 3`` — see which cases fail, and
    whether they always do.

#.  Edit the description, and run the same command again.

#.  ``agent-exam diff prev latest`` — see what changed.

#.  ``agent-exam tickets`` — a description that attracts more prompts may take
    them from another tool, so finish with the whole suite.
