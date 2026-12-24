# agent-exam

[![docs](https://readthedocs.org/projects/agent-exam/badge/?version=latest)](https://agent-exam.readthedocs.io)
[![codecov](https://codecov.io/gh/zytedata/agent-exam/branch/main/graph/badge.svg)](https://codecov.io/gh/zytedata/agent-exam)

Eval framework for agent skills and MCP servers. Point it at your skills, your
MCP server or both, and at a suite of YAML tasks. It runs the tasks against a
real agent CLI, grades the resulting transcript, and reports verdicts plus cost
and token metrics.

Use it to check that agents pick the right skill or tool for a request, use it
correctly and get the job done.

Supported harnesses: **Claude Code**, **Codex CLI**, **Copilot CLI** and
**OpenCode**. Each runs as a subprocess against your existing subscription or
login — no pay-per-token API key is required.

## Intended use

Interactive development of skills and MCP servers — edit a skill or a tool
description, run the relevant suite or a single task, read the report, iterate.
Automating runs against subscription-backed CLIs may stretch a harness's terms,
and LLM evals are slow and expensive enough that running every suite on every
change buys little extra signal.

## Install

```bash
pip install agent-exam
```

## Quick start

### Evaluate a skill

In the repo holding your skills:

```yaml
# evals/config.yaml
default_harness: claude_code
```

Skills are picked up from `./skills` by default; set `skills_dirs` to point
elsewhere.

```yaml
# evals/suites/my-suite/tasks/greets.yaml
description: |
  The skill should greet by name.
kind: execute
prompt: |
  Greet Ada.
assertions:
  - skill_invoked: my-skill
  - judge: |
      The reply greets Ada by name.
  - no_permission_errors:
```

### Evaluate an MCP server

In the repo holding your server, or any other:

```yaml
# evals/config.yaml
providers:
  claude_code:
    permission_mode: auto  # nobody is there to approve tool calls

mcp_servers:
  tickets:
    command: uv
    args: ["run", "--project", "${PROJECT_ROOT}", "tickets-mcp"]
```

Agents run in a temporary directory, so `${PROJECT_ROOT}` is how to refer to
your checkout. A remote server has a `url` instead:

```yaml
mcp_servers:
  tickets:
    url: https://tickets.example.com/mcp
    headers:
      Authorization: "Bearer ${TICKETS_TOKEN}"  # from the environment
```

If it has a browser login, replace `headers` with `oauth: {}` and run
`agent-exam mcp login tickets` once.

The tasks are the same for both:

```yaml
# evals/suites/tickets/tasks/find-open.yaml
description: |
  The agent should let the server filter by status.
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
```

```yaml
# evals/suites/tickets/tasks/trigger-search.yaml
kind: trigger
mcp_tool: search_tickets
positive:
  - has anyone reported the login page being slow?
negative:
  - how should I word a bug report so that it gets picked up?
```

### Run it

```bash
agent-exam doctor          # preflight checks
agent-exam my-suite        # run a suite
agent-exam show latest     # read the report
```

`examples/config.yaml` documents every configuration key, and the
[documentation](https://agent-exam.readthedocs.io) covers writing suites,
[evaluating MCP servers](https://agent-exam.readthedocs.io/en/latest/design/mcp-servers.html),
grading with judges and reading the reports.

The evals directory is found relative to the nearest `pyproject.toml` and
defaults to `evals/`. Add a `[tool.agent-exam]` section only to point somewhere
else, or to register a `pre_run_hook`:

```toml
# pyproject.toml
[tool.agent-exam]
evals_dir = "qa/evals"
pre_run_hook = "evals.hooks:pre_run_hook"
```

## What it gives you

- **Multi-harness by design.** Assertions and the normalized transcript are
  harness-neutral, so adding another agent CLI is a small adapter rather than a
  core rewrite.
- **Trigger tasks are first-class.** Test whether the right skill fires, or the
  right MCP tool is called, for a given prompt, separately from whether the
  agent then does the right thing.
- **MCP tool calls graded by name and arguments**, spelled the same way on every
  harness. Only the servers you declare are attached, and one that fails to
  connect is reported as an error where the harness tells.
- **Reality-check modes.** `--without-skill` re-runs a suite with one skill
  removed, `--no-skills` with the whole library removed and `--no-mcp` with no
  MCP server attached, so you can see whether a skill or a server earns its
  place against the bare agent.
- **Tags for the costly evals.** Tag a task or a whole suite, declare the tag
  excluded by default, and a run spanning every suite covers the cheap tasks
  only; `--tag` and `--all-tags` bring the rest back.
- **Deterministic and LLM-judge assertions**, per-attempt fixtures and isolated
  working directories, parallel execution with concurrency groups, and
  regression reports across runs (`runs`, `show`, `history`, `diff`).
- **Rescoring without re-running.** `agent-exam rescore` re-grades archived
  attempts against current assertions.

## Contributing

```bash
uv sync
uv run pytest                  # unit tests
tox                            # full matrix, linting, packaging checks
pre-commit install
```

Pull requests run a secrets scan that must pass before merging;
`pre-commit install` runs the same check locally. If it flags a value that is
genuinely not a secret, audit it into `.secrets.baseline` and mention it in the
PR.

## License

Apache-2.0. See [LICENSE](LICENSE).
