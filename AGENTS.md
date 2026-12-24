# AGENTS.md

`agent-exam` is an eval framework for agent skills and MCP servers. See
`README.md` for the user-facing overview. The two matter equally: docs, examples
and error messages should not assume that what is evaluated is a skill. They
stick to the vocabulary of `docs/concepts.rst`: a trigger *task* has *cases*, and
an *attempt*, a *harness* and a *transcript* have no other name outside literal
keys.

## Layout

- `agent_exam/` — the engine. Assertions in `assertions/`, subcommands in
  `commands/`, harness adapters in `providers/`, judge dispatch in `judge/`.
- `tests/` — unit tests, mirroring the package layout.
- `examples/config.yaml` — annotated reference for `evals/config.yaml`.

## Architecture

A plain Python CLI — it does **not** use the Agent SDK. Per task it spawns the
harness as a **subprocess** (for Claude Code:
`claude -p <prompt> --output-format stream-json`), parses the streamed events,
locates the session transcript, and runs the task's assertions against it.

Harnesses sit behind a `Provider` adapter (`claude_code`, `codex_cli`,
`copilot_cli`, `opencode`, plus `dummy` for testing the runner without an LLM).
Everything above the adapter — assertions, scoring, reports — works on the
normalized `RunResult`, so a new harness is an adapter, not a core change.
Register it in `PROVIDERS` (`providers/__init__.py`), and run its CLI through
`providers/cli_run.py`, which owns the subprocess: feeding stdin, draining
output, timeouts, cutting trigger runs short, killing leftovers.

An error raised out of an attempt is that attempt's own and is reported as its
outcome. Only a `RunError` (`errors.py`) ends the run, so raise one just for
what every other attempt would hit too.

Skills are staged hermetically into each attempt's working directory, which is
an opaque temp path so nothing in it tips the agent off that it is being
evaluated.

## How consumers wire it up

A repo under evaluation declares `[tool.agent-exam]` in its `pyproject.toml` and
puts suites under `evals/`. Skills come from `skills_dirs` in
`evals/config.yaml`, or — when they must be built first — from a `pre_run_hook`
returning `PreRunResult(skills_dirs=[...])`. MCP servers come from `mcp_servers`
in the same file; a repo that declares some needs no skills.

## Working on this repo

```bash
uv sync
uv run pytest                  # unit tests
uvx tox -e min                 # tests against the minimum dependency versions
uvx tox                        # full matrix + pre-commit + packaging check
```

Nothing here needs an agent CLI installed: the `dummy` provider covers the
runner paths, and every harness adapter is tested against recorded event
streams.

## Gotchas

- `pre-commit run --all-files` only covers files git already tracks, so a new
  file that has never been added is silently skipped. Check `git status` for
  untracked files before trusting a green run.
- The `min` env pins every dependency floor. If a change needs a newer API,
  raise the floor in `pyproject.toml` *and* the pin in `tox.ini` together.
- Pydantic and dataclass fields resolve annotations at run time, so their
  imports must stay out of `TYPE_CHECKING` blocks. Ruff knows this via
  `runtime-evaluated-base-classes`; do not "fix" it by moving them.
- Versioning is managed by `bump-my-version`
  (`uvx bump-my-version bump patch|minor|major`), which also stamps the date
  onto the `(unreleased)` heading in `CHANGES.rst`. Do not hand-edit versions.
