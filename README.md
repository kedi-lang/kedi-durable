# kedi-durable

Durable execution for [Kedi](https://github.com/kedi-lang/kedi) programs. A durable run records
each model request and tool call as it finishes. If the process dies, running the same run ID
again resumes it: recorded requests are replayed without being sent, and the program continues
live from where it stopped.

**Status:** early, local development. This branch (`core-hook`) needs the Kedi build from the
`durable-execution` branch, which has a private durability hook (see
[How it connects to Kedi](#how-it-connects-to-kedi)).

## Use

```python
import kedi_durable

outcome = kedi_durable.run("report.kedi", run_id="report-2026-12-20")
print(outcome.result)
```

Run it again with the same `run_id` after a crash, and it resumes. The command line does the same:

```sh
kedi-durable run report.kedi --run-id report-2026-12-20
kedi-durable list
kedi-durable show report-2026-12-20
```

Interrupted tools: a `read_only` tool runs again with an info line under either policy;
other tools follow `interrupted_tools`.

The journal is one SQLite file, `.kedi/durable.sqlite` in the working directory unless you
pass `journal=` (or `--journal`).

## What is recorded

- **Units:** a unit is one model request or one tool call. Each one is recorded once it finishes.
  A tool's start is also recorded before its body runs.
- **Plain Python code** in the program is not recorded. It runs again on resume, so it must give
  the same results the second time.
- **How units are named:** by the Kedi statement that made them (its call path in the source),
  so two statements that send the same request keep their own answers. Tool calls from one model
  response are named by their call ids.
- **Direct and agent mode** are both covered, on the Pydantic AI and LangChain adapters.

## When a resume finds something different

- **The program file changed** since the run started: the run stops with `ProgramChanged`. With
  `divergence="lenient"` (`--lenient`) it continues, and every request that changed runs live.
  Units below an inserted or deleted line count as changed, because their source position moved.
- **A request differs from the recorded one** at the same point, for example a prompt that reads
  the clock: the run stops with `Divergence`, or runs that request live when lenient.
- **A tool started and never finished:** its outcome is unknown.
  - `interrupted_tools="rerun"` (the default) runs it again with a warning.
  - `"ask"` asks on a terminal. Without a terminal it stops with `UnknownOutcome`.

## Not durable yet

Refused with an error before the first request:
- **Programs** that use a `> session`, a `Stream[...]` output, an `Audio` output,
  `early_fields: enabled`, `realtime: enabled`, a `> subagent:`, a `> task`, or a tool capture
  (`[x @tool]`), whose result would replay without its type. Only the main file's text is
  scanned, not imported files.
- **Default adapters** other than `pydantic` and `langchain`.

Refused when they start inside a durable run:
- **Harness adapters:** Claude, Codex, ACP, A2A and JSON-RPC.
- **Package adapters.**

Refused when it happens:
- **Two requests from the same statement at the same time** (`ConcurrentRepeat`), because their
  names would depend on timing. Loop iterations that run one after another are fine.
- **Two tool calls in one run that reuse a call id at the same statement** (`DuplicateUnit`).

Known gaps:
- **Decision models** (`decide`): their requests are refused.
- **Approvals:** a decision is not recorded, so an approval may be asked again on resume.
- **Results:** tool results replay as their JSON form.
- **Hooks and tool attempts:** hook handlers run again on resume, and the `tool_attempt_limit`
  budget is not checked across a resume yet. The request budget is: a replayed request counts.

## How it connects to Kedi

Kedi's `durable-execution` branch has a private hook, `kedi._durability`. It hands this package
the following, with the trace frames of the Kedi statement that made each one:
- every model request (direct and agent mode, Pydantic AI and LangChain, decision models);
- every tool call (an agent's, and a direct-mode `@` call);
- a tool's declared risk.

The hook sits inside Kedi's request admission, so budgets count replayed requests. It is
private, and its shape is not a decided contract. `kedi_durable/seam.py` lists what the package
still reaches into: `kedi.app.run_program_cli`, and the harness adapters it refuses.

## Development

```sh
PYTHONPATH=src:tests python -m pytest tests
```

`tests/test_crash_matrix.py` kills real Kedi runs (with scripted models) at chosen points,
resumes them, and counts what was sent again.
