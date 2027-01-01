# kedi-durable

Durable execution for [Kedi](https://github.com/kedi-lang/kedi) programs. A durable run records
each model request, tool call and Python execution as it finishes. If the process dies, running
the same run ID again resumes it: what finished is replayed from the record and does not run
again, and the program continues live from where it stopped.

**Status: beta, and not released yet.** A run that was cut ends as it would have, or it stops and
says what it cannot go on with. What it does not cover is refused by name
([Not durable yet](#not-durable-yet)). The tests cut their programs at each record and start them
again, with what a program reads changed in between, on Linux and macOS with Python 3.11 to 3.14.
Scripted models and agents stand for the real ones there. Codex's own App Server, an ACP agent, an
A2A agent and a JSON-RPC bridge also went on after the power was cut inside a turn, with a local
endpoint in the model's place. Real models, and Claude Code itself, were last tried on an earlier
state of this code.

## Install

It runs on Linux and macOS, with Python 3.11 to 3.14. Windows is refused: it has no lock that the
system takes back when a process dies, so nothing would keep two processes from going on with one
run.

The package is not on PyPI. It needs the Kedi of the `durable-execution` branch, which has a
private durability hook (see [How it connects to Kedi](#how-it-connects-to-kedi)), and that
branch installs this package from GitHub:

```sh
git clone --recurse-submodules --branch durable-execution https://github.com/kedi-lang/kedi
cd kedi
uv sync --extra durable
uv run kedi durable --help
```

## Use

```sh
kedi report.kedi --durable --city Ankara
```

Every start says on standard error which run it is, whether that one is new, and where the journal
is:

```text
Durable run report-20261223-091502-3fa2 is new. Journal: /home/ada/reports/.kedi/durable.sqlite
If it stops, continue it with:
  kedi report.kedi --durable --run-id report-20261223-091502-3fa2 --city Ankara
```

Standard output carries the program's result only. `--run-id ID` gives a run a name of your own;
the name of a recorded run continues that run (`goes on after 12 finished steps`). One that has
finished runs nothing again: it prints the result in the journal and says so. So a job that runs
every night needs a name for each night. A run continues as it was started: with the same
program, arguments, adapter, model, mode and forms, or it stops and says what differs. Start it
from the same folder: the journal is looked for there, the program's relative paths begin there,
and a cut turn of Codex or Claude goes on in the folder it ran in. The run does not record that
folder.

| Option | |
| --- | --- |
| `--run-id ID` | the run's name (default: a new one) |
| `--journal PATH` | the journal file (default: `.kedi/durable.sqlite` in the working directory) |
| `--interrupted-tools rerun\|ask` | a tool, or Python, the last attempt was cut in: run it again (the default), or ask first |
| `--lenient` | go on with a program that was edited, or with other package versions ([below](#when-a-resume-finds-something-different)), and ask on the terminal before a finished step runs again |
| `--go-back` | for this start: finished steps may run again, where the run needs that to go on. It says which |
| `--keep-artifacts`, `--artifact-expiry 24h` | see [Artifact lifetime](#artifact-lifetime) |

The run records `--interrupted-tools` and the artifact setting, so a resume needs them only to
change them. A tool declared `read_only` runs again under either policy, with a line that says so.
`--durable` is refused with `--test`, `--eval`, `--optimize`, `--parse`, `--idle`, `-c` and
`--no-cache` (a resume needs the procedures `> auto:` generated).

Look at the journal:

```sh
kedi durable --list
kedi durable --show report-20261223-091502-3fa2
kedi durable --forget report-20261223-091502-3fa2
```

`--forget` deletes a run, its steps and its artifacts. The journal holds what the run read and
made in the clear, and Kedi keeps it out of Git with a `.gitignore` in `.kedi/`.

A run is `running`, `finished`, `failed`, `interrupted` (Ctrl-C), or `stopped`: its process died.

A run goes on in one process at a time. That process holds a lock beside the journal
(`.kedi/durable.sqlite-locks/`), which the system takes back when the process ends, so a run that
died goes on in a new container or on a machine with another name too, as long as the journal is
the same file.

From Python:

```python
import kedi_durable

outcome = kedi_durable.run("report.kedi", run_id="report-2026-12-20", args={"city": "Ankara"})
print(outcome.result)
```

The journal is one SQLite file. Its schema is version 21: a journal an older kedi-durable wrote is
refused. Finish your runs before you upgrade, and start with a new journal file then.

## What is recorded

- **Units:** a unit is one model request, one tool call, or one Python execution in the program
  body. Each one is recorded once it finishes. A tool's start is recorded before its body runs.
  What a prompt or an output shows of a list, a dict or a model (`<rows>`, `` <`rows`> ``) is a
  unit too: its text is recorded, since the lines beside it can have changed the value by the time
  a resume comes there.
- **Requests that nothing waits for:** a tool that is a Kedi procedure, a handler or a line of
  Python can be over before a request it made has its answer (`[note] << ...`, with nothing there
  that reads `<note>`). A plain run waits for such requests when the program ends. In a durable
  run the tool, the handler or the line ends after them, so its record stands for all it did, and
  a model reads such a tool's result that much later. If one of them fails, the run ends there
  with the error a plain run ends with, and the next start makes the request again. An error that
  the program's Python caught does not end the run, as in a plain one.
- **Hook events** whose chain has handlers (`> hooks:`, handlers registered from Python, and
  `> guards:` judges) are units: a resume replays what they decided (a denial, an edited prompt
  or arguments) without running them again. A chain the run died in runs again on resume,
  whatever `interrupted_tools` says: it is Kedi's step, not a tool. A handler with effects of its
  own outside Kedi makes them again then. Not for `pre_tool_use` on Pydantic AI and in the turn of
  a harness: it runs inside its tool's call there, so a run killed in it meets the tool's
  `interrupted_tools` policy, as if the tool had started.
- **JSON-RPC bridges and Codex:** each turn (a bridge's `run` request, a Codex turn) is a unit, as
  a whole: its answer, the Kedi tools it called, and what it did in Kedi (budget admissions, usage
  reports, in order). A resume replays it without the harness and does those again, and the
  conversation's next turn goes from the replayed one (on Codex, the thread the replayed turn ran
  on).
  - A turn the run died in meets the `interrupted_tools` policy: its steps happened outside the
    journal. Run again, it is sent to a bridge as written. (Tested with Kedi's reference bridge,
    whose conversation is Kedi's transcript; a bridge that keeps a session of its own is not
    tested yet.)
  - Codex continues it, on a thread the run knows: Kedi reads the thread's latest turns. An
    unfinished attempt gets a turn asking Codex to continue without repeating finished steps (that
    message stays in the conversation); a finished one that was never recorded gives its answer;
    nothing there, and the turn is sent as written. A first turn starts over on a new thread. The
    killed attempt's requests are not counted against the budget.
  - A turn that met an error of Codex's (a usage limit) is continued the same way. One that Codex
    finished though an error of Kedi's ended the run (a hook or an approval handler that failed)
    leaves the thread, and is sent again: its answer was made without what failed. A program that
    catches the error and asks again finds neither in the thread, as in a plain run.
- **Claude:** each query to the Claude harness is a unit, and each Kedi tool it calls inside is
  a unit of its own, as for Codex. A finished turn replays without Claude, and the
  conversation's next turn goes on from its session.
  - Every attempt at a turn runs on a Claude session of its own, named from the run (as this
    journal first took it), the turn and its request: a later turn forks the session of the turn
    before. A Claude Code process outlives a Kedi process that dies and goes on with the turn by
    itself (seen live); no later attempt reads the session it writes.
  - A turn the run died in is asked to continue, on a fork of the cut attempt's session taken
    up to its last tool result that is not an error. Claude keeps the calls before: it makes
    the call it was cut in again (that call meets the `interrupted_tools` policy) and leaves
    the finished ones alone. An answer the cut session may hold is never taken from it.
  - What Claude Code did with its own tools in the cut attempt after that result is not in the
    continued session: Claude may do it again.
  - The sessions stay where Claude Code keeps them (its config directory, per working
    directory), outside the journal: a run resumed where they are missing fails at its next
    Claude turn. Each attempt leaves a session there; none is removed.
  - A call the journal holds as finished whose result never reached Claude (the run died
    between the two) is made again by Claude, and a strict run stops there: it cannot tell a
    repeat from a new call.
  - The Claude Code process that outlived the run makes a few more requests before it ends.
    They are outside Kedi's budgets. It cannot use Claude Code's own tools: their approval
    died with Kedi, and the calls are refused.
  - Refused: a turn with code mode, with output fields its tools submit, or with live input.
- **ACP agents:** each prompt to an ACP agent is a unit, as a whole. A finished one replays without
  the agent. One the run died in meets the `interrupted_tools` policy: what the agent did with it is
  unknown. One that fails with an error has no recorded answer: a resume sends it again,
  without asking.
- **A2A agents:** each message to an A2A agent is a unit, as a whole. A finished one replays without
  the agent, and the conversation's next message goes on the context it came back with.
  - The agent works on a message as a task, which goes on when Kedi dies. The journal holds the
    task's id from the agent's first word of it, and a resume follows the task to its answer. The
    message is not sent again, so `ask` has nothing to ask. The same after a send that failed while
    its task went on: the connection was lost, or the task took longer than `task_timeout` (each
    attempt waits that long).
  - A run that died, or lost the connection, before it heard of a task, and an agent that does not
    know the task any more, meet the `interrupted_tools` policy: sent again, the message starts a
    second task.
  - A task that failed is asked for again, as a new one.
- **A Kedi tool a turn calls** (a Python tool or a Kedi procedure) is a unit inside the turn's,
  named by its tool and arguments and their occurrence in the turn, and recorded when it
  finishes: a turn that dies keeps the calls it finished. A replayed call is a tool unit
  replayed: a Kedi procedure runs again with its units replaying, so what it wrote to the
  program is written again; a Python tool's record stands.
  - A finished turn replays its calls in the order they ended, those that ran at the same time
    at the same time again, then its answer. A call that failed, whose error the model read, is
    one of them: what it wrote before it failed is written again.
  - A turn that failed with an ordinary error (a 503) after it made calls is resumed as one the
    run died in, though `ask` does not ask about it. Tried again in the same process, its new
    calls are new.
  - A Codex turn the run died in, which Codex goes on with (it is asked to continue, or its
    thread holds the finished turn): before each call Codex makes, the calls the attempt
    finished before it began replay, in their place; those it never makes again replay when the
    turn ends. A call Codex makes again with a cut call's tool and arguments is that call. One that
    matches only a finished call is ambiguous (its answer may never have reached Codex, or it
    is a new call of the same procedure): a strict run stops with `Divergence`, a lenient one
    takes it as the finished call and warns. A tool declared `read_only` simply runs again
    (`job_status()` said `running` the first time). A call that was in flight at the kill, made
    again, runs again under the interrupted-tool policy (a live check saw Codex make it again). A
    Codex turn sent as written (a first turn on a new thread, or one that never reached its thread) is
    matched as a bridge's.
  - A stop raised inside a call (`UnknownOutcome` under `ask`, an artifact that cannot be kept)
    ends the turn there: the harness gets no answer to that call, and neither the call nor the
    turn is recorded. For the next start that call was cut.
  - A bridge's turn is sent again from its start: its calls arrive again and replay. One that
    failed is tried again (what a procedure finished in it replays). Where calls ran at the same
    time and the agent now makes them one after another, a call waits five seconds for the lines
    of the other, and goes on without them, with a warning.
  - When the turn ends, a finished call the harness did not make again (a model that chose
    otherwise) stops a strict run with `Divergence`, unless it is a `read_only` Python tool,
    which left nothing to miss; a started one it did not make again meets
    the interrupted-tool policy (`ask` stops with `UnknownOutcome`).
  - The bridge's own steps inside a turn (its native tools' approvals and hooks, a judge's
    requests) are part of the turn.
- **Approvals** a handler decides (a Python handler, a judge, the CLI's question) are units. An
  approval covers one run of its call:
  - **The call finished:** a resume replays the decision without asking again. An answer that
    allowed a tool for the rest of the run still holds after a resume.
  - **The call was cut** (it started and never finished), or it failed: the approval is asked
    again before the call starts again. With `interrupted_tools="ask"` the run stops at the call
    first, before the approval is asked.
  - **The decision was given and the call had not started,** when the run died: it stands. A
    decision the run died in is asked again, as a hook chain is.
  - **The second answer decides.** The same answer lets a Kedi procedure go on after the steps it
    finished. A denial, or other arguments, makes it another call: a procedure starts over, or
    does not run, and what the cut one did to the program's values is not there. What a tool did
    outside the program before it was cut (a file, a message) stays done.
- **Tool calls** record their value, or the error the model read in its place (a `LookupError`
  the model can correct), and how many attempts they made. A replayed call charges those attempts
  against `tool_attempt_limit`, as a replayed request counts against `request_limit`.
- **Python** is a unit wherever the program body runs it: an inline expression (a template's
  `` <`…`> ``, `` [x] = `…` ``, a condition, a loop's values), a value block, a statement run
  for its effects, and a directive's value (`> model:`, `> effort:`, `> settings:` and its kin,
  a profile's condition). Its record holds the value it returned and what it did to the program's
  bindings: what it assigned, and the new contents of what it changed in place. On resume it does
  not run. Its value comes back, assignments are made again, and changes in place are made in
  place again, so an outer list that holds a loop's value sees them too.
- **Why:** Python that ran again while the units around it replayed could leave the world in a
  state no uninterrupted run reaches. A statement that empties a work folder, followed by an
  agent's tool that files a report there, ended a resumed run with no report and no error.
- **Also crash-tested:** MCP server tools, a skill the agent reads (`read_skill`), answers that
  `> retries:` sent back and their corrections, requests with attached media (`<<image>>`), and
  history processors. A history processor, a Kedi procedure or a Python function, runs before
  every request, replayed or not, and returns the live messages: its Python is not recorded. One
  whose output differs between attempts (a summary a model writes outside the program's
  requests) changes the requests it shapes, so a strict resume stops with `Divergence`.
- **Artifacts:** a tool result over the `> artifacts:` threshold (100 KB unless the program
  sets another) is kept out of the conversation as an artifact, which the model reads with
  `read_artifact`. A program needs no `> artifacts:` block for this: it is Kedi's default. In a
  durable run its file is written beside the journal
  (`.kedi/durable.sqlite-artifacts/<run id>-<hash>/`), whatever the `store:` setting, and the
  inventory (each artifact's id, status, digest and policy, and its history: made, read, released,
  expired, each tool result admitted) is recorded with the unit that changed it, in the same
  commit. A resume opens the inventory as the run left it: the same
  ids, creation times, provenance and history, so a live `read_artifact` after a resume finds
  what the first attempt made, and an artifact released before the crash stays released. The
  file of an artifact no record names (its unit never finished) is deleted, and the unit that
  runs again makes it again under the same id. How long an artifact lives is set for the run:
  see [Artifact lifetime](#artifact-lifetime). A tool result that is no text or JSON data
  cannot be kept on disk, and stops the run. The files stay after the run ends: delete the
  run's directory with its journal records.
  A row holds the inventory as the unit left it, with what units still running had made by
  then: if the run dies before such a unit finishes, the resume keeps its artifact, and the unit,
  run again, finds it when it makes the same content (the same id; tested), or makes a new one
  beside it, which leaves the first unread; the history then holds both attempts' admissions.
  An inventory opened while the program runs (an evaluation row's, a conversation made in
  Python) stops the run: it could take another inventory's name on resume.
- **Values** of Python and tool results are pickled, so they replay as the same objects. The
  program's own classes and functions (a `~Type`, a class from the prelude) are written by name
  and looked up in the program again. A value pickle cannot write (a generator, an open
  connection) stops the first attempt, naming the statement: keep it in the prelude, or make it
  data (`list(...)`). A class or function the run cannot find by name (a lambda, a `~Type`
  private to an imported module) is refused the same way. So is a value of a class that pickle
  writes and cannot load again: the first object of a class with a pickling of its own is loaded
  back once to tell. A journal holds pickles: load only journals you wrote.
- **The data the program begins with:** the prelude runs again on every attempt, and could read a
  file that changed since, the clock, or pick at random. So the run records what it made at the first
  start. A resume puts that back, and says so when the prelude made something else.
  - After an edit, what the changed lines of the prelude make is new, with all that is made from it.
    The rest stays as it was.
  - **Values from the environment** are new on every start, and no record holds them:
    `KEY = os.environ["KEY"]`, a header with the key in it. Data that was loaded with a key is
    recorded, and the key is not. What is made from a variable that is no secret (`CITY`) is new when
    that says something else. A secret is told by its variable's name (`API_KEY`, `DB_PASSWORD`), or
    by a user and password in a URL; a prelude value that holds its text is not recorded either.
    (What a step returns is, whatever it holds: see *Secrets*.)
  - What no record can hold (a connection, a client) is made by every attempt. The line that makes it
    runs again if it reads something that was put back: `sqlite3.connect(f"{RUN}.db")` opens the file
    of the first start.
  - Of a value of more than 16 MiB the run records a fingerprint. If a resume makes another one it
    stops and names it; `--lenient` goes on with the new one.
- **A finished step reads what it read:** if it now reads another value of the prelude than when it
  ran, or its binding holds another text or number, the run stops and names that. This happens when a
  variable of the environment changed (`CITY` was Paris and is Rome), or when a line of the prelude
  was edited. `--lenient` runs the step again, with all that comes after it, once it was asked (see
  *Divergence*). Secrets are left out, so a new `API_KEY` stops nothing. So is what lines that run at
  the same time assign. Not seen: a file, a database or a service that says something else now.
- **The prelude writes no file:** it runs on every attempt, so a line of it that opens a file for
  writing would empty what the run put there. The run stops before that happens, and names the line:
  move it to a line of the program, which runs once. The same goes for removing or renaming a file,
  for a function that the prelude calls, and for the program's own Python files as they are
  imported. A folder may be made (`Path("out").mkdir(exist_ok=True)`), and a library may write its
  log, its cache or its database.
- **Values that are used up** stop the run before its first request, by name: a generator or another
  iterator, a file that was not read to its end, a `csv.reader`, a queue, a database in memory. No
  record can say how far the run came with one, and a resume would start it from the beginning. Keep
  the data itself, or make the value in the line that uses it. A connection is fine, and so are
  `itertools.count`, an `asyncio.Queue` and a `collections.deque`, which are recorded.
- **Random numbers:** a resume goes on where the module `random` was, so a program that set a seed
  draws what it would have drawn. So does a generator of the prelude (`DICE = random.Random(42)`).
  NumPy's global generator is not recorded; one of the prelude is (`numpy.random.default_rng(42)`).
- **The prelude's values:** what the program does to a list that the prelude defines is recorded with
  the unit that did it: a Python line, a tool, a hook's or an approval's handler, a harness's turn
  (its own tools' hooks and approvals). A resume puts the value in the state each unit left it in, as
  it comes to the units, so it ends as it would have without the crash. The same goes for what a
  class or a function of the prelude keeps: in an attribute, in a variable that it closes over (a
  counter with `nonlocal`), in the default of a parameter (`def add(x, seen=[])`).
- **The preludes of imported modules, and the program's own Python files,** are all treated like
  that: a list in `notes.py`, a counter of it. Its own are the files that an edit of counts as one of
  the program: those beside it, on `PYTHONPATH`, or of an editable install. A file that a line imports
  first, in the middle of a run, is imported at the start of a resume.
- **Objects in the prelude's values:**
  - A prelude value that holds another one still holds that object after a resume, and so does a
    binding that is one (`` [log: Any] = `LOG` ``) or a method of one (`` `STORE.note` ``). One
    that nothing can change (a run's id, a date) keeps the first attempt's value in a binding.
  - The same goes for an object inside a prelude value. A row in a list and in an index of it
    (`USERS` and `BY_NAME`), a row that a line took into a binding, and one that a line put there
    from a binding are one object after a resume, and a change through one shows in the other. The
    cases in which that cannot be are below (*An object in two places*).
  - A name that is given another function, class or module of the program (`PICK = fast`, a
    module imported on first use) stands for that one after a resume. A function the program
    makes while it runs (a lambda) has no name to be found by, and stops the run.
  - **Tools at the same time:** a recorded state holds the work of every tool that had touched the
    value by then. If one of those was cut, it runs again and would do its part twice: the run
    stops with `Divergence`, or goes back (*Python at the same time*, below).
    Two approvals asked at the same time whose handler logs to one list are the same case, when
    one call finished and the other was cut. A tool whose code cannot reach the value does not
    count. The same goes for a list in a binding that Python lines change at the same time.
  - What code can reach is told from the names in it and the objects it holds; `globals()`,
    `eval` and `exec` reach everything. A change by another way (through a library that was given
    the prelude's list) is found only when a tool, a handler or a turn ends, and is not told
    apart from the work of those that run at that moment: after a crash it can be missing, or
    there twice.
  - A record holds the whole value, so a log of a thousand lines is written a thousand times.
  - A value that pickle can no longer write (a line put a lock into it) stops the attempt, naming
    it. One that never could be written (a connection, a client) is not recorded: every attempt
    starts with what the prelude makes.
  - A class can leave a part out of what its `__getstate__` returns. A client or a lock it leaves
    out is every attempt's own. Text, numbers and plain containers of them (a cached count) are
    recorded with the rest, as they were then, unless a client that is left out was replaced:
    they can be about that one. A change of what is left out, alone, is not recorded.
  - A class can take a lock in its `__getstate__`. When that lock is held as a unit ends, by a
    line that calls a procedure under it, the line records the value when it ends. A lock that no
    running unit accounts for stops the run.
  - A program that runs inside another (one the prelude compiled and a line runs) and changes a
    value of its own prelude stops the run, in the first attempt too. So does one in which calls
    made at the same time change what one of its bindings holds.
- **What a loop goes over** is recorded as the loop starts, so a resume meets the same items in the
  same order: of a set or of `stock.items()` the items, as the loop took them, and of
  `enumerate(rows)`, `zip(names, ages)` or `reversed(rows)` how to make that again over the same
  lists. What the body adds to such a list is met too, as in a plain run. A generator
  (`Path("inbox").glob("*.txt")`) cannot be recorded, and stops the run: give the loop a list
  (`sorted(...)`).
- **How units are named:** by the Kedi statement that made them, and by the loop iteration they ran
  in, so two statements that send the same request keep their own answers, and iterations in
  flight at once keep theirs. A statement is named by its text, by the statements around it (a
  loop with its header, a procedure) and by its file, not by its line: an edit above it, or a
  comment, leaves its records as they are. An edited statement is another one.
  Tool calls from one model response are named by their call ids. A unit inside another (Python
  in a tool that is a Kedi procedure) is named under it.
- **Units inside units:**
  - Python that calls a procedure: what the procedure's Python changed in place is recorded with
    the calling line, since the procedure does not run when the line replays.
  - What a line does to an answer (`[w: Weather] << ...`, then a line that sets `w.summary`) is
    recorded too.
  - A tool that is a Kedi procedure: a finished one runs again on resume with every unit inside
    it replaying, so what they did to the program's values is done again. Nothing in it runs for
    real: where it failed the first time, it fails again from the record. If it ends without
    reaching Python it had run, the strict run stops with `Divergence`.
  - A Python tool inside which Kedi runs a unit (it calls a procedure) stops the first attempt:
    replaying it would run its own code again.
- **Order:** map continuations run one after another in source order in a durable run, so
  what they write to shared values is written, and replayed, in one order. A request inside a
  map body therefore runs one at a time; requests in the loop body stay parallel. If the
  request of one body failed, the others still run, and the next start does only what is missing:
  after all that is recorded, so a list that the bodies share can have another order than in a run
  that was not cut. Before a write replays (a change in place, or an assignment), the value must
  be in the state the write found it in; otherwise the run stops with `Divergence` instead of
  losing a write. So it does where a line failed while a tool beside it was at work on the same
  value: no one can tell then which of the two changed it, and `--go-back` does both again.
- **Direct and agent mode** are both covered, on the Pydantic AI and LangChain adapters. Codex and
  Claude can be the whole run's agent (`--agent codex`, or from Python `adapter="codex",
  mode="agent"`); they, an ACP or A2A agent and a JSON-RPC bridge can be selected in the program
  (`> agent:`).

What runs on every attempt: what rebuilds the program in memory (the prelude, type expressions,
defaults, a judge's definition), and values that are functions or connections (a history
processor, MCP servers, an agent's connection). Their effects outside the program repeat on
resume, so they must be safe to repeat.

What an MCP server keeps for its session (an open page, a transaction) is not in the journal. A
resume starts the server anew and replays the finished calls without asking it, so the next call
meets a fresh session.

## Artifact lifetime

A plain Kedi run ends an artifact an hour after it was made (`> artifacts: ttl: 1h`, the
default). There the hour frees memory. A durable run keeps its artifacts on disk, where the
files stay until the run's directory is deleted, so the hour would free nothing. It would only
take artifacts away from a run resumed after a long outage. A durable run therefore has its own
default, and two settings that override it:

| Setting | An artifact ends |
| --- | --- |
| (none, the default) | only by a `ttl` or `idle_ttl` the program sets in `> artifacts:`; without one, never during the run |
| `--keep-artifacts` (`keep_artifacts=True`) | never during the run, whatever the program sets |
| `--artifact-expiry 24h` (`artifact_expiry="24h"`) | that long after it was made, whatever the program sets (`ms`, `s`, `m`, `h`, `d`) |

- **One clock: the wall clock, from when the artifact was made.** The time the run was down
  counts. This is a choice: a resume one day later is not the run that would have gone on at
  once, and data a day old may be stale. `--artifact-expiry` is how a run says how old is too
  old. An `idle_ttl` (time since the last read) applies only by default, when the program sets
  it. Either setting turns it off.
- **The run records the setting,** as it does `--interrupted-tools`. A resume uses it, unless the
  resume passes a setting, which replaces it. An artifact the run recorded as active is then
  judged again by the new setting, from when it was made. One recorded as expired or released
  stays that way. An artifact's own record (`expires_at`, which the model can read) is not
  rewritten.
- **Quota:** an expired artifact frees its place under `max_artifacts` (128) and
  `session_quota` (256 MB). An artifact that never expires does not. A long run that keeps
  everything can reach the quota, and the model then reads "release artifacts that are no
  longer needed".
- Expiry is checked at most once per `cleanup_interval` (a minute by default), so an artifact
  can be read for up to that long after its end.

An example. The artifact is made at 10:00 and the power goes at 10:20.

| Setting | Power back 10:40 | Power back the next day, 10:00 |
| --- | --- | --- |
| default, program sets no `ttl` | readable | readable |
| default, program sets `ttl: 1h` | readable | expired |
| `--artifact-expiry 2h` | readable | expired |
| `--keep-artifacts` | readable | readable |

## When a resume finds something different

- **The run's settings changed:** another adapter, model, mode or arguments. The run stops with
  `RunChanged` whatever the divergence mode: its records answer the run it started as.
- **Another version** of Kedi, Pydantic, either framework (`pydantic-ai-slim`,
  `langchain-core`, as installed) or kedi-durable: the records hold objects those versions wrote,
  which may not load, or may load with another meaning. The strict run stops with `RunChanged`; a lenient
  one warns and reads them.
- **The program changed** since its last step: the run stops with `ProgramChanged`, which names
  the files. With `--lenient` (`divergence="lenient"`) it goes on with the edited program. The
  program is its file, its `.val.kedi` and optimized prompts, the `.kedi` modules it
  imports, the `.cache.kedi` of each (where `> auto:` procedures live), and the Python modules all
  of these import, unless they are installed packages. The journal keeps their text, as it was
  when a step was recorded.
  - What had finished stays done, and is not run again, up to the first step that is not in the
    program that the run recorded: a statement that was changed or added. What had finished after
    that step knows nothing of it, so it runs again.
  - Before that, the run says what it would do again, and asks:

    ```
    Python at line 8 (send('hello')) was changed or added since the steps after it ran. These had
    finished, and run again then: Python at line 10 (send(x)) (2 times); 2 model requests.
    ```

    Without a terminal to ask on (or `confirm=`), and without `--go-back` (`go_back=True`), it
    stops there. It does not ask when nothing would be done twice: about model requests, a shown
    value, an approval, or a tool declared `read_only`. Python always counts.
  - A statement that was taken out is not run, and its record goes unused.
  - A line of Python that had finished replays whole, also if a function or a procedure it calls
    was edited. A tool that is a Kedi procedure runs again with its units replaying, so a step that
    changed in it is found.
- **A unit differs from the recorded one** at the same point, for example a request whose output
  class the prelude changed: the strict run stops with `Divergence`, and no other unit runs or
  replays after it. With `--lenient` the unit runs live, and what had finished after it runs again,
  as after an edit.
  - A request is the same request only when it is written for the same model with the same
    settings: an answer one model gave is not replayed for a request another model would get.
  - A request a `> fallback:` model served is recorded as written for the first model, and
    replays when the first model is asked again. If Kedi had to adapt the request for the
    fallback, the two differ and the resume stops. This is tested on Pydantic AI; on LangChain
    the same rule is in place and has no test yet.
- **The program catches the error of a stop** (a `try` around a call of a Kedi procedure): the run
  stops all the same. No unit starts or replays after it, the units the error went through are not
  recorded, and the run does not end as finished. A journal that cannot be written (a full disk)
  stops the run in the same way, and so does an error of this package itself: no model reads it as
  its tool's.
- **A tool or Python started and never finished:** its outcome is unknown.
  - `interrupted_tools="rerun"` (the default) runs it again with a warning. A tool that needs an
    approval is asked about again (see Approvals above).
  - `"ask"` asks on a terminal. Without a terminal it stops with `UnknownOutcome`.
  - Python waits for the answers it names before it counts as started, so a crash while it only
    waits is not an interrupted unit.
  - What failed with an error is no such unit: it ended. The next start runs it again without a
    question, also under `"ask"`, and what it had done outside the program is done again.

Each step waits until its record is in the journal. So a step that ended does not run again,
whenever the process dies. Records of Python and of shown values are handed to the operating system,
which writes them to the disk in its own time; those of requests, tools and harness turns are on the
disk itself, with every record before them. Only a power cut can take the lines since the last of
those: they run again, without a warning unless the policy is `ask` (then the start of each line is
on the disk before it runs). A small line costs about 0.4 ms this way, against some 10 ms with each
record on the disk itself (an Apple M1).

## Not durable yet

Refused with an error before the first request:
- **Programs** that use a `> session`, a `Stream[...]` output, an `Audio` output,
  `early_fields: enabled`, `realtime: enabled`, a `> subagent:`, a `> task`, a tool capture
  (`[x @tool]`), whose result would replay without its type, code mode (`> codemode:`), whose
  cells keep variables a resume cannot restore, or native compaction (`compaction_mode:`),
  whose provider requests no record holds.
- **A `> auto:` procedure not generated yet**, in the program or a module it imports: Kedi
  generates it, and runs its generated tests, outside the run's records. Run the program once
  without durability; once generated and validated, the procedure is ordinary Kedi code read
  from `.cache.kedi`.
- The check reads the program and every `.kedi` module it imports. A module it cannot find stops
  the run.

Refused when it starts inside a durable run:
- **A package adapter with a Python class.** A package's JSON-RPC bridge is durable.

Refused when it happens:
- **A request made in a tool that needs the answer the tool is a part of:** the tool asks
  something with `<late>` in it and does not read the answer, and `late` comes after the request
  that called the tool. A plain run ends the tool without it. Here the two would wait for each
  other, so the run stops.
- **A Codex turn with code mode**, whose submissions are kept outside its answer.
- **An artifact made in an inventory the run does not keep** (one Python opens with a session
  of its own): the unit that makes it stops the run, since a resume could not restore it.
- **Code mode turned on from Python** (an adapter's `codemode=`): its first cell, before it runs.
  A cell's variables live in its sandbox, so a resume that replays one cell would leave them
  unset for the next.
- **A subagent a Python capability contributes** (no source line names it): its first request
  runs inside the `delegate_task` call, which is not a Kedi procedure, and stops the run before
  it is sent. The `> workflow:` modes need such children too.
- **Two units from the same statement at the same time** (`ConcurrentRepeat`), because their
  names would depend on timing. Loop iterations are told apart by their index, so they are fine.
- **Two tool calls in one run that reuse a call id at the same statement** (`DuplicateUnit`).

Known gaps:
- **Decision models** (`decide`): their requests are refused.
- **Python at the same time:** two calls of a tool that is a Kedi procedure, made by one model
  response, run together, and so do two requests that do not need each other. A resume does what
  their Python did in the order that it began and ended in, so a list that all of them append to,
  a prelude's or a binding's, has the same rows, and they are the same objects. A binding that
  several of them give a value holds what the last one gave it. Where one takes a row out of a list
  that another one is at work on (`row.update(state="running")`, then a long call, then `"done"`),
  its record has the row as it was then. It stops with `Divergence` where that is not enough:
  - Work that was cut while another call of the same answer went on to its end, and changed the same
    value or took something out of it. The other's record holds the value as it was then, with what
    the cut one had done to it, or nothing of that yet: it does not say which. The cut one runs
    again, and the value could have its part twice.
    - An entry under a key of the call's own (`rows[key] = ...`) would come out right all the same,
      but the run cannot tell, and stops.
  - A line that failed after it had changed a value, which another line changed later. It runs
    again, and unless it does the same again, the later line's work does not fit any more.
  - An object that a line or a tool put into a value, that another one took out of it, and that
    the first one then went on to change. The other one's record has the object as it took it. A
    resume stops when a later request or a recorded value shows the difference. *Not found:* one
    that only the program's result shows.
  - The run can go back: it drops the record that does not fit and all after it, and starts the
    program over from the ones before. So the value is right, and what had finished since runs
    again. It does so by itself when nothing would be done twice (model requests, tools declared
    `read_only`). Otherwise the stop's message names what would, and the run goes back with
    `--go-back`, or once you say yes with `--lenient` on a terminal. All of more than 800 such
    stops of generated programs came out as an uncut run does.
    - The program starts over in the same process, so an installed Python module keeps what the lines
      before the stop did to it.
    - A run does not go back past a harness turn (Codex, Claude, ACP, A2A), or past a call that ran in
      one: the harness keeps what its turn did. It stops there, and says so.
- **An object in two places** is one object after a resume, or the run stops:
  - An approval or a hook's handler, or a tool, that puts what a binding holds into a prelude value
    stops the first attempt. A Python line of the program can do it.
  - An object that cannot get its recorded contents in place (an iterator), and that something
    else holds, stops the resume.
  - Not told: a tuple or a `frozenset` can be another one after a resume, with the same objects in
    it.
- **Secrets:** the journal holds what units recorded, in the clear: a model's answers, tool
  results, and the values Python computed, a directive's value included (a computed
  `extra_headers` with a key in it). So only you can open it: a run closes the journal, SQLite's
  files beside it and the folder of its artifacts to other users, each time it starts (on a disk
  that has file permissions). A copy or a backup is yours to protect.
- **Python modules** are found by the text of the code: a module the program imports by a name it
  computes, or from a folder only its prelude puts on the path (the program's own folder is always
  looked in), is not seen, and an edit to it is not `ProgramChanged`. Neither is one to an
  installed package; a run records the versions of Kedi, Pydantic and the frameworks alone.
- **A tool, a hook's handler or an approval handler that changes a value the program binds stops
  the run:** a program's list a handler appends to, a number a Kedi procedure the handler calls
  counts in. Its unit records its result and what it did to the prelude's values, not this, so a
  resume would go on without the change, and with no error. The run compares the bindings the
  asking statement sees (its procedure's and the program's) around each tool call, hook event and
  approval, those for a harness's own tools inside its turn too, and stops with an error that
  names what changed, also when the tool then fails. Keep the value in the prelude, or make the
  change in a Python line of the program or in a tool that is a Kedi procedure: all are recorded.
  - A Python line that runs at the same time (parallel requests, a tool that is a Kedi procedure)
    records what it changes, so it does not stop the tool or the handler beside it. The run asks
    this of each object in the value, by whatever name the line changed it.
  - What an approval handler with a `restore` method (the CLI's) keeps in itself is not compared:
    it is told of the recorded answers on a resume.
  - Not seen: a value pickle cannot write, and what an object only a calling procedure holds
    keeps to itself.
- **A hook or an approval that changes a prelude value inside a Codex or Claude turn** stops the
  run when it is for one of the harness's own tools, and on Claude for a Kedi tool too: after a
  crash the harness goes on with that turn, and does not make the finished steps again. (On a
  JSON-RPC bridge the turn is sent again, so there it is recorded.)
- **What Python keeps to itself:** what an installed Python module holds, a function's cache, and
  what a function keeps that only a list or an object holds (`HANDLERS = {"add": counter()}`). A
  resume starts from what the program makes again.
- **Cost:** a Python line looks at the values its code reaches, and a tool, a hook's handlers and an
  approval handler at all that the program binds and its prelude holds. A line that reads a table
  of 200,000 numbers takes about 15 ms more for it, with a table of 20,000 rows of five values about
  45 ms, and with one of 200,000 small lists about 350 ms. With small values a line takes about half a
  millisecond in all.
- **What a harness keeps in its own process** is gone after a resume: Codex's `exec` cells can
  `store` a value for a later cell, and a live check saw Codex miss it. The thread, the Kedi
  tools' records and the artifacts are there.

## How it connects to Kedi

Kedi's `durable-execution` branch has a private hook, `kedi._durability`. It hands this package
the following, with the trace frames of the Kedi statement that made each one:
- every model request (direct and agent mode, Pydantic AI and LangChain, decision models), with
  the model the program wrote it for and, on LangChain, the settings Kedi gives that model;
- every turn of a harness (a JSON-RPC bridge, Codex, Claude, an ACP or A2A agent), the Kedi tools
  it calls, what Kedi runs for the harness's own tools, and what its agent goes on with outside
  Kedi (an A2A task);
- every tool call (an agent's, and a direct-mode `@` call), with its declared risk;
- every hook event and approval that has a handler;
- every Python execution in the program body, with the program bindings it can change and a way
  to write recorded values back;
- each program and module as it starts and ends, with the values its prelude made;
- a trace frame for each loop iteration, with its index.

The hook sits inside Kedi's request admission, so budgets count replayed requests. It is
private, and its shape is not a decided contract. `kedi_durable/seam.py` lists what the package
still reaches into: `kedi.app.run_program_cli`, and the package adapter it refuses.

## Development

```sh
uv sync --extra test  # with the Kedi of its durable-execution branch
uv run pytest
```

`tests/test_crash_matrix.py` kills real Kedi runs (with scripted models) at chosen points,
resumes them, and counts what was sent again.
