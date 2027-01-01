"""Python lines that run at the same time for longer than a moment, and change one value: a resume
has the objects there that the run had."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from conftest import SRC
from kedi.errors import KediExecutionError
from kedi.lang.compiler import environment
from kedi.lang.compiler.statement_compiler import StatementCompiler
from test_programs import Script, durable, script

__all__ = ["script"]

PROGRAM = """```
import threading
ROWS, TAKEN = [], []
MEET, LEAVE = threading.Barrier(2, timeout=5), [threading.Event(), threading.Event()]

def in_turn(x, code):
    \"\"\"The lines leave in the order of their numbers.\"\"\"
    MEET.wait()
    if x == "2":
        LEAVE[0].wait(5)
    code()

def meets(x, before, after):
    before()
    in_turn(x, after)
```
@put(x: str) -> str:
  > tool:
      risk: read_only
  [row: Any] = `{{"x": x}}`
  {line}
  `(LEAVE[int(x) - 1].set(), {later})[0]`
  = done <x>
> approval: allow
> use: put
[a] << Call put(1) put(2)
[b] << Name a fruit, after <a>
= <b> / <`{told}`>
"""
SAME = "[[row is taken for taken in TAKEN].count(True) for row in ROWS]"
LINES = {
    "a row that the line goes on to change": (
        "`meets(x, lambda: ROWS.append(row), lambda: row.update(done=x))`",
        "TAKEN.append(row)",
        f"(ROWS, {SAME})",
    ),
    "a row that changes before too": (
        "`meets(x, lambda: (ROWS.append(row), row.update(at=1)), lambda: row.update(at=2))`",
        "TAKEN.append(row)",
        f"(ROWS, {SAME})",
    ),
    "a row in a row": (
        "`meets(x, lambda: ROWS.append([row]), lambda: ROWS[int(x) - 1].append(row))`",
        "TAKEN.append(row)",
        "(ROWS, [[row is taken for row in rows for taken in TAKEN].count(True) for rows in ROWS])",
    ),
    "a row that the line takes out again": (
        "`meets(x, lambda: ROWS.append(row), lambda: ROWS.remove(row))`",
        "TAKEN.append(row)",
        "(ROWS, TAKEN)",
    ),
}


@pytest.mark.parametrize("line, later, told", LINES.values(), ids=LINES)
def test_a_line_puts_an_object_of_its_own_into_a_value_and_goes_on(
    line: str, later: str, told: str, tmp_path: Path, script: Script
) -> None:
    program = tmp_path / "p.kedi"
    program.write_text(PROGRAM.format(line=line, later=later, told=told))
    run = durable(program, tmp_path, script)
    first = run("whole")
    assert first.startswith("fig / ")
    assert run("whole") == first


TAKES = """```
import threading
ROWS, SEEN = [], {{}}
AT = {{name: threading.Event() for name in ("put", "taken", "out", "over")}}

def after(name, code):
    AT[name].wait(5)
    return code()

def then(name):
    AT[name].set()

def put(row):
    ROWS.append(row)
    then("put")
    AT["{last}"].wait(5)
    row["done"] = True
    {puts_back}
```
@step(x: str) -> str:
  > tool:
      risk: read_only
  [row: Any] = `{{"x": x}}`
  `put(row) if x == "1" else after("put", lambda: None) if x == "2" else after("taken", lambda: None)`
  [seen: Any] = `row if x == "1" else ROWS[0] if x == "2" else ROWS.pop()`
  `{keeps}`
  `then({{"1": "over", "2": "taken", "3": "out"}}[x])`
  `after("over", lambda: SEEN.update({{x: seen}}))`
  = done <x>
> approval: allow
> use: step
[a] << Call {calls}
[b] << Name a fruit, after <a>
= <b> / <`(ROWS, SEEN, [SEEN["1"] is SEEN[x] for x in sorted(SEEN)])`>
"""


@pytest.mark.parametrize("keeps", ["SEEN.update({x: seen})", "None"], ids=["kept", "in no value"])
@pytest.mark.parametrize(
    "calls, last, puts_back",
    [
        ("step(1) step(2)", "taken", "ROWS.remove(row)"),
        ("step(1) step(2) step(3)", "out", "pass"),
        ("step(1) step(2) step(3)", "out", "ROWS.append(row)"),
    ],
    ids=["the line takes it out", "another line takes it out", "and the line puts it back"],
)
def test_what_a_line_puts_into_a_value_is_one_object_for_those_that_take_it(
    calls: str, last: str, puts_back: str, keeps: str, tmp_path: Path, script: Script
) -> None:
    program = tmp_path / "p.kedi"
    text = TAKES.format(calls=calls, last=last, puts_back=puts_back, keeps=keeps)
    program.write_text(text)
    run = durable(program, tmp_path, script)
    first = run("whole")
    assert "[true,true" in first.replace(" ", "").lower(), first
    assert run("whole") == first


SHARED = """```
import threading, time

LOG = []
MEET = threading.Barrier(4, timeout=30)

def after_all(value):
    \"\"\"The lines go on once all of them have begun, and have the value.\"\"\"
    MEET.wait()
    return value

def slow(x, n=1):
    time.sleep(0.03 * n * int(x))
    return x

def adds(rows, row, x):
    rows.append(row)
    slow(x)
    row["done"] = x

class Book:
    def __init__(self):
        self.rows = []
        self.sums = {{}}

    def add(self, x):
        self.rows.append(x)
        self.sums[x] = slow(x)
```
@put(x: str) -> str:
  > tool:
      risk: read_only
  [row: Any] = `{{"x": x}}`
  {line}
  = done <x>
@asks() -> str:
  > approval: allow
  > use: put
  [a] << Call put(1) put(2) put(3) put(4)
  = <a>
[old: Any] = `[1]`
[held: Any] = `{held}`
{asks}
`{after}`
[b] << Name a fruit, after <a>
= <b> / <`{told}`>
"""
ASKS = {
    "the program": "> approval: allow\n> use: put\n[a] << Call put(1) put(2) put(3) put(4)",
    "a procedure that a line calls": "[a] = `asks()`",
}
ONE = "[[row is each for each in LOG].count(True) for row in held]"
BINDINGS = {
    "at the end": ("[]", "`held.append(slow(x))`", "held"),
    "first": ("[]", "`(held.append(x), slow(x))`", "held"),
    "a key each": ("{}", "`held.update({x: slow(x)})`", "held"),
    "a number": ("{'n': 0}", "`held.update(n=int(slow(x)) + held['n'])`", "held"),
    "a row that goes on to change": ("[]", "`adds(held, row, x)`", "held"),
    "a row that a value of the prelude has too": (
        "[]",
        "`(LOG.append(row), adds(held, row, x))`",
        f"(held, LOG, {ONE})",
    ),
    "a row that was there": (
        "[old, [2]]",
        "`(slow(x), held[0].append(x), old.append(held[1]))`",
        "(held, old, held[0] is old, held[1] is old[2])",
    ),
    "in another value": (
        "{'all': old}",
        "`(slow(x), held['all'].append(x)) if int(x) % 2 else (slow(x), old.append(x))`",
        "(held, old, held['all'] is old)",
    ),
    "by two bindings, one in the other": (
        "{'old': old, 'rows': []}",
        "`old.append(x)`\n"
        "  `(held['rows'].append(row), slow(x), held['old'].append(row))`\n"
        "  `(slow(x), row.update(seen=len(x)))`",
        "(held, old, held['old'] is old, [row['seen'] for row in held['rows']])",
    ),
    "in a tuple": (
        "(old, [])",
        "`(held[1].append(row), slow(x), held[0].append(row))`",
        "(held, held[0] is old, [row is each for row, each in zip(held[1], sorted(old[1:], key=str))])",
    ),
    "an object of a class": ("Book()", "`held.add(x)`", "(held.rows, held.sums)"),
    "taken out again": (
        "[old]",
        "`(after_all(held), slow(x, 3), held.append(row) if x < '3' else held.pop().update(by=x))`",
        "held",
    ),
    "given another number": ("0", "[held] := `held + int(slow(x))`", "held"),
    "given another number with =": ("0", "`held = held * 2 + int(slow(x))`", "held"),
    "given a longer list": ("[]", "[held] := `held + [slow(x)]`", "held"),
    "given a list that has the rows of the old one": (
        "[[0]]",
        "[held] := `(after_all(held), slow(x), held[0].append(x), [*held, row])[3]`",
        "(held, len(held[0]))",
    ),
    "one gives it another list, the others append": (
        "[]",
        "[held] := `held + [slow(x)] if x == '2' else (held.append(slow(x)), held)[1]`",
        "held",
    ),
}


@pytest.mark.parametrize("asks", ASKS.values(), ids=ASKS)
@pytest.mark.parametrize("held, line, told", BINDINGS.values(), ids=BINDINGS)
def test_lines_change_what_a_binding_holds_at_the_same_time(
    held: str, line: str, told: str, asks: str, tmp_path: Path, script: Script
) -> None:
    program = tmp_path / "p.kedi"
    after = "(a, held, old)"
    program.write_text(SHARED.format(held=held, line=line, told=told, after=after, asks=asks))
    run = durable(program, tmp_path, script)
    first = run("whole")
    assert first.startswith("fig / ")
    assert run("whole") == first


@pytest.mark.parametrize("asks", ASKS.values(), ids=ASKS)
def test_a_line_that_comes_later_has_what_they_left(
    asks: str, tmp_path: Path, script: Script
) -> None:
    """The value is a binding's again once no line that shared it runs."""
    program = tmp_path / "p.kedi"
    line = "`held.append(slow(x))`"
    after = "(a, held.append(old), LOG.append(held), old.append(len(held)))"
    told = "(held, old, LOG[0] is held, held[-1] is old)"
    program.write_text(SHARED.format(held="[]", line=line, after=after, told=told, asks=asks))
    run = durable(program, tmp_path, script)
    first = run("whole")
    assert "[1, 5]" in first or "[1,5]" in first.replace(" ", ""), first
    assert run("whole") == first


@pytest.mark.parametrize(
    "line, where, binds",
    [
        ("[held] := `after_all(held) + [slow(x)]`", StatementCompiler, "_assign_value"),
        ("`held = after_all(held) + [slow(x)]`", environment, "write_owned_value"),
    ],
    ids=["a statement's", "Python's"],
)
def test_the_value_of_a_line_is_in_its_binding_before_another_line_ends(
    line: str,
    where: Any,
    binds: str,
    tmp_path: Path,
    script: Script,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kedi puts it there a moment after the line's code is over. Which line did that last is told
    by the order of the records."""
    bind = getattr(where, binds)

    def slowly(*args: Any) -> None:
        if ["1"] in args:
            time.sleep(0.15)
        bind(*args)

    monkeypatch.setattr(where, binds, staticmethod(slowly))
    program = tmp_path / "p.kedi"
    asks = ASKS["the program"]
    program.write_text(SHARED.format(held="[]", line=line, told="held", after="a", asks=asks))
    run = durable(program, tmp_path, script)
    first = run("whole")
    assert len(first) == len('fig / ["4"]'), first  # the lines did overlap
    assert run("whole") == first


LEAVES_A_REQUEST = """```
import threading, time
OVER = threading.Event()
```
@save(x: str) -> str:
  [f] << Name a fruit for <x>
  = <x>
@first(x: str) -> str:
  > tool:
      risk: read_only
  `held = held + [(str(save(x)), OVER.set())[0]]`
  = done <x>
@second(x: str) -> str:
  > tool:
      risk: read_only
  `(OVER.wait(5), time.sleep(0.1))[0]`
  `held = held + [x]`
  = done <x>
[held: Any] = `[]`
> approval: allow
> use: first
> use: second
[a] << Call first(1) second(2)
`a`
[b] << Name a fruit, after <a>
= <b> / <`held`>
"""


def test_the_requests_of_a_line_end_before_its_value_is_in_a_binding(
    tmp_path: Path, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nobody waits for the answer. A line that began with the value, and ended before that one's
    record was made, would have begun with something else on a resume."""
    calls = script.calls

    def slowly(prompt: str, tools: Any) -> Any:
        if prompt == "Name a fruit for 1":
            time.sleep(0.4)
        return calls(prompt, tools)

    monkeypatch.setattr(script, "calls", slowly)
    program = tmp_path / "p.kedi"
    program.write_text(LEAVES_A_REQUEST)
    run = durable(program, tmp_path, script)
    first = run("whole")
    assert run("whole") == first == 'fig / ["1"]'


INSIDE = """```
from kedi import app
from kedi.lang import compile_program, parse_program
INNER = compile_program(parse_program({text!r}), agent=app._build_runtime_adapter())
```
[a: str] = `INNER.run_main()`
[b] << Name a fruit, after <a>
= <b>
"""


def test_a_program_that_runs_inside_another_shares_a_binding(
    tmp_path: Path, script: Script
) -> None:
    """No record has what such a program does to its values yet, so the run stops."""
    text = SHARED.format(
        held="[]", line="`held.append(slow(x))`", after="a", told="held", asks=ASKS["the program"]
    )
    program = tmp_path / "p.kedi"
    program.write_text(INSIDE.format(text=text))
    with pytest.raises(
        KediExecutionError, match="changed what 'held' holds, in a program that runs"
    ):
        durable(program, tmp_path, script)("whole")


CUT = """import os, sys, time
from kedi import app
from kedi.agent_adapter.adapters.pydantic.adapter import PydanticAdapter
from pydantic_ai.models.function import FunctionModel
from test_programs import Script
import kedi_durable
adapter = PydanticAdapter(FunctionModel(Script()), name="scripted")
app._build_runtime_adapter = lambda *_, **__: adapter
back = bool(os.environ.get("GO_BACK"))
ran = kedi_durable.run(sys.argv[1], run_id="r", journal=sys.argv[2], mode="agent", go_back=back)
print(ran.result)
"""
IN_TURN = """import os
from pathlib import Path
ENDED = Path(os.environ["ENDED"])

def cut():
    return os.environ.get("CUT")

def in_turn(x):
    \"\"\"The lines end one after another. The process dies in the third, once the records of the
    others are on the disk.\"\"\"
    turn = "1234"[:int(x) - 1]
    while ENDED.read_text() != turn:
        time.sleep(0.01)
    if x == "3" and cut():
        time.sleep(0.3)
        os._exit(9)
    return x

def ended(x):
    ENDED.write_text(ENDED.read_text() + x)
"""
LINES_THAT_ARE_CUT = {
    "had changed it": ("`(after_all(held).append(x), in_turn(x))[0]`", "would have it twice"),
    "had not come to it": (
        "`(after_all(x), in_turn(x), held.append(x))[0]`",
        "would have it twice",
    ),
    "do not have it": ("`in_turn(x)`", "fig / []"),
    "give the binding another list": (
        "[held] := `after_all(held) + [int(in_turn(x))]`",
        "fig / [2,4]",
    ),
    "give it another list with =": ("`held = after_all(held) + [int(in_turn(x))]`", "fig / [2,4]"),
}


@pytest.mark.parametrize("line, told", LINES_THAT_ARE_CUT.values(), ids=LINES_THAT_ARE_CUT)
def test_the_run_is_cut_in_a_line_beside_one_that_ended(
    line: str, told: str, tmp_path: Path
) -> None:
    """The other line's record has what the binding held then, and the line that was cut runs again.
    Whether it had come to the value cannot be told, so the resume stops, and nothing is there
    twice. A line that gives the binding another value begins with the value that it had then."""
    program, ended = tmp_path / "p.kedi", tmp_path / "ended"
    ended.touch()
    line += "\n  `ended(x)`"
    text = SHARED.format(held="[]", line=line, after="a", told="held", asks=ASKS["the program"])
    for old, new in (
        ("import threading, time\n", f"import threading, time\n{IN_TURN}"),
        ("Barrier(4,", "Barrier(4 if cut() else 2,"),
    ):
        assert text.count(old) == 1
        text = text.replace(old, new)
    program.write_text(text)
    paths = [str(SRC), str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]
    command = [sys.executable, "-c", CUT, str(program), str(tmp_path / "journal.sqlite")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths)), "ENDED": str(ended)}

    def start(**more: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command, env={**env, **more}, capture_output=True, text=True, timeout=60
        )

    assert start(CUT="1").returncode == 9
    for again in (start(), start()):
        assert told in " ".join((again.stdout + again.stderr).split()), again.stderr[-2000:]
