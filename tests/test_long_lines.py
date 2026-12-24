"""Python lines that run at the same time for longer than a moment, and change one value: a resume
has the objects there that the run had."""

from __future__ import annotations

from pathlib import Path

import pytest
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
