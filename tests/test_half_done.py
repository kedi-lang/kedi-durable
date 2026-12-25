"""A short Python line beside a longer one that is in the middle of its work on the same value."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import SRC
from test_long_lines import CUT
from test_programs import Script, durable, script

__all__ = ["script"]

PROGRAM = """```
import os, threading, time
AT_WORK, OVER = threading.Event(), threading.Event()
CUT, ENDED = os.environ.get("CUT"), os.environ.get("ENDED")

def dies(who):
    if CUT == who:
        time.sleep(0.3)  # the records of what ended are on the disk
        os._exit(9)

def works(does, x):
    \"\"\"The long line: it does the half of its work, and the rest once the short one is over.\"\"\"
    does("running")
    AT_WORK.set()
    OVER.wait(5)
    dies("long")
    does("done")
    return x

def half(value):
    \"\"\"The short line runs once the long one has done the half of its work.\"\"\"
    AT_WORK.wait(5)
    dies("short")
    return value

class Jobs:
    def __init__(self):
        self.log, self.rows = [], []
```
@long(x: str) -> str:
  > tool:
      risk: read_only
  [row: Any] = `{{"x": x}}`
  {begins}
  `works(lambda state: {does}, x)`
  = done <x>
@short(x: str) -> str:
  > tool:
      risk: read_only
  [row: Any] = `{{"x": x}}`
  {line}
  `OVER.set()`
  `row.update(end=x)`
  = done <x>
@asks() -> str:
  > approval: allow
  > use: long
  > use: short
  [a] << Call long(1) short(2)
  `(a, dies("around"))`
  = <a>
[held: Any] = `{held}`
[said: Any] = `[]`
{asks}
`(a, held, said)`
[b] << Name a fruit, after <a>
= <b> / <`{told}`>
"""
ASKS = {
    "the program": "> approval: allow\n> use: long\n> use: short\n[a] << Call long(1) short(2)",
    "a procedure that a line calls": "[a] = `asks()`",
}
ROW = "[]", "`held.append(row)`", "row.update(s=state)"
# What the binding holds, what the long line does to it, what the short one does then; and what is
# told in the end.
LINES = {
    "a row beside it": (ROW, "`half(held).append(row)`", "(held, said)"),
    "how many there are": (ROW, "`said.append(len(half(held)))`", "(held, said)"),
    "what the row says": (ROW, "`said.append(half(held)[0]['s'])`", "(held, said)"),
    "the row": (
        ROW,
        "[mine: Any] = `half(held)[0]`\n  `(said.append(mine), mine.update(by=x))`",
        "(held, said, held[0] is said[0])",
    ),
    "the row, for itself": (
        ROW,
        "[mine: Any] = `half(held)[0]`\n  `mine.update(by=x, saw=mine['s'])`",
        "(held, said)",
    ),
    "the row, taken out": (
        ROW,
        "[mine: Any] = `half(held).pop()`\n  `(said.append(mine), mine.update(by=x))`",
        "(held, said)",
    ),
    "the row, taken out for itself": (
        ROW,
        "[mine: Any] = `half(held).pop()`\n  `said.append([mine['s'], mine['x']])`",
        "(held, said)",
    ),
    "the rows, in a request": (
        ROW,
        "[f] << Name a fruit, seen <`half(held)`>\n  `said.append(f)`",
        "(held, said)",
    ),
    "the rows, in a request, by their name": (
        ROW,
        "[rows: Any] = `half(held)`\n  [f] << Name a fruit, seen <rows>\n  `said.append(f)`",
        "(held, said)",
    ),
    "a list of the rows": (
        ROW,
        "[rows: Any] = `[*half(held)]`\n  `(rows.append(row), said.append(rows))`",
        "(held, said, held[0] is said[0][0])",
    ),
    "another part": (
        ("{{'log': [], 'rows': []}}", "`None`", "held['log'].append(state)"),
        "`half(held)['rows'].append(row)`",
        "(held, said)",
    ),
    "the inner list": (
        ("{{'log': [], 'rows': []}}", "`None`", "held['log'].append(state)"),
        "[log: Any] = `half(held)['log']`\n  `(log.append(x), said.append(log))`",
        "(held, said, held['log'] is said[0])",
    ),
    "the inner list, by a name of its own": (
        ("{{'log': [], 'rows': []}}", "[log: Any] = `held['log']`", "log.append(state)"),
        "[log: Any] = `half(held)['log']`\n  `(log.append(x), said.append(log))`",
        "(held, said, held['log'] is said[0])",
    ),
    "a row in an object": (
        ("Jobs()", "`held.rows.append(row)`", "(held.log.append(state), row.update(s=state))"),
        "[mine: Any] = `half(held).rows[-1]`\n  `(said.append(mine), held.rows.append(row))`",
        "(held.log, held.rows, said, held.rows[0] is said[0])",
    ),
    "a new row of the long line": (
        ("[]", "`None`", "held.append(dict(s=state))"),
        "[mine: Any] = `half(held)[0]`\n  `(said.append(mine), mine.update(by=x))`",
        "(held, said, held[0] is said[0])",
    ),
    "a new row that it goes on to change": (
        ("[]", "`None`", "(held or held.append(row), held[0].update(s=state))"),
        "[mine: Any] = `half(held)[0]`\n  `(said.append(mine), mine.update(by=x))`",
        "(held, said, held[0] is said[0])",
    ),
}


def write(folder: Path, line: str, asks: str) -> Path:
    (held, begins, does), text, told = LINES[line]
    program = folder / "p.kedi"
    held = held.replace("{{", "{").replace("}}", "}")
    program.write_text(
        PROGRAM.format(held=held, begins=begins, does=does, line=text, told=told, asks=ASKS[asks])
    )
    return program


@pytest.mark.parametrize("asks", ASKS)
@pytest.mark.parametrize("line", LINES)
def test_a_line_finds_the_half_of_what_another_does(
    line: str, asks: str, tmp_path: Path, script: Script
) -> None:
    run = durable(write(tmp_path, line, asks), tmp_path, script)
    first = run("whole")
    assert first.startswith("fig / ")
    assert [run("whole"), run("whole")] == [first, first]


def starts(program: Path, journal: Path, **more: str) -> subprocess.CompletedProcess[str]:
    paths = [str(SRC), str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths)), **more}
    command = [sys.executable, "-c", CUT, str(program), str(journal)]
    return subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("who", ["long", "short"])
@pytest.mark.parametrize("line", LINES)
def test_the_run_is_cut_in_one_of_them(line: str, who: str, tmp_path: Path) -> None:
    """It goes on as the run would have, or stops: what the lines did is nowhere twice, and never
    lost. A lenient run goes back to before the records that do not fit, and is right then."""
    program, journal = write(tmp_path, line, "the program"), tmp_path / "journal.sqlite"
    whole = starts(program, tmp_path / "whole.sqlite").stdout
    assert whole.startswith("fig / ")
    assert starts(program, journal, CUT=who).returncode == 9
    again, third = starts(program, journal), starts(program, journal)
    if again.returncode:
        assert "Divergence" in again.stderr and third.returncode, again.stderr[-2000:]
        back = starts(program, journal, DIVERGENCE="lenient")
        assert "Going back to before that" in back.stderr, back.stderr[-2000:]
        assert [back.stdout, starts(program, journal).stdout] == [whole, whole]
    else:
        assert again.stdout == third.stdout == whole


@pytest.mark.parametrize("line", ["a row beside it", "another part", "the inner list"])
def test_the_line_around_them_is_cut_and_runs_again(line: str, tmp_path: Path) -> None:
    """Its record tells what they did, though it began again after that."""
    program = write(tmp_path, line, "a procedure that a line calls")
    journal = tmp_path / "journal.sqlite"
    whole = starts(program, tmp_path / "whole.sqlite").stdout
    assert whole.startswith("fig / ")
    assert starts(program, journal, CUT="around").returncode == 9
    later = [starts(program, journal) for _ in range(3)]
    assert [start.stdout for start in later] == [whole] * 3, later[-1].stderr[-2000:]


THREE = """```
import threading
FIRST, SECOND, THIRD, OVER = (threading.Event() for _ in range(4))

def changes(row):  # it is in the middle of its work as `puts` begins, and ends before that
    row["half"] = True
    FIRST.set()
    THIRD.wait(3)
    row["whole"] = True

def puts(held, row):
    held.append(row)
    SECOND.set()
    OVER.wait(3)
    return row
```
@one(x: str) -> str:
  > tool:
      risk: read_only
  [row: Any] = `{"x": x}`
  `held.append(row)`
  `changes(row)`
  `OVER.set()`
  = done <x>
@two(x: str) -> str:
  > tool:
      risk: read_only
  `FIRST.wait(3)`
  [row: Any] = `puts(held, {"x": x})`
  `row.update(end=x)`
  = done <x>
@three(x: str) -> str:
  > tool:
      risk: read_only
  `SECOND.wait(3)`
  `held.append(x)`
  `THIRD.set()`
  = done <x>
[held: Any] = `[]`
> approval: allow
> use: one
> use: two
> use: three
[a] << Call one(1) two(2) three(3)
[b] << Name a fruit, after <a>
= <b> / <`held`>
"""


def test_a_line_begins_in_the_middle_of_one_that_ends_before_it(
    tmp_path: Path, script: Script
) -> None:
    """Its record says which objects the other was at work on then. And the record of a line that
    finds the list with the half of what this one does names the list."""
    program = tmp_path / "p.kedi"
    program.write_text(THREE)
    run = durable(program, tmp_path, script)
    first = run("whole")
    assert first.startswith("fig / ")
    assert [run("whole"), run("whole")] == [first, first]
