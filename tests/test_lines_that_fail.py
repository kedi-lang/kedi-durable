"""A line raises while others are in the middle of their work, and the run starts again."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from kedi import app
from kedi.errors import KediExecutionError
from test_programs import Script, script

import kedi_durable

__all__ = ["script"]

PROGRAM = """```
import kedi, os, threading, time
READY, AT_WORK, OVER = threading.Event(), threading.Event(), threading.Event()
LOG, GROUP, COUNT = [], [], {"n": 0}

def row(x, *more):
    made = {"x": x}
    for rows in (LOG, *more):
        rows.append(made)
    return made

def half_done(value):
    \"\"\"It does the half of its work, and the rest once the line beside it is over.\"\"\"
    value["half"] = True
    AT_WORK.set()
    OVER.wait(3)
    time.sleep(0.2)
    COUNT["n"] += 1

def fails(tag):
    \"\"\"It raises after a part of its work, as long as the environment says so.\"\"\"
    AT_WORK.wait(3)
    LOG.append(tag)
    if os.environ.get("DOWN"):
        OVER.set()
        # (A tool's ConnectionError goes to the model, which reads it.)
        raise {"read": ConnectionError}.get(os.environ["DOWN"], RuntimeError)("down")

@kedi.tool(risk="read_only")
def tool(x: str) -> str:
    \"\"\"It fails at once, and takes its time when it does not.\"\"\"
    if not os.environ.get("DOWN"):
        time.sleep(1)
    LOG.append(x)
    OVER.set()
    if os.environ.get("DOWN"):
        raise RuntimeError("down")
    return x

def told():
    return sorted(map(str, LOG)), len(GROUP), COUNT["n"], all(held in LOG for held in GROUP)
```
@one(x: str) -> str:
  > tool:
      risk: read_only
  ONE
  = one <x>
@two(x: str) -> str:
  > tool:
      risk: read_only
  TWO
  = two <x>
> approval: allow
> use: one
> use: two
ASKS
[b] << Name a fruit, after <a>
= <b> / <`told()`>
"""
AT_ONCE = "[a] << Call one(1) two(2)"
APART = "[first] << Call one(1)\n[second] << Call two(2)\n[a] = <first> <second>"
HALF_DONE = "[held: Any] = `row(x)`\n  `half_done(held)`"
FAILS = "`fails(x)`\n  `OVER.set()`"
LATER = "`(AT_WORK.wait(3), OVER.wait(3), time.sleep(0.2), LOG.append(x))[0]`"
# A replay comes to what is after them once the calls beside this one are at work.
LINES = "\n  ".join(f"[r{number}] = `x + str({number})`" for number in range(150))
MADE = """[held: Any] = `(row(x), AT_WORK.set(), fails("made"))[0]`\n  `held.update(end=x)`"""


def starts(folder: Path, script: Script, one: str, two: str, asks: str) -> Any:
    program = folder / "p.kedi"
    text = PROGRAM.replace("ONE", one).replace("TWO", two).replace("ASKS", asks)
    program.write_text(text)

    def start(run_id: str | None = None, *, go_back: bool = False) -> str:
        script.asked = 0
        if run_id is None:
            return app.run_program_cli(str(program), adapter="pydantic", model=None, mode="agent")[
                1
            ]
        journal = folder / "journal.sqlite"
        ran = kedi_durable.run(
            program, run_id=run_id, journal=journal, mode="agent", go_back=go_back
        )
        return str(ran.result)

    return start


@pytest.mark.parametrize(
    "one, two, says",
    [(HALF_DONE, FAILS, "would have it twice"), (MADE, LATER, "Divergence")],
    ids=["had half of its work done", "comes to the value later"],
)
@pytest.mark.parametrize("asks", [AT_ONCE, APART], ids=["at once", "apart"])
def test_a_line_fails_beside_one_that(
    one: str,
    two: str,
    says: str,
    asks: str,
    tmp_path: Path,
    script: Script,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failed line runs again, and its record does not stand: what the other line had done by
    then is not lost with it. The run stops, or goes back once it may, and is right."""
    start = starts(tmp_path, script, one, two, asks)
    whole = start()
    monkeypatch.setenv("DOWN", "1")
    with pytest.raises(KediExecutionError, match="down"):
        start("r")
    monkeypatch.delenv("DOWN")
    for _ in range(2):
        with pytest.raises(KediExecutionError, match=says):
            start("r")
    assert start("r", go_back=True) == whole
    assert start("r") == whole


def test_a_tool_that_failed_has_not_come_to_the_value_again_as_a_later_state_is_put_there(
    tmp_path: Path, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    """That state holds what it did before it failed, and it will do that again. (If the other tool
    got to its line before the run ended, and it does not on a busy machine.)"""
    later = f"{LINES}\n  `(OVER.wait(3), time.sleep(0.2))[0]`\n  `LOG.append(x)`"
    start = starts(tmp_path, script, later, FAILS, "[a] << Call one(1) tool(2)")
    program = tmp_path / "p.kedi"
    program.write_text(program.read_text().replace("> use: two", "> use: tool"))
    whole = start()
    monkeypatch.setenv("DOWN", "1")
    with pytest.raises(KediExecutionError, match="down"):
        start("r")
    monkeypatch.delenv("DOWN")
    try:
        assert start("r") == whole
    except KediExecutionError as error:
        assert "Divergence" in str(error)
    assert [start("r", go_back=True), start("r")] == [whole] * 2


def test_a_row_that_two_values_hold_is_half_done_as_another_line_ends(
    tmp_path: Path, script: Script
) -> None:
    """Its record has both values as they were then, and a later start finds nothing to stop at."""
    one = f"[held: Any] = `row(x, GROUP)`\n  {LINES}\n  `READY.wait(3)`\n  `half_done(held)`"
    ends = "`READY.set()`\n  `(AT_WORK.wait(3), held.update(end=x))[0]`\n  `OVER.set()`"
    two = f"[held: Any] = `row(x)`\n  {ends}"
    start = starts(tmp_path, script, one, two, AT_ONCE)
    whole = start()
    assert [start("r"), start("r"), start("r", go_back=True)] == [whole] * 3


def test_a_line_failed_in_a_call_that_finished(
    tmp_path: Path, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model read the error, and the run ended. A later start does not do the line again, though
    it would not fail now."""
    start = starts(tmp_path, script, HALF_DONE, FAILS, AT_ONCE)
    monkeypatch.setenv("DOWN", "read")
    ended = start("r")
    monkeypatch.delenv("DOWN")
    assert [start("r"), start("r", go_back=True), start("r")] == [ended] * 3
