"""A short Python line and its record are one step for what runs beside them."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from threading import Event, Thread
from typing import Any

import pytest
from test_programs import Script, durable, script

from kedi_durable import bindings, steps
from kedi_durable.steps import Steps

__all__ = ["script"]


class Beside:
    """Something that goes on in a thread of its own."""

    def __init__(self, does: Callable[[], Any]) -> None:
        self.gave: Any = None
        self._thread = Thread(target=lambda: setattr(self, "gave", does()), daemon=True)
        self._thread.start()

    def is_over(self, within: float = 5.0) -> bool:
        self._thread.join(within)
        return not self._thread.is_alive()


def test_short_lines_do_not_meet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(steps, "MOMENT", 60.0)
    at_it, most = Steps(), []
    here: list[str] = []

    def line(key: str) -> None:
        at_it.begins(key)
        here.append(key)
        with at_it.code(key):
            time.sleep(0.002)
            most.append(len(here))
        most.append(len(here))
        here.remove(key)
        at_it.ends(key)

    lines = [Beside(lambda key=f"python:{n}": line(key)) for n in range(8)]
    assert all(each.is_over() for each in lines)
    assert most == [1] * 16


def test_the_record_of_another_unit_waits_for_a_short_line_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(steps, "MOMENT", 60.0)
    at_it, recorded = Steps(), []

    def tool() -> None:
        at_it.begins("tool:t")
        recorded.append("tool")
        at_it.ends("tool:t")

    assert not at_it.begins("python:a")
    with at_it.code("python:a"):
        beside = Beside(tool)
        assert not beside.is_over(0.05)
    recorded.append("line")
    at_it.ends("python:a")
    assert beside.is_over()
    assert recorded == ["line", "tool"]


def test_others_run_beside_a_long_line_and_it_waits_for_them_at_its_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(steps, "MOMENT", 0.05)
    at_it, goes_on = Steps(), Event()

    def long() -> None:
        at_it.begins("python:a")
        with at_it.code("python:a"):
            goes_on.wait()
        at_it.ends("python:a")

    line = Beside(long)
    while not at_it._until:
        time.sleep(0.001)
    assert at_it.begins("python:b")  # after the first moment of the long one, which still runs
    goes_on.set()
    assert not line.is_over(0.05)
    at_it.ends("python:b")
    assert line.is_over()
    assert not at_it.begins("python:c")


def test_a_line_that_ended_goes_before_the_next_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(steps, "MOMENT", 0.0)
    at_it, order = Steps(), []
    codes_end, waits = Event(), Event()

    def long() -> None:
        at_it.begins("python:long")
        with at_it.code("python:long"):
            codes_end.wait(5)
            waits.set()
        order.append("long")
        at_it.ends("python:long")

    def next_one(key: str) -> None:
        at_it.begins(key)
        order.append(key)
        at_it.ends(key)

    line = Beside(long)
    while not at_it._until.get("python:long"):
        time.sleep(0.001)
    at_it.begins("python:short")
    others = [Beside(lambda key=f"python:{n}": next_one(key)) for n in range(4)]
    codes_end.set()
    assert waits.wait(5)
    while "python:long" not in at_it._ended:
        time.sleep(0.001)
    at_it.ends("python:short")
    assert all(each.is_over() for each in [line, *others])
    assert order[0] == "long" and len(order) == 5


def test_what_runs_inside_a_line_does_not_wait_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(steps, "MOMENT", 60.0)
    at_it = Steps()
    at_it.begins("python:a")
    with at_it.code("python:a"):
        assert not at_it.begins("tool:python:a>>t")
        at_it.ends("tool:python:a>>t")
        assert not at_it.begins("python:tool:python:a>>t>>b")
        at_it.ends("python:tool:python:a>>t>>b")


def test_a_line_that_fails_is_looked_at_again_too() -> None:
    at_it = Steps()
    at_it.begins("python:a")
    with suppress(ValueError), at_it.code("python:a"):
        raise ValueError
    beside = Beside(lambda: at_it.begins("python:b"))
    assert not beside.is_over(0.05)
    at_it.ends("python:a")
    assert beside.is_over()
    assert beside.gave  # it had to wait


def test_nothing_waits_for_ever(monkeypatch: pytest.MonkeyPatch) -> None:
    """A record can wait for an answer whose request runs a tool, which waits for the record."""
    monkeypatch.setattr(steps, "LIMIT", 0.05)
    at_it = Steps()
    at_it.begins("python:a")
    beside = Beside(lambda: at_it.begins("tool:t"))
    assert beside.is_over()
    assert beside.gave


SHAPES = {
    "a prelude's list and dict": ("`(ROWS.append(row), BY.update({x: row}))`", "`sorted(BY)`"),
    "a binding": ("`results.append(row)`", "`len(results)`"),
}


@pytest.mark.parametrize("line, told", SHAPES.values(), ids=SHAPES)
def test_parallel_calls_with_short_lines_resume(
    line: str, told: str, tmp_path: Path, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The looks at the values take much longer than the lines: without steps the record of the
    line that ends first holds the rows of the others."""
    looks = bindings._look

    def slow(*args: Any) -> Any:
        time.sleep(0.005)
        return looks(*args)

    monkeypatch.setattr(bindings, "_look", slow)
    program = tmp_path / "p.kedi"
    program.write_text(
        f"""```
ROWS, BY = [], {{}}
```
@put(x: str) -> str:
  > tool:
      risk: read_only
  [row: Any] = `{{"x": x}}`
  {line}
  = done <x>
[results: Any] = `[]`
> approval: allow
> use: put
[a] << Call put(1) put(2) put(3) put(4)
[b] << Name a fruit, after <a>
= <b> / <{told}>
"""
    )
    run = durable(program, tmp_path, script)
    first = run("whole")
    assert first.startswith("fig / ")
    assert run("whole") == first
