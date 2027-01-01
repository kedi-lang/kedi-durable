"""Whose change a changed value is: the code in a window's, or a line's whose record holds it."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from typing import Any

import pytest
from kedi.promise import KediPromise

from kedi_durable import codec, contents
from kedi_durable.window import Window, open_windows
from kedi_durable.writes import Writes


class Values:
    """What a line can change: the objects it names."""

    def __init__(self, *objects: Any) -> None:
        self.objects = objects

    def found(self) -> dict[int, contents.Look]:
        return {id(o): contents.look(o, None) for o in self.objects}

    left = found


class Program:
    """A program with one list, ``seen``."""

    def __init__(self) -> None:
        self.writes = Writes()
        self.seen: list[str] = []
        self.scope: dict[str, Any] = {"seen": self.seen}

    def window(self, **options: Any) -> Window:
        return Window(self.writes, [(None, self.scope)], **options)

    @contextmanager
    def line(self) -> Iterator[None]:
        with self.writes.line(open_windows(), Values(self.seen)):
            yield


OURS = ["seen"]


def test_a_window_names_the_programs_values_that_changed() -> None:
    pending: Future[Any] = Future()
    answered: Future[Any] = Future()
    answered.set_result({"w": {"temp": 21}})
    program = Program()
    outer: dict[str, Any] = {"n": 1, "far": [1]}
    program.scope.update(
        answer=KediPromise(answered, "w"), waits=KediPromise(pending, "x"), text="a"
    )
    window = Window(program.writes, [(None, program.scope), (None, outer)])
    program.scope["text"] = "b"  # the program goes on beside the window, and assigns
    program.scope["later"] = []
    pending.set_result({"x": [1]})
    assert window.changed() == []
    program.seen.append("a")
    outer["far"].append(2)
    codec.settled(program.scope["answer"])["temp"] = 22
    window.assigned(outer, "n")
    window.assigned({"n": 1}, "local")  # a binding of a procedure the code calls
    assert window.changed() == ["answer", "far", "n", "seen"]


def test_a_binding_that_is_or_holds_a_preludes_object_did_not_change_with_it() -> None:
    """What becomes of the object is told for the prelude (``prelude.Preludes``)."""
    program = Program()
    log: list[str] = []
    program.scope.update(log=log, table={"log": log})
    own = codec.Own({id(log): ((0, ("main", "LOG"), 0), log)})
    window = program.window(own=lambda: own)
    log.append("a")
    assert window.changed() == []
    program.scope["table"]["other"] = 1
    assert window.changed() == ["table"]


def test_a_line_beside_a_window_records_its_own_change() -> None:
    program = Program()
    window = program.window()
    with program.line():
        program.seen.append("line")
        assert window.changed() == []  # the line runs still: its record will hold this
    assert window.changed() == []
    with program.line():
        program.seen.append("line")
    assert window.changed() == []
    program.seen.append("window")
    assert window.changed() == OURS


def test_a_change_before_or_between_lines_is_the_windows() -> None:
    program = Program()
    window = program.window()
    program.seen.append("window")
    with program.line():
        program.seen.append("line")
        assert window.changed() == OURS  # the line found the change, and records its own only
    assert window.changed() == OURS

    program, reads = Program(), []
    window = program.window()
    with program.line():
        program.seen.append("line")
    program.seen.append("window")
    with program.line():
        reads.append(len(program.seen))
    assert reads == [2] and window.changed() == OURS


def test_a_line_that_was_given_a_part_of_a_value_records_its_change() -> None:
    program, row = Program(), {"n": 1}
    program.scope["rows"] = [row]
    window = program.window()
    with program.writes.line((), Values(row)):
        row["line"] = 1
    with program.writes.line((), Values(program.scope["rows"])):
        program.scope["rows"].append("line")
    assert window.changed() == []
    row["window"] = 1
    assert window.changed() == ["rows"]


def test_a_line_that_comes_to_an_object_by_way_of_another_line() -> None:
    """One line puts the rows into a queue, and one that runs all the time takes them from there."""
    program, row = Program(), {"n": 1}
    program.scope |= {"rows": [row], "queue": []}
    rows, queue = program.scope["rows"], program.scope["queue"]
    window = program.window()
    with program.writes.line((), Values(queue)):
        with program.writes.line((), Values(rows, queue)):
            queue.append(rows[0])
        queue[0]["done"] = True
    assert window.changed() == []


def test_a_line_that_puts_a_value_back_as_it_was() -> None:
    """What it was in between was there for a window that opened, and for a line that began."""
    program = Program()
    with program.line():
        program.seen.append("for a while")
        window = program.window()
        program.seen.pop()
    assert window.changed() == []
    window = program.window()
    with program.line():
        program.seen.append("for a while")
        beside = program.line()
        with beside:
            assert window.changed() == []
        program.seen.pop()
    assert window.changed() == []
    program.seen.append("window")
    with program.line(), program.line():
        pass
    assert window.changed() == OURS


def test_a_window_that_takes_back_what_a_line_did_changes_the_value() -> None:
    """The value is as it was when the window opened, and a resume would do the line's part."""
    program = Program()
    window = program.window()
    with program.line():
        program.seen.append("line")
    program.seen.pop()
    assert window.changed() == OURS


def test_a_part_of_a_value_that_a_prelude_holds_for_a_while() -> None:
    """The preludes' records tell of it then, and lines of the rest of the value."""
    program, row = Program(), {"n": 1}
    rows = program.scope["rows"] = [row]
    names: dict[int, Any] = {}
    window = program.window(own=lambda: codec.Own(dict(names)))
    with program.writes.line((), Values(rows)):
        rows.append({"n": 2})
    names[id(row)] = (0, ("main", "LOG"), 1), row
    row["tool"] = 1
    assert window.changed() == []
    names[id(rows)] = (0, ("main", "HELD"), 0), rows
    rows.append({"n": 3})
    assert window.changed() == []
    names.clear()
    program.writes.recorded(lambda: contents.look(rows, None))
    assert window.changed() == []
    row["window"] = 1
    assert window.changed() == ["rows"]


class Closes:
    def __init__(self) -> None:
        self.closed = False

    def __getstate__(self) -> dict[str, Any]:
        if self.closed:
            raise TypeError("closed")
        return {"closed": False}


@pytest.mark.parametrize("change", ["a lock", "a closed row"])
def test_a_value_that_cannot_be_written_any_more(change: str) -> None:
    def spoil() -> None:
        if change == "a lock":
            rows.append(threading.Lock())
        else:
            row.closed = True

    program, row = Program(), Closes()
    rows = program.scope["rows"] = [row, {"n": 1}]
    window = program.window()
    spoil()
    assert window.changed() == ["rows"]

    program, row = Program(), Closes()
    rows = program.scope["rows"] = [row, {"n": 1}]
    window = program.window()
    with program.writes.line((), Values(rows)):
        spoil()
        assert window.changed() == []  # a line that did it stops the run itself


class Counted:
    """Its state is a new list every time."""

    def __init__(self) -> None:
        self.n = 0

    def __getstate__(self) -> dict[str, Any]:
        return {"n": [self.n]}


def test_a_value_whose_class_writes_it_anew_every_time() -> None:
    program, counted = Program(), Counted()
    rows = program.scope["rows"] = [counted]
    window = program.window()
    for _ in range(2):
        with program.writes.line((), Values(rows)):
            rows.append("line")
    assert window.changed() == []
    counted.n += 1
    assert window.changed() == ["rows"]


def test_a_line_that_was_running_when_a_window_opened_records_the_change() -> None:
    program = Program()
    with program.line():
        program.seen.append("line")
        window = program.window()
        program.seen.append("line, or the window: the line records both")
        assert window.changed() == []
    assert window.changed() == []
    program.seen.append("window")
    assert window.changed() == OURS


def test_a_line_that_found_a_change_records_it() -> None:
    """A line that only reads the value records a change made while it ran: it left the value in
    another state than it found it in."""
    program = Program()
    window = program.window()
    with program.line():
        program.seen.append("window")
    assert window.changed() == []


def test_a_line_inside_a_window_does_not_count_for_it() -> None:
    """A procedure a handler calls: its line is recorded, and a resume does not reach it. For a
    window beside, it is another's."""
    program = Program()
    window, beside = program.window(), program.window()
    with window.running(), program.line():
        program.seen.append("inner line")
    assert window.changed() == OURS
    assert beside.changed() == []


class Remembers:
    """An approval handler, told of a recorded answer on a resume (`restore`)."""

    def __init__(self) -> None:
        self.allowed: list[str] = []


def test_a_handler_that_restores_itself_may_change() -> None:
    program = Program()
    handler = program.scope["policy"] = Remembers()
    window, other = program.window(handler=handler), program.window()
    handler.allowed.append("note")
    assert window.changed() == []
    assert other.changed() == ["policy"]


def test_what_is_kept_of_the_lines_that_are_over() -> None:
    program = Program()

    def kept() -> list[tuple[Any, Any]]:
        changes = [each for known in program.writes._changes.values() for each in known]
        return [(change.found, change.left) for change in changes]

    window = program.window()
    with program.line():
        pass
    assert kept() == []
    for n in range(20):
        with program.line():
            program.seen.append(n)
    assert kept() == [([], [*range(20)])]  # one change, however many lines made it
    later = program.window()
    with program.line():
        program.seen.append("line")
    assert [len(left) for _, left in kept()] == [20, 21]  # the later window needs the last alone
    program.seen.append("window")
    assert window.changed() == later.changed() == OURS
    window.close()
    assert [len(left) for _, left in kept()] == [21]
    later.close()
    assert kept() == []
    with program.line():
        program.seen.append("line")
    assert kept() == []
