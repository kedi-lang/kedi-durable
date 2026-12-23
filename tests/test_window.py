"""Whose change a changed value is: the code in a window's, or a line's whose record holds it."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from typing import Any

from kedi.promise import KediPromise

from kedi_durable import codec, contents
from kedi_durable.window import Window, open_windows
from kedi_durable.writes import Target, Writes


class Values:
    """What a line can change: the objects it names."""

    def __init__(self, *objects: Any) -> None:
        self.objects = objects

    def found(self) -> dict[Target, tuple[Any, Any]]:
        return {("object", id(o)): (o, contents.mark(o, None)) for o in self.objects}

    def left(self) -> dict[Target, Any]:
        return {("object", id(o)): contents.mark(o, None) for o in self.objects}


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
    window = program.window(own=codec.Own({id(log): ((0, ("main", "LOG"), 0), log)}))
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


def test_the_log_keeps_no_write_when_no_window_is_open() -> None:
    program = Program()
    window = program.window()
    with program.line():
        pass
    assert len(program.writes._writes) == 1
    window.close()
    assert program.writes._writes == []
    with program.line():
        assert len(program.writes._writes) == 1  # a window can open while it runs
    assert program.writes._writes == []
