"""The program's bindings around code that a resume answers from a record without running it.

A tool, a hook's handlers and an approval handler can change a value the program binds: a list a
tool was given, a number a Kedi procedure that a handler calls counts in. Their records hold what
they return, and what they do to the values of the preludes (:mod:`kedi_durable.prelude`), but not
this, so a resume would go on without the change, and with no error. A :class:`Window` tells that a
value changed, and the run stops.

Whose change it is: a Python line that runs at the same time (parallel requests, a map) records
what it does to a value itself (:mod:`kedi_durable.writes`), and so does the line that finds a
value changed; a change no line's record holds was made in the window. A line that runs *inside*
the window (a procedure a handler calls) does not count: a resume does not reach it.

Not seen: a value pickle cannot write (a connection, a lock), and what an object keeps to itself
that only a calling procedure holds.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Set
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import BuiltinFunctionType, FunctionType, ModuleType
from typing import Any

from kedi.promise import KediPromise

from . import codec
from .contents import Look, look
from .objects import ATOMS, holds_the_same, writes_itself
from .writes import Write, Writes

_open: ContextVar[tuple[Window, ...]] = ContextVar("kedi_durable_windows", default=())


def open_windows() -> tuple[Window, ...]:
    """The windows this code runs in."""
    return _open.get()


@dataclass(frozen=True)
class _Value:
    name: str
    runtime: Any  # the program it is a value of
    value: Any
    look: Look


class Window:
    """``scopes``: the scopes the running statement sees, each with its program's runtime.
    ``own`` gives the objects of the preludes, which a binding can be, or hold.
    ``handler``: an approval handler that is told of a recorded answer, so it keeps its own state
    across a resume, and what it does to itself is not a change the run would lose."""

    def __init__(
        self,
        writes: Writes,
        scopes: list[tuple[Any, dict[str, Any]]],
        own: Callable[[], codec.Own] = lambda: codec.NOTHING,
        handler: Any = None,
    ) -> None:
        self._writes = writes
        self._scopes = [scope for _, scope in scopes]
        self._own = own
        self._handler = handler
        self._assigned: list[str] = []
        self._opening = writes.open_window()
        self._values: dict[int, _Value] = {}  # by their ids
        names = own()
        for owner, scope in scopes:
            for name, raw in list(dict.items(scope)):
                value = codec.settled(raw)
                # A value that cannot change in place can only be assigned over: see `assigned`.
                if id(value) in self._values or id(value) in names.names or _is_fixed(value):
                    continue
                self._values[id(value)] = _Value(name, owner, value, look(value, owner, names))
        self._opened = writes.moment()

    @contextmanager
    def running(self) -> Iterator[None]:
        token = _open.set((*_open.get(), self))
        try:
            yield
        finally:
            _open.reset(token)

    def close(self) -> None:
        self._writes.close_window()

    def held(self, objects: Set[int]) -> dict[int, str]:
        """Which of the objects (by their ids) the program's bindings held, and no value of a
        prelude, before the code ran. Each with the binding."""
        return {
            ident: value.name
            for value in self._values.values()
            for ident in (value.look.met.keys() & objects) - value.look.stops
        }

    def assigned(self, owner: Any, name: str) -> None:
        """Kedi or Python inside the window assigned a binding of ``owner``."""
        if any(scope is owner for scope in self._scopes):
            self._assigned.append(name)

    def changed(self) -> list[str]:
        """The names of the values the code in the window changed."""
        closing, own = self._writes.moment(), self._own()
        now = [
            (value, look(value.value, value.runtime, own))
            for ident, value in self._values.items()
            if ident not in own.names  # what becomes of these is told for the preludes
        ]
        between = self._writes.between(self._opening, self._writes.moment())
        writes = [write for write in between if self not in write.inside]
        found = set(self._assigned)
        for value, left in now:
            was = value.look
            if left.mark == was.mark or not isinstance(was.mark, bytes):
                continue
            if value.value is self._handler:
                continue
            if not isinstance(left.mark, bytes):
                recorded = _was_spoiled(was, writes)
            else:
                recorded = all(
                    self._recorded(
                        value, item, was.inside(ident), left.inside(ident), closing, writes
                    )
                    for ident, (_, item) in left.met.items()
                )
            if not recorded:
                found.add(value.name)
        return sorted(found)

    def _recorded(
        self, value: _Value, item: Any, was: Any, now: Any, closing: float, writes: list[Write]
    ) -> bool:
        """Whether an object of a value is as it was (its own contents), or lines' records account
        for the change: between the lines that could write it, and before the first and after the
        last, it must not have changed. (None: other records tell of it, or it was not there.)"""

        def same(one: Any, other: Any) -> bool:
            if one is None or other is None or holds_the_same(type(item), one, other):
                return True
            if not writes_itself(type(item)):
                return False
            # Such a class can make what it writes anew every time.
            marks = {look(each, value.runtime).mark for each in (one, other)}
            return len(marks) == 1 and isinstance(*marks, bytes)

        if was is not None and same(was, now):
            return True
        state, covered = was, float(self._opened)
        for write in writes:
            if not write.has(id(item)):
                continue
            found, left = write.states(id(item))
            if write.began > covered and not same(state, found):
                return False
            if write.ended >= covered:
                state, covered = left, write.ended
        return covered > closing or same(state, now)


def _was_spoiled(was: Look, writes: list[Write]) -> bool:
    """Whether a line did it that a value cannot be written any more. One that runs can hold a lock
    of an object in the value for a while, and one that is over stops the run itself."""
    return any(
        (write.left is None or not isinstance(write.left.mark, bytes))
        and any(map(write.has, was.met))
        for write in writes
    )


def _is_fixed(value: Any) -> bool:
    return type(value) in ATOMS or isinstance(
        value, (ModuleType, type, FunctionType, BuiltinFunctionType, KediPromise)
    )
