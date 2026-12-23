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

from collections.abc import Iterator, Set
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import BuiltinFunctionType, FunctionType, ModuleType
from typing import Any

from kedi.promise import KediPromise

from . import codec
from .contents import OPAQUE, Look, look, mark, mark_of
from .objects import ATOMS
from .writes import Target, Writes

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
    mark: Any


class Window:
    """``scopes``: the scopes the running statement sees, each with its program's runtime.
    ``own``: the objects of the preludes, which a binding can be, or hold.
    ``handler``: an approval handler that is told of a recorded answer, so it keeps its own state
    across a resume, and what it does to itself is not a change the run would lose."""

    def __init__(
        self,
        writes: Writes,
        scopes: list[tuple[Any, dict[str, Any]]],
        own: codec.Own = codec.NOTHING,
        handler: Any = None,
    ) -> None:
        self._writes = writes
        self._scopes = [scope for _, scope in scopes]
        self._own = own
        self._handler = handler
        self._assigned: list[str] = []
        self._opening = writes.open_window()
        self._values: dict[Target, _Value] = {}
        for owner, scope in scopes:
            for name, raw in list(dict.items(scope)):
                value = codec.settled(raw)
                target = "object", id(value)
                # A value that cannot change in place can only be assigned over: see `assigned`.
                if target in self._values or id(value) in own.names or _is_fixed(value):
                    continue
                found = look(value, owner, own)
                self._values[target] = _Value(name, owner, value, found, mark_of(value, found))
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
        closing = self._writes.moment()
        now = {
            target: mark(value.value, value.runtime, self._own)
            for target, value in self._values.items()
        }
        closed = self._writes.moment()
        found = set(self._assigned)
        for target, value in self._values.items():
            was, left = value.mark, now[target]
            if value.value is self._handler or was is OPAQUE:
                continue
            if left != was and not self._recorded(target, was, left, closing, closed):
                found.add(value.name)
        return sorted(found)

    def _recorded(self, target: Target, was: Any, now: Any, closing: float, closed: float) -> bool:
        """Whether lines' records account for the change: between the lines that could write the
        value, and before the first and after the last, it must not have changed."""
        state, covered = was, float(self._opened)
        for write in self._writes.of(target, self._opening, closed):
            if self in write.inside:
                continue
            if write.began > covered and write.found != state:
                return False
            if write.ended >= covered:
                state, covered = write.left, write.ended
        return covered > closing or state == now


def _is_fixed(value: Any) -> bool:
    return type(value) in ATOMS or isinstance(
        value, (ModuleType, type, FunctionType, BuiltinFunctionType, KediPromise)
    )
