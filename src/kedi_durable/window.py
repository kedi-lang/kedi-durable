"""The program's values around code that a resume answers from a record without running it.

A tool, a hook's handlers and an approval handler can change a value of the prelude, or one the
program binds: a list a handler appends to, a number a Kedi procedure it calls counts in. Their
records hold their results only, so a resume would go on without the change, and with no error.
A :class:`Window` tells that a value changed, and the run stops.

Whose change it is: a Python line that runs at the same time (parallel requests, a map) records
what it does to a value itself (:mod:`kedi_durable.writes`), and so does the line that finds a
value changed; a change no line's record holds was made in the window. A line that runs *inside*
the window (a procedure a handler calls) does not count: a resume does not reach it.

Not seen: a value pickle cannot write (a connection, a lock), and what a closure, a Python module
or an object only a calling procedure holds keeps to itself.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from kedi.promise import KediPromise

from . import codec, prelude
from .writes import Target, Writes

_open: ContextVar[tuple[Window, ...]] = ContextVar("kedi_durable_windows", default=())


def open_windows() -> tuple[Window, ...]:
    """The windows this code runs in."""
    return _open.get()


@dataclass(frozen=True)
class _Value:
    space: str  # "prelude" or "program"
    name: str
    runtime: Any  # the program it is a value of
    value: Any
    mark: Any


class Window:
    """``scopes``: the scopes the running statement sees, each with its program's runtime.
    ``handler``: an approval handler that is told of a recorded answer, so it keeps its own state
    across a resume, and what it does to itself is not a change the run would lose."""

    def __init__(
        self,
        writes: Writes,
        runtime: Any,
        scopes: list[tuple[Any, dict[str, Any]]],
        handler: Any = None,
    ) -> None:
        self._writes = writes
        self._scopes = [scope for _, scope in scopes]
        self._handler = handler
        self._assigned: list[str] = []
        self._preludes = _preludes(runtime)
        self._opening = writes.open_window()
        self._values: dict[Target, _Value] = {}
        for owner, namespace in self._preludes:
            for name, value in prelude.data(namespace).items():
                self._values["prelude", id(namespace), name] = _Value(
                    "prelude", name, owner, value, codec.mark(value, owner)
                )
        for owner, scope in scopes:
            for name, raw in list(dict.items(scope)):
                value = codec.settled(raw)
                target = "object", id(value)
                # A value that cannot change in place can only be assigned over: see `assigned`.
                if target in self._values or isinstance(value, _FIXED):
                    continue
                self._values[target] = _Value(
                    "program", name, owner, value, codec.mark(value, owner)
                )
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

    def assigned(self, owner: Any, name: str) -> None:
        """Kedi or Python inside the window assigned a binding of ``owner``."""
        if any(scope is owner for scope in self._scopes):
            self._assigned.append(name)

    def changed(self) -> list[tuple[str, str]]:
        """The values the code in the window changed: whose they are, and their names."""
        closing = self._writes.moment()
        now = {target: self._now(target, value) for target, value in self._values.items()}
        line_ran = self._writes.line_ran(self._opening)
        closed = self._writes.moment()
        found = {("program", name) for name in self._assigned}
        for target, value in self._values.items():
            mark = now[target]
            if value.value is self._handler or value.mark is codec.OPAQUE:
                continue
            if mark is codec.OPAQUE and isinstance(value.value, codec.IMMUTABLE):
                continue  # a client the prelude makes on first use: every attempt makes its own
            if mark is _GONE and line_ran:
                continue
            if mark != value.mark and not self._recorded(target, value.mark, mark, closing, closed):
                found.add((value.space, value.name))
        if not line_ran:
            for _, namespace in self._preludes:
                found.update(
                    ("prelude", name)
                    for name in prelude.data(namespace)
                    if ("prelude", id(namespace), name) not in self._values
                )
        return sorted(found)

    def _now(self, target: Target, value: _Value) -> Any:
        if value.space == "program":
            return codec.mark(value.value, value.runtime)
        for _, namespace in self._preludes:
            if id(namespace) == target[1]:
                now = prelude.data(namespace)
                return codec.mark(now[value.name], value.runtime) if value.name in now else _GONE
        raise AssertionError(target)  # pragma: no cover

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


_FIXED = (*codec.IMMUTABLE, *prelude.CODE, KediPromise)
_GONE = object()


def _preludes(runtime: Any) -> list[tuple[Any, dict[str, Any]]]:
    """The preludes of the program and of the modules it imports, each with its runtime."""
    found: dict[int, tuple[Any, dict[str, Any]]] = {}
    for owner in (runtime, *getattr(runtime, "_module_runtimes", {}).values()):
        namespace = getattr(owner, "_prelude_env", None)
        if isinstance(namespace, dict):
            found.setdefault(id(namespace), (owner, namespace))
    return list(found.values())
