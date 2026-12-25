"""What the program's Python lines do to its values, for the units that run beside them.

A line's record holds what became of each value the line could change, from the state it found the
value in to the state it left it in, whoever changed the value meanwhile. A tool or a handler that
runs at the same time finds such a value changed too: :class:`~kedi_durable.window.Window` asks
here whether a line's record holds the change. It asks for each object in the value: a line can have
been given a part of it, by a binding of its own.

Moments are numbers that grow: what started after another thing started has the larger one.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from math import inf
from typing import Any, Protocol

from .contents import Look
from .objects import taker


@dataclass(eq=False)
class Write:
    """One value a Python line could change while it ran: how the line ``found`` it and ``left`` it.
    (``found`` is None where a record tells of the value, whatever it was. The looks keep what is in
    it, so no id is given to another object.)"""

    found: Look | None
    began: float
    inside: tuple[Any, ...]  # the windows the line ran in, whose own change this is
    left: Look | None = None  # None: it runs
    out: Mapping[int, Any] = field(default_factory=dict)  # what was in it, and is not by the end
    ended: float = inf

    def has(self, ident: int) -> bool:
        return any(ident in each.met for each in (self.found, self.left) if each is not None)

    def states(self, ident: int) -> tuple[Any, Any]:
        """The own contents of an object, as the line found it and left it. None: other records
        tell of it (the preludes'), or it was not there."""
        found = self.found and self.found.inside(ident)
        left = self.left and self.left.inside(ident)
        return found, self.out.get(ident) if left is None else left


class _Values(Protocol):
    """Values a line can change: looks at them before the line, and after it, by their ids."""

    def found(self) -> Mapping[int, Look]: ...

    def left(self) -> Mapping[int, Look]: ...


class Writes:
    """The writes of the lines that run now, and of those that ended while a window was open."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._moment = 0
        self._windows = 0
        self._writes: list[Write] = []

    def moment(self) -> int:
        with self._lock:
            return self._next()

    def _next(self) -> int:
        self._moment += 1
        return self._moment

    @contextmanager
    def line(self, inside: tuple[Any, ...], values: _Values) -> Iterator[None]:
        """While a line runs, or its record is done again: ``values`` are those it can change."""
        found = values.found()
        with self._lock:
            now = self._next()
            writes = {ident: Write(look, now, inside) for ident, look in found.items()}
            self._writes += writes.values()
        try:
            yield
        finally:
            ended = self.moment()  # a change after it is not surely in the line's record
            left = values.left()
            out = {ident: _taken_out(found[ident], left[ident]) for ident in found}
            with self._lock:
                for ident, write in writes.items():
                    write.left, write.out, write.ended = left[ident], out[ident], ended
                self._forget()

    def recorded(self, look: Callable[[], Look]) -> None:
        """The records told of a value as of one of a prelude's, and do no more: it is as this look
        finds it."""
        with self._lock:
            if self._windows:
                now = self._next()
                self._writes.append(Write(None, now, (), look(), ended=now))

    def open_window(self) -> int:
        with self._lock:
            self._windows += 1
            return self._next()

    def close_window(self) -> None:
        with self._lock:
            self._windows -= 1
            self._forget()

    def _forget(self) -> None:
        if not self._windows:
            self._writes = [write for write in self._writes if write.ended == inf]

    def between(self, since: float, until: float) -> list[Write]:
        """The writes between two moments, or in part of that time."""
        with self._lock:
            found = [each for each in self._writes if each.ended > since and each.began < until]
        return sorted(found, key=lambda write: write.began)


def _taken_out(found: Look, left: Look) -> dict[int, Any]:
    """The own contents of the objects that are in the first look at a value only, as they are."""
    out: dict[int, Any] = {}
    for ident in found.met.keys() - found.stops - left.met.keys():
        item = found.met[ident][1]
        with suppress(Exception):  # it cannot be written any more: the line's record will tell
            out[ident] = taker(type(item))(item)
    return out
