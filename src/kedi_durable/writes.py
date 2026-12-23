"""What the program's Python lines do to its values, for the units that run beside them.

A line's record holds what became of each value the line could change, from the state it found the
value in to the state it left it in, whoever changed the value meanwhile. A tool or a handler that
runs at the same time finds such a value changed too: :class:`~kedi_durable.window.Window` asks
here whether a line's record holds the change.

Moments are numbers that grow: what started after another thing started has the larger one.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from math import inf
from typing import Any, Protocol

Target = tuple[Any, ...]
"""A value: ``("prelude", <the prelude's id>, <name>)`` or ``("object", <the object's id>)``."""


@dataclass(eq=False)
class Write:
    """One value a Python line could change while it ran (see :func:`kedi_durable.codec.mark` for
    what tells one state from another)."""

    target: Target
    value: Any  # kept here, so its id is not given to another object
    found: Any
    began: float
    inside: tuple[Any, ...]  # the windows the line ran in, whose own change this is
    left: Any = None
    ended: float = inf


class _Values(Protocol):
    """Values a line can change: each with its mark before the line, and its mark after."""

    def found(self) -> Mapping[Target, tuple[Any, Any]]: ...

    def left(self) -> Mapping[Target, Any]: ...


class Writes:
    """The writes of the lines that run now, and of those that ended while a window was open."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._moment = 0
        self._windows = 0
        self._writes: list[Write] = []
        self._running = 0
        self._last_end = 0

    def moment(self) -> int:
        with self._lock:
            return self._next()

    def _next(self) -> int:
        self._moment += 1
        return self._moment

    @contextmanager
    def line(self, inside: tuple[Any, ...], *values: _Values) -> Iterator[None]:
        """While a line runs, or its record is done again: ``values`` are those it can change."""
        found = {target: value for part in values for target, value in part.found().items()}
        with self._lock:
            now = self._next()
            writes = [Write(target, *value, now, inside) for target, value in found.items()]
            self._writes += writes
            self._running += 1
        try:
            yield
        finally:
            ended = self.moment()  # a change after it is not surely in the line's record
            left = {target: mark for part in values for target, mark in part.left().items()}
            with self._lock:
                self._last_end = ended
                self._running -= 1
                for write in writes:
                    write.left = left[write.target]
                    write.ended = ended
                self._forget()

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

    def of(self, target: Target, since: float, until: float) -> list[Write]:
        """What the lines that ran between two moments, or in part of that time, did to a value."""
        with self._lock:
            found = [
                write
                for write in self._writes
                if write.target == target and write.ended > since and write.began < until
            ]
        return sorted(found, key=lambda write: write.began)

    def line_ran(self, since: float) -> bool:
        """Whether a line ran after ``since``: it may have given the prelude a new name."""
        with self._lock:
            return self._running > 0 or self._last_end > since
