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
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from math import inf
from typing import Any, Protocol

from .contents import Look
from .objects import holds_the_same, taker


@dataclass(eq=False)
class Change:
    """What became of the own contents of one object while a line ran. None: other records tell of
    it (the preludes'), or it was not in the values that the line was given, or the line runs still.
    ``inside``: the windows the line ran in, whose own change this is."""

    item: Any  # kept here, so its id is not given to another object
    found: Any
    left: Any
    began: float
    ended: float
    inside: tuple[Any, ...] = ()


class _Values(Protocol):
    """Values a line can change: looks at them before the line, and after it, by their ids."""

    def found(self) -> Mapping[int, Look]: ...

    def left(self) -> Mapping[int, Look]: ...


@dataclass(eq=False)
class _Line:
    """A line that runs, or whose record is done again."""

    looks: Mapping[int, Look]
    inside: tuple[Any, ...]
    began: float = 0
    ended: float = inf

    def has(self, ident: int) -> bool:
        return any(ident in look.met for look in self.looks.values())

    def _change(self, item: Any, found: Any, left: Any) -> Change:
        return Change(item, found, left, self.began, self.ended, self.inside)

    def so_far(self, item: Any) -> Change | None:
        for look in self.looks.values():
            if id(item) in look.met:
                return self._change(item, look.inside(id(item)), None)
        return None

    def changes(
        self, left: Mapping[int, Look], seen: Callable[[int], bool] | None
    ) -> Iterator[Change]:
        """What it changed, and the objects that others have ``seen`` meanwhile (by their ids),
        which can have been otherwise then. (None: no one saw any.)"""
        done: set[int] = set()
        for value, was in self.looks.items():
            now = left[value]
            if seen is None and was.mark == now.mark and [*was.met] == [*now.met]:
                continue
            for ident, (_, item) in {**was.met, **now.met}.items():
                if ident in done:
                    continue
                done.add(ident)
                before, after = was.inside(ident), now.inside(ident)
                if ident not in now.met:  # it was taken out of the value
                    with suppress(Exception):  # and cannot be written: the line's record will tell
                        after = taker(type(item))(item)
                told = before is None or after is None or (seen is not None and seen(ident))
                if told or not _is_same(item, before, after):
                    yield self._change(item, before, after)


class Writes:
    """What the lines do that run now, and did that ended while a window was open."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._moment = 0
        self._windows: list[int] = []  # the moments that the open ones opened at
        self._lines: list[_Line] = []
        self._changes: dict[int, list[Change]] = {}  # by the objects' ids

    def moment(self) -> int:
        with self._lock:
            return self._next()

    def _next(self) -> int:
        self._moment += 1
        return self._moment

    @contextmanager
    def line(self, inside: tuple[Any, ...], values: _Values) -> Iterator[None]:
        """While a line runs, or its record is done again: ``values`` are those it can change."""
        line = _Line(values.found(), inside)
        with self._lock:
            line.began = self._next()
            self._lines.append(line)
        try:
            yield
        finally:
            line.ended = self.moment()  # a change after it is not surely in the line's record
            left = values.left() if self._windows else {}
            with self._lock:
                self._lines.remove(line)
                if self._windows and left:
                    self._add(line.changes(left, self._seen_since(line.began)))

    def _seen_since(self, moment: float) -> Callable[[int], bool] | None:
        """Whether a window opened after the moment, or a line that had the object began or ended."""
        if any(opened > moment for opened in self._windows):
            return lambda ident: True
        lines = [line for line in self._lines if line.began > moment or line.ended < inf]
        changed = {ident for ident, all in self._changes.items() if all[-1].ended > moment}
        if not lines and not changed:
            return None
        return lambda ident: ident in changed or any(line.has(ident) for line in lines)

    def recorded(self, look: Callable[[], Look]) -> None:
        """The records told of a value as of one of a prelude's, and do no more: it is as this look
        finds it."""
        with self._lock:
            if self._windows:
                now, found = self._next(), look()
                self._add(
                    Change(item, None, found.inside(ident), now, now)
                    for ident, (_, item) in found.met.items()
                )

    def _add(self, changes: Iterable[Change]) -> None:
        for change in changes if self._windows else ():
            known = self._changes.setdefault(id(change.item), [])
            if known and (both := self._as_one(known[-1], change)) is not None:
                known[-1] = both
            else:
                known.append(change)

    def _as_one(self, one: Change, other: Change) -> Change | None:
        """Changes that follow one another, or that lines made at the same time, are one for every
        window that was open before them."""
        first, then = (one, other) if one.began < other.began else (other, one)
        if first.inside != then.inside or any(at > first.began for at in self._windows):
            return None
        if first.ended < then.began and not _is_same(first.item, first.left, then.found):
            return None
        last = then if first.ended < then.ended else first
        return replace(first, left=last.left, ended=last.ended)

    def open_window(self) -> int:
        with self._lock:
            opened = self._next()
            self._windows.append(opened)
            return opened

    def close_window(self, opened: int) -> None:
        with self._lock:
            self._windows.remove(opened)
            oldest = min(self._windows, default=inf)
            changes = [each for known in self._changes.values() for each in known]
            self._changes = {}
            self._add(each for each in changes if each.ended > oldest)

    def changed(self) -> set[int]:
        """The objects that lines which are over have changed, by their ids."""
        with self._lock:
            return set(self._changes)

    def of(self, item: Any, since: float, until: float) -> list[Change]:
        """What lines did to an object between two moments, or in part of that time."""
        with self._lock:
            running = [line.so_far(item) for line in self._lines]
            changes = [*self._changes.get(id(item), ()), *filter(None, running)]
        found = [each for each in changes if each.ended > since and each.began < until]
        return sorted(found, key=lambda change: change.began)


def _is_same(item: Any, one: Any, other: Any) -> bool:
    return one is None or other is None or holds_the_same(type(item), one, other)
