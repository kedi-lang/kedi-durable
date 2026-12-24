"""Python lines that run at the same time do one step after another.

A run looks at the program's values before a line runs, and records them after it. Both take longer
than most lines do. So lines of parallel flows overlap here that would hardly ever meet in a plain
run, and the record of the one that ends first holds a part of what the other one did.

So while a line is looked at, runs for a moment, and is recorded, the units beside it wait with
their own looks and records: a short line and its record are one step for them. A long one (a slow
call in the line) runs beside others, as it does in a plain run. It costs a unit that comes in its
first moment that moment, and it waits for the short ones again when it ends. What runs inside a
line does not wait for that line, which goes on when it has ended.

Every wait ends by itself, so it may also be on an event loop: a line's code counts for that moment
only, and a look or a record (one can wait for an answer that a line put into a value) for a few
seconds.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from time import monotonic

from .naming import around

MOMENT = 0.01
"""For how many seconds of a line's code the others wait."""

LIMIT = 5.0
"""For how many seconds they wait for a look or a record."""


class Steps:
    """The units are named by their keys."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._until: dict[str, float] = {}  # by unit, until when the others wait for it

    def begins(self, unit: str) -> bool:
        """The unit is looked at from here on. Returns whether it had to wait for others."""
        waited, its_own = False, {unit, *around(unit)}
        with self._changed:
            while (left := self._left(its_own)) > 0:
                waited = True
                self._changed.wait(left)
            self._until[unit] = monotonic() + LIMIT
        return waited

    def ends(self, unit: str) -> None:
        with self._changed:
            if self._until.pop(unit, None) is not None:
                self._changed.notify_all()

    @contextmanager
    def step(self, unit: str) -> Iterator[None]:
        self.begins(unit)
        try:
            yield
        finally:
            self.ends(unit)

    @contextmanager
    def code(self, line: str) -> Iterator[None]:
        """The code of a line that began. After it, the line is looked at again."""
        with self._changed:
            self._until[line] = monotonic() + MOMENT
            self._changed.notify_all()
        try:
            yield
        finally:
            self.begins(line)

    def _left(self, its_own: set[str]) -> float:
        now = monotonic()
        beside = (until for unit, until in self._until.items() if unit not in its_own)
        return max((until - now for until in beside), default=0)
