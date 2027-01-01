"""The order in which an attempt comes to the units that earlier ones recorded.

The tool calls of one answer run at the same time, and so do requests that do not need each other.
What one of them does to a value of the program, the others find there. An attempt comes to the
units in an order of its own: a call that slept for a second takes no time when it replays. A
Python line replays with the objects that this attempt has, so what it did to them must be there
when a unit that came after it goes on. (Everything else replays from its record alone.) So each
unit waits for the lines before it:

- one that ended in an earlier attempt, for those that ended before it (also where it runs again,
  because its approval is asked again, or it failed after it had changed something: the records
  after it hold what it did);
- one that did not, for all that ended: it goes on where they left the program.

The record of a unit can also hold what a line was given that ran beside it, and ended later. So a
line that other units ended beside comes twice: first where it began, to say which objects these
are, and the units that ended after that wait for it to have come.

It waits only for lines that this attempt comes to by itself. Those inside another line, a hook or
an approval come with that one, or never, if it ended: it replays as a whole. Those inside a
harness's turn come with the turn's calls: a finished turn makes them again. In one that was cut,
the harness makes them, in an order of its own (its model answers again), so a call waits only for
those of the turn that ran beside it.

To wait is safe, as every line had all it needed when it ended: the units before it. If a program
goes another way than it did, lines it recorded can stay away. So when nothing but such waits has
been going on for some seconds, a unit goes on without them, as if there were no order: what each
unit finds is checked in any case.
"""

from __future__ import annotations

import asyncio
import re
import sys
import threading
from bisect import bisect_left
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from concurrent.futures import Future, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import inf
from typing import Any

from kedi.engine import waiting
from kedi.promise import DependentFuture

from .bodies import acome_back, come_back, leave
from .naming import around, within
from .store import RecordedUnit

LIMIT = 5.0
"""How many seconds a unit waits while all that goes on in the program is waits."""


@dataclass(eq=False)
class _Map:
    """A map that waits for its body of that number. ``lines``: see :meth:`Order.lines_of`."""

    lines: Mapping[str, int]
    number: int
    wanted: Future[None] = field(default_factory=Future)


@dataclass(eq=False)
class _Waiter:
    key: str
    label: str
    until: float
    scopes: tuple[str, ...]
    around: frozenset[str]  # it, and the units it runs inside of: they wait with it
    come: Future[None] = field(default_factory=DependentFuture)


class Order:
    """``place``: where a unit ended in the order. None: it did not, or the program has its statement
    no more, so nothing waits for it."""

    def __init__(
        self, recorded: Mapping[str, RecordedUnit], place: Callable[[str], int | None]
    ) -> None:
        self._recorded = recorded
        self._lock = threading.Lock()
        self._places: dict[str, int] = {}  # of the units that ended and did not come yet
        self._due: set[str] = set()  # the lines among them that come by themselves
        # Those by what they come with: the program (""), or a line, a hook or an approval that
        # runs again. The next one is the last.
        self._scopes: dict[str, list[str]] = {}
        self._inside: dict[str, list[str]] = {}  # and by all that they ran inside of
        # The lines that others ended beside, and did not come yet to where they began; by scope,
        # the next one last.
        self._to_begin: set[str] = set()
        self._starts: dict[str, list[str]] = {}
        self._here: set[str] = set()  # the units that run, or replay, now
        self._waiting: list[_Waiter] = []
        self._late: set[str] = set()  # the lines that others went on without
        self._began: dict[str, float] = {}
        self._maps: list[_Map] = []
        for key, unit in recorded.items():
            at, scope = place(key), self._comes_with(key)
            for outer in (key, *around(key)):
                first = min(unit.seq if at is None else at, unit.began or inf)
                self._began[outer] = min(first, self._began.get(outer, first))
            if at is None:
                continue
            self._places[key] = at
            if unit.kind != "python" or scope is None:
                continue
            self._due.add(key)
            self._scopes.setdefault(scope, []).append(key)
            for outer in around(key):
                self._inside.setdefault(outer, []).append(key)
        ends = sorted(
            (at, key)
            for key, at in self._places.items()
            if recorded[key].kind not in ("model", "wait")
        )
        for scope, keys in self._scopes.items():
            keys.sort(key=self._places.__getitem__, reverse=True)
            beside = [key for key in keys if self._others_ended_beside(key, ends)]
            self._to_begin.update(beside)
            self._starts[scope] = sorted(beside, key=self._began.__getitem__, reverse=True)

    def _others_ended_beside(self, key: str, ends: list[tuple[int, str]]) -> bool:
        first = bisect_left(ends, (self._began[key], ""))
        last = bisect_left(ends, (self._places[key], ""))
        return any(not within(other, key) for _, other in ends[first:last])

    def _comes_with(self, key: str) -> str | None:
        scope, replays = "", False
        for outer in around(key):
            record = self._recorded.get(outer)
            ended = record is not None and record.status == "done"
            if outer.startswith(("tool:", "turn:")):  # it runs again also when it replays
                if replays and record is not None and record.status == "started":
                    return None  # a call the harness did not make again, in a turn that ended
                replays = replays or ended
            elif ended or replays:
                return None
            else:
                scope = outer
        return scope

    def began(self, key: str) -> float:
        """Where in the order the first thing that the unit did ended. One that no earlier attempt
        came to begins after all of them."""
        return self._began.get(key, inf)

    def _apart(self, key: str, other: str) -> bool:
        """Whether the two are in calls of a turn that was cut, and those did not run at the same
        time."""
        outer = one = two = ""
        for one, two in zip((*around(key), key), (*around(other), other), strict=False):
            if one != two:
                break
            outer = one
        turn = self._recorded.get(outer)
        if not outer.startswith("turn:") or (turn is not None and turn.status == "done"):
            return False
        return self.over(one) <= self.began(two) or self.over(two) <= self.began(one)

    def over(self, key: str) -> float:
        """Where the unit ended. One that did not ends after all others."""
        record = self._recorded.get(key)
        return inf if record is None or record.status == "started" else record.seq

    def is_late(self, line: str) -> bool:
        """Whether units that come after the line went on without it."""
        return line in self._late

    def lines_of(self, path: str) -> dict[str, int]:
        """The lines that are to come in the bodies of the map at ``path``, each with the number of
        its body."""
        body = re.compile(re.escape(path) + r">iteration:[^:]*:iteration (\d+)@").search
        with self._lock:
            return {key: int(at[1]) for key in self._due if (at := body(key))}

    @contextmanager
    def opens(self, lines: Mapping[str, int], number: int) -> Iterator[Future[None]]:
        """A map waits for its body of that number. Gives a future that is done once a unit waits
        for one of the ``lines`` in a later body."""
        opened = _Map(lines, number)
        with self._lock:
            self._maps.append(opened)
            self._tell(opened, self._waiting)
        try:
            yield opened.wanted
        finally:
            with self._lock:
                self._maps.remove(opened)

    def _tell(self, opened: _Map, waiting: Iterable[_Waiter]) -> None:
        lines, number = opened.lines, opened.number
        if not opened.wanted.done() and any(
            lines.get(key, 0) > number for waiter in waiting for key in self._before(waiter)
        ):
            opened.wanted.set_result(None)

    # A unit's turn ------------------------------------------------------------------------------

    def begins(self, line: Any) -> bool:
        """Wait until it is where a line began, if others ended before the line did. Returns whether
        that is so: they go on once it :meth:`has_begun`."""
        if line.key not in self._to_begin:
            return False
        self._comes(self._arrives(line, self._began[line.key]))
        return True

    def has_begun(self, line: str) -> None:
        with self._lock:
            self._to_begin.discard(line)
            self._wake()

    def comes(self, unit: Any, *, live: bool = True) -> bool:
        """Wait for the unit's turn. Returns whether it had to. ``live``: whether it can run. One
        that did not finish in a call that only replays fails there again, and does nothing."""
        return self._comes(self._arrives(unit, inf if live else 0))

    def _comes(self, waiter: _Waiter | None) -> bool:
        if waiter is None:
            return False
        bodies = leave()
        try:
            # On an event loop it cannot: what comes before the unit may need the loop to go on.
            with waiting(waiter.come):
                while not _on_a_loop() and not wait([waiter.come], LIMIT).done:
                    self._goes_without(waiter)
        finally:
            self._goes_on(waiter)
            come_back(bodies)
        return True

    async def acomes(self, unit: Any, *, live: bool = True) -> None:
        waiter = self._arrives(unit, inf if live else 0)
        if waiter is None:
            return
        come = asyncio.wrap_future(waiter.come)
        bodies = leave()
        try:
            with waiting(waiter.come):
                while not (await asyncio.wait([come], timeout=LIMIT))[0]:
                    self._goes_without(waiter)
        finally:
            self._goes_on(waiter)
            await acome_back(bodies)

    def leaves(self, key: str) -> None:
        """Nothing goes on in the unit any more. (Those after it can still have to wait: see
        :meth:`ended`.)"""
        with self._lock:
            self._here.discard(key)

    def ended(self, key: str) -> None:
        """The unit replayed, or ran. What it did not come to inside it does not come any more."""
        if self._due:
            with self._lock:
                self._here.discard(key)
                self._drop([key, *self._inside.pop(key, ())])

    def drop(self, keys: Collection[str]) -> None:
        """The records of these units are no part of the run any more: one that waits for its turn
        goes on where all the others left the program."""
        if self._due:
            with self._lock:
                for waiter in self._waiting:
                    if waiter.key in keys:
                        waiter.until = inf
                self._drop(keys)

    def stop(self) -> None:
        """The run stopped, and what waits is to be told of it."""
        with self._lock:
            self._drop(list(self._due))

    def _arrives(self, unit: Any, new: float) -> _Waiter | None:
        """What waits for the unit's turn, or None if that has come. ``new``: its place if it has
        none, or where it began."""
        if not self._due:
            return None
        with self._lock:
            # A request and a turn do nothing to the program; all that a procedure does is units.
            if unit.kind not in ("model", "turn") and not unit.reentrant:
                outer = around(unit.key)
                # What runs in a unit that has a place belongs there. An approval comes before
                # its call, also if it was asked again when a part of that had run.
                at = new if unit.key in self._to_begin else self._places.get(unit.key, new)
                places = [at]
                places += [self._places.get(key, inf) for key in outer]
                places += [self._places.get(key, inf) for key in self._inside.get(unit.about, ())]
                scopes = ("", *(key for key in outer if key in self._scopes))
                mine = frozenset((unit.key, *outer))
                waiter = _Waiter(unit.key, unit.label, min(places), scopes, mine)
                if not self._is_next(waiter):
                    self._waiting.append(waiter)
                    for opened in self._maps:
                        self._tell(opened, [waiter])
                    return waiter
            self._here.add(unit.key)
            return None

    def _before(self, waiter: _Waiter) -> Iterator[str]:
        """The lines to end, or to begin, before the waiter."""
        for lines, due, at in (
            (self._scopes, self._due, self._places),
            (self._starts, self._to_begin, self._began),
        ):
            for scope in waiter.scopes:
                keys = lines.get(scope, [])
                while keys and keys[-1] not in due:
                    keys.pop()
                for key in reversed(keys):
                    if key not in due:
                        continue
                    if at[key] >= waiter.until:
                        break
                    if key not in waiter.around and not self._apart(waiter.key, key):
                        yield key

    def _is_next(self, waiter: _Waiter) -> bool:
        return next(self._before(waiter), None) is None

    def _drop(self, keys: Iterable[str]) -> None:
        for key in keys:
            self._due.discard(key)
            self._to_begin.discard(key)
            self._places.pop(key, None)
        self._wake()

    def _wake(self) -> None:
        for waiter in [waiter for waiter in self._waiting if self._is_next(waiter)]:
            waiter.come.set_result(None)
            self._came(waiter)

    def _came(self, waiter: _Waiter) -> None:
        self._waiting.remove(waiter)
        self._here.add(waiter.key)

    def _goes_on(self, waiter: _Waiter) -> None:
        with self._lock:
            if waiter in self._waiting:
                self._came(waiter)

    def _goes_without(self, waiter: _Waiter) -> None:
        """If nothing goes on in the program but waits, the lines before this unit that are not
        among them do not come any more."""
        with self._lock:
            wait_too = {key for other in self._waiting for key in other.around}
            if not self._here <= wait_too:
                return
            gone = [key for key in self._before(waiter) if key not in wait_too]
            labels = [self._recorded[key].label for key in gone[:1]]
            self._late.update(gone)
            self._drop(gone)
        for label in labels:
            _warn(waiter.label, label)


def _warn(waiter: str, missed: str) -> None:
    print(
        f"kedi-durable: warning: {waiter} waited for {missed}, which came before it in an earlier "
        "attempt, and this one has not come to that; going on without it",
        file=sys.stderr,
        flush=True,
    )


def _on_a_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True
