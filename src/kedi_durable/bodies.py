"""The bodies of a ``> map:``, which run one after another.

They can change a value together, and a resume does that again in the order in which they did. So
each one starts once the one before it has ended. A body can have a gap, though: its request failed,
and the bodies after it ran. What the gap needs runs on the next start, and has to find what those
did. So a body that comes to such a step lets them go first, as far as they are recorded, and goes
on after that. The requests of the loop itself are in the same place: a tool of one can wait for
what the bodies did. So a body that recorded something before it came to the answer that is missing
does not wait for that to start, and lets others go first where it does.

Still only one of them goes on at a time. What a body does that is no step of its own (``[last] :=
<x>``) is so done in the same order on every start.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, wait
from contextvars import ContextVar, copy_context
from functools import partial
from typing import TYPE_CHECKING, Any

from kedi.engine import waiting
from kedi.promise import DependentFuture

if TYPE_CHECKING:
    from .order import Order


class Bodies:
    """``path``: the call path of the map. ``unit``: the one that it runs in."""

    def __init__(self, order: Order, path: str, unit: object) -> None:
        self.unit = unit
        self._order = order
        self._lines = order.lines_of(path)
        self._last = max(self._lines.values(), default=0)
        self._lock = threading.Lock()
        self._runs: _Body | None = None
        self._wait: dict[_Body, Future[None]] = {}  # those that are to go on after it

    def starts(
        self, index: int, engine: Any, needs: Sequence[Future[Any]], body: Callable[[], Any]
    ) -> Future[Any]:
        """Start the body of that index, once what it ``needs`` has come. Returns when the next one
        may start."""
        job, number = partial(self._run, index, body), index + 1
        if number in self._lines.values():
            needs = ()
        if number >= self._last:
            future = engine.schedule(needs, job)
            with waiting(future):
                wait([future])
            return future
        with self._order.opens(self._lines, number) as later:
            # (A sequential engine runs a job where it is made, and this one may have to wait.)
            parallel = engine.parallel
            future = engine.schedule_control(job, needs) if parallel else _in_a_thread(job)
            with waiting(future):
                wait([future, later], return_when=FIRST_COMPLETED)
        return future

    def _run(self, index: int, body: Callable[[], Any]) -> Any:
        this = _Body(self, index)
        with waiting(come := self.take(this)):
            come.result()
        token = _bodies.set((*_bodies.get(), this))
        try:
            return body()
        finally:
            _bodies.reset(token)
            this.ends()

    def take(self, body: _Body) -> Future[None]:
        """Done once no other body goes on."""
        come: Future[None] = DependentFuture()
        with self._lock:
            if self._runs is None:
                self._runs = body
                come.set_result(None)
            else:
                self._wait[body] = come
        return come

    def leave(self, body: _Body) -> None:
        with self._lock:
            self._wait.pop(body, None)
            if self._runs is body:
                self._runs = min(self._wait, key=lambda other: other.index, default=None)
                if self._runs is not None:
                    self._wait.pop(self._runs).set_result(None)


class _Body:
    """One body that runs. Its steps can wait at the same time."""

    def __init__(self, bodies: Bodies, index: int) -> None:
        self.index = index
        self.unit = bodies.unit
        self._bodies = bodies
        self._lock = threading.Lock()
        self._waits = 0
        self._is_over = False

    def waits(self) -> None:
        with self._lock:
            self._waits += 1
            if self._waits == 1 and not self._is_over:
                self._bodies.leave(self)

    def goes_on(self) -> Future[None] | None:
        with self._lock:
            self._waits -= 1
            return None if self._waits or self._is_over else self._bodies.take(self)

    def ends(self) -> None:
        with self._lock:
            self._is_over = True
            self._bodies.leave(self)


_bodies: ContextVar[tuple[_Body, ...]] = ContextVar("kedi_durable_bodies", default=())
"""The bodies that the code runs in, the outermost first."""


def leave() -> Sequence[_Body]:
    """The running code waits for what other steps do: its bodies let others go first."""
    return _leave(_bodies.get())


def leave_in(unit: object) -> Sequence[_Body]:
    """The running code of ``unit`` waits. So do the bodies that run in it, but not those around a
    line: it is at work."""
    return _leave([body for body in _bodies.get() if body.unit is unit])


def _leave(bodies: Sequence[_Body]) -> Sequence[_Body]:
    for body in reversed(bodies):
        body.waits()
    return bodies


def come_back(bodies: Sequence[_Body]) -> None:
    """That is over."""
    for body in bodies:
        if come := body.goes_on():
            with waiting(come):
                come.result()


async def acome_back(bodies: Sequence[_Body]) -> None:
    for body in bodies:
        if come := body.goes_on():
            with waiting(come):
                await asyncio.wait([asyncio.wrap_future(come)])


def _in_a_thread(job: Callable[[], Any]) -> Future[Any]:
    future: Future[Any] = Future()
    context = copy_context()

    def run() -> None:
        try:
            future.set_result(context.run(job))
        except BaseException as error:  # noqa: BLE001 - the map raises it
            future.set_exception(error)

    threading.Thread(target=run, name="kedi-durable-body", daemon=True).start()
    return future
