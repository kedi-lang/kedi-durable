"""The durable run: records each unit as it finishes and replays recorded units on resume.

A unit is one model request, one tool call, or one Python execution in the program body. Before a
unit runs, the run looks it up by its key:

- **Recorded and finished, same digest:** the recorded payload is returned and the unit does not
  run: nothing is sent, no tool runs, no Python runs.
- **Recorded with another digest:** the program asked for a different unit here. Strict mode
  raises :class:`Divergence`. Lenient mode runs the unit live, and every unit recorded after it
  runs live too, because it may have been built from the old one.
- **Started and never finished:** its outcome is unknown. ``interrupted_tools`` decides: ``rerun``
  runs it again with a warning; ``ask`` asks on a terminal and otherwise stops with
  :class:`UnknownOutcome`. A read-only tool runs again without asking.
- **Not recorded:** the unit runs live.
- **An approval** covers one run of the tool call it decides. While that call runs again (it was
  cut, or it failed), the approval is asked again, after ``interrupted_tools`` had its say. An
  answer unlike the first makes it another call: what the cut one recorded is forgotten.
- **A finished tool with units inside it** (a tool that is a Kedi procedure) runs again with its
  inner units replaying, so what they did to the program's values is done again too. Nothing in
  it runs for real: its requests, tools and Python are units, and one with no finished record
  ends the call where it ended the first time (:class:`ReplayedFailure`).
- **A unit that failed inside another** may leave a record of the failure (``failed``). It is
  replayed only when the unit around it is, and otherwise runs live.
- **The requests made in a unit** end before it does, also those whose answers its code never
  reads. The run stops for one that failed (:class:`~kedi_durable.errors.RequestFailed`).
- **What a unit did to the values of the preludes** is part of its record, and done again when it
  replays (:class:`~kedi_durable.prelude.Preludes`).
- **The units replay in the order they ended in,** also those of flows that ran at the same time,
  and what never ended runs after them (:class:`~kedi_durable.order.Order`).
- **A harness turn** is a unit, and each Kedi tool it calls is a unit inside it, named by its
  tool and arguments and their occurrence in the turn: a turn's calls are recorded as they
  finish, so a turn that dies keeps the calls it finished.

Records reach the journal in the order they are made, through one writer, so a record on disk
always has every record made before it there as well. A tool's start, and every model response,
is on disk before the unit goes on, and every earlier record is on disk before a model request is
sent or a tool starts. Python units do not wait for the disk themselves: their records reach it
with the next request or tool, or when the run ends. Python that finished after the last of
those, when the process died, runs again on resume. With ``interrupted_tools="ask"`` a Python
unit's start is on disk before it runs, so a resume can ask about it.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from collections.abc import Awaitable, Callable, Collection, Iterable, Iterator
from concurrent.futures import CancelledError, Future
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial, wraps
from typing import Any, Literal, NoReturn, cast

from kedi.engine import EndlessWaitError, waiting

from .errors import (
    ConcurrentRepeat,
    Divergence,
    DuplicateUnit,
    DurableError,
    GoesBack,
    RequestFailed,
    UnknownOutcome,
)
from .known import Answer
from .naming import INSIDE, around, within
from .order import Order
from .prelude import Preludes
from .steps import Steps
from .store import Journal, RecordedUnit
from .writes import Writes

InterruptedTools = Literal["rerun", "ask"]
DivergenceMode = Literal["strict", "lenient"]

LAST_LINES = 30.0
"""How long a run that goes back waits for the lines that still run, in seconds."""

_current_unit: ContextVar[Unit | None] = ContextVar("kedi_durable_current_unit", default=None)
_replaying: ContextVar[bool] = ContextVar("kedi_durable_replaying", default=False)
"""Inside a finished call that runs again to replay: no unit in it runs live."""


def current_unit() -> Unit | None:
    """The unit whose call is running in this context (None outside a unit)."""
    return _current_unit.get()


class ReplayedFailure(Exception):
    """A finished call that replays reached a unit that did not finish when the call ran: it
    failed there, and the call with it. ``payload`` is what was recorded of the failure."""

    def __init__(self, message: str, payload: str | bytes | None = None) -> None:
        super().__init__(message)
        self.payload = payload


def _own_work(method: Callable[..., Any]) -> Callable[..., Any]:
    """What goes wrong as a unit is recorded, or done again from its record, stops the run. Told
    to a tool's model, the error would pass for the tool's, and the run go on without the unit."""

    @wraps(method)
    def guarded(self: DurableRun, unit: Unit, *args: Any) -> Any:
        try:
            return method(self, unit, *args)
        except ReplayedFailure:
            raise
        except DurableError as error:
            raise self.stop(error) from error.__cause__
        except Exception as error:
            message = f"{unit.label} cannot be recorded, or done again from its record: {error!r}"
            raise self.stop(DurableError(message)) from error

    return guarded


@dataclass(eq=False)
class Unit:
    kind: str  # "model", "tool", "python", "text", "approval", "hook" or "turn"
    key: str
    digest: str
    label: str  # what a person reads in a warning, e.g. "tool lookup({"city": "Ankara"})"
    effectful: bool  # its start is recorded before it runs (a tool, Python, a harness turn)
    slot: tuple[str, str] | None = None  # (kind, site) while counted by occurrence
    occurrence: int | None = None
    risk: str | None = None  # a tool's declared risk, when Kedi passes it
    batched: bool = False  # its records do not wait for the disk (Python)
    reentrant: bool = False  # everything it does is units: a Kedi procedure, a harness's turn
    failed: bool = False  # a call recorded as failed, named again to replay that
    about: str | None = None  # an approval: the key of the tool call it decides
    site: str | None = None  # a turn's call: the statement of its turn, where it is approved
    code: Any = None  # the program's code that runs, if known (reach.Values.reach); () for none
    given: tuple[Any, ...] = ()  # what a line that replays put into the preludes (bindings.Replay)
    astray: str | None = None  # why a line's record does not fit what the bindings hold now
    # A line's: it is where it began, before a unit that ended beside it; its turn has come (it had
    # to wait for that); it runs now, after it waited for lines beside it; what a replay does to the
    # bindings.
    begins: Callable[[], None] = lambda: None
    comes: Callable[[bool], None] = lambda waited: None
    runs: Callable[[], None] = lambda: None
    again: Callable[[], None] = lambda: None
    # What waits for it is told that it ended once the program has its value (bindings.Statement).
    ended: Callable[[Callable[[], None]], None] = lambda tell: tell()
    windows: list[Any] = field(default_factory=list)  # over the bindings its record leaves out
    requests: list[Future[Any]] = field(default_factory=list)  # that its code made


@dataclass
class UnitCounts:
    """What happened to units in this attempt (for tests, reports and the CLI)."""

    replayed: int = 0
    live: int = 0
    rerun_interrupted: int = 0


@dataclass
class DurableRun:
    journal: Journal
    run_id: str
    recorded: dict[str, RecordedUnit]
    path: Callable[[], str]
    edited: int = 0  # the last record of the program as it was before its files changed
    interrupted_tools: InterruptedTools = "rerun"
    divergence: DivergenceMode = "strict"
    confirm: Callable[[str], bool] | None = None
    counts: UnitCounts = field(default_factory=UnitCounts)
    _occurrences: dict[tuple[str, str], int] = field(default_factory=dict)
    _in_flight: dict[tuple[str, str], int] = field(default_factory=dict)
    _settled_keys: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _seq: int = 0
    _first: int = 0  # the first record of this attempt
    _at_work: set[str] = field(default_factory=set)  # the units whose code runs now
    _idle: threading.Condition = field(default_factory=threading.Condition)
    _queued: Future[None] | None = None  # the last record nothing waits for
    _stopped: DurableError | None = None  # why the run stopped; no unit runs after it
    _stopped_in: set[str] = field(default_factory=set)  # the units whose code was told of that
    _turns: list[Callable[[], None]] = field(default_factory=list)  # what ends each open turn
    _parents: set[str] = field(default_factory=set)  # keys of units that have units inside
    _met: set[str] = field(default_factory=set)  # cut calls that met the interrupted-tool policy
    _asked_again: dict[str, RecordedUnit] = field(default_factory=dict)  # approvals, by key
    _void: dict[str, list[str]] = field(default_factory=dict)  # what an approval's answer undoes
    artifacts: Any = None  # the run's artifact inventories (inventories.Inventories), if any

    def __post_init__(self) -> None:
        self._seq = self._first = max((u.seq for u in self.recorded.values()), default=0) + 1
        self._parents.update(k for key in self.recorded for k in around(key) if k in self.recorded)
        self.writes = Writes()
        self.preludes = Preludes(
            self.recorded, self.writes, asked_again=self._asks_again, conflict=self._conflict
        )
        self.order = Order(self.recorded, self.preludes.place, self.edited)
        self.steps = Steps()

    # Naming ----------------------------------------------------------------------------------

    def name(
        self,
        kind: str,
        digest: str,
        label: str,
        *,
        call_id: str | None = None,
        site: str | None = None,
        risk: str | None = None,
        effectful: bool | None = None,
        batched: bool = False,
        reentrant: bool = False,
        about: str | None = None,
        code: Any = None,
    ) -> Unit:
        """Name a unit at the current call path.

        A unit that runs inside another unit (Python inside a tool that is a Kedi procedure, a
        request inside a Python block) is named under it, so the same statement reached through
        two tool calls gives two keys.

        A tool call with an id (the model's ``tool_call_id``) is keyed by it: the model response
        that holds the id is itself recorded, so the id is the same on resume, and tool calls
        from one response may run in any order. Other units are keyed by their occurrence at
        their call path. Two such units in flight at once from one site would make that
        occurrence depend on timing, so the second is refused.
        """
        if site is None:
            site = self.path()
        parent = _current_unit.get()
        if parent is not None:
            if parent.kind == "turn":
                raise self.stop(
                    DurableError(
                        f"Kedi ran {label} inside {parent.label}, which a durable run replays "
                        "whole: only a Kedi tool the harness calls is a unit of its own in it"
                    )
                )
            if parent.kind == "tool" and not parent.reentrant and kind not in _KEDI_STEPS:
                raise self.stop(
                    DurableError(
                        f"{parent.label} is not a Kedi procedure, and Kedi ran {label} inside "
                        "it. A durable run could replay that tool only by running its own code "
                        "again; make the tool a Kedi procedure, or keep Kedi calls out of it."
                    )
                )
            site = f"{parent.key}{INSIDE}{site}"
            with self._lock:
                self._parents.add(parent.key)
        if effectful is None:
            effectful = kind == "tool"
        if call_id is not None:
            key = f"{kind}:{site}:{call_id}"
            if key in self._settled_keys:
                raise self.stop(
                    DuplicateUnit(
                        f"{label} reuses the call id {call_id!r} of an earlier tool call in this "
                        "run at the same Kedi statement, so its recorded result would be replayed "
                        "for a different call"
                    )
                )
            return Unit(
                kind,
                key,
                digest,
                label,
                effectful,
                risk=risk,
                batched=batched,
                reentrant=reentrant,
                code=code,
            )
        slot = (kind, site)
        with self._lock:
            repeated = bool(self._in_flight.get(slot))
            if not repeated:
                n = self._occurrences.get(slot, 0)
                self._occurrences[slot] = n + 1
                self._in_flight[slot] = 1
        if repeated:
            raise self.stop(
                ConcurrentRepeat(
                    f"{label} runs at the same time as another {kind} unit from the same Kedi "
                    f"statement ({site or 'top level'}). A durable run cannot tell them apart "
                    "on resume; run them one after another."
                )
            )
        return Unit(
            kind,
            f"{kind}:{site}#{n}",
            digest,
            label,
            effectful,
            slot,
            n,
            risk,
            batched,
            reentrant,
            about=about,
            code=code,
        )

    def unit_at(
        self,
        key: str,
        digest: str,
        label: str,
        *,
        risk: str | None = None,
        reentrant: bool = False,
        failed: bool = False,
        site: str | None = None,
        code: Any = None,
    ) -> Unit:
        """A tool unit under a key its caller chose (a harness turn's call, named by its tool,
        arguments and occurrence in the turn; or such a call replayed out of that order)."""
        if key in self._settled_keys:
            raise self.stop(DuplicateUnit(f"{label} was named twice in this attempt ({key})"))
        return Unit(
            "tool",
            key,
            digest,
            label,
            True,
            risk=risk,
            reentrant=reentrant,
            failed=failed,
            site=site,
            code=code,
        )

    def _settled(self, unit: Unit, *, failed: bool) -> None:
        with self._idle:
            self._at_work.discard(unit.key)
            self._idle.notify_all()
        with self._lock:
            if unit.slot is not None:
                self._in_flight.pop(unit.slot, None)
                # A unit that raised left no record: give its number back, so a retry at the same
                # site takes it and later units keep the numbers they had in the first attempt.
                if failed and self._occurrences.get(unit.slot) == (unit.occurrence or 0) + 1:
                    self._occurrences[unit.slot] = unit.occurrence or 0
            if not failed:
                self._settled_keys.add(unit.key)

    # Running ---------------------------------------------------------------------------------

    def finished_before(self, unit: Unit) -> bool:
        """Whether an earlier attempt finished this unit, so that it replays."""
        record = self.recorded.get(unit.key)
        return record is not None and record.status == "done"

    def started_before(self, unit: Unit) -> bool:
        """Whether an earlier attempt started this unit, as it is now, and never finished it."""
        record = self.recorded.get(unit.key)
        return record is not None and record.status == "started" and record.digest == unit.digest

    def work(self, unit: Unit) -> str | bytes | None:
        """What goes on outside Kedi for a turn an earlier attempt began (an A2A task), if that
        attempt learned what its agent calls it: its start holds the name."""
        return self.recorded[unit.key].payload if self.started_before(unit) else None

    async def works(self, unit: Unit, work: str | None) -> None:
        """The turn's agent named its work, or (None) lost it."""
        with self._lock:
            record = replace(self.recorded[unit.key], payload=work)
            self.recorded[unit.key] = record
            named = self.journal.put_unit(self.run_id, unit.key, record)
        await self._akept(named)

    @_own_work
    def _before(self, unit: Unit) -> RecordedUnit | None:
        """The recorded payload to replay, or None to run the unit live (after any warnings)."""
        # Units that run in parallel with the one that stopped the run, or were built from it
        # through a replayed unit, neither run nor replay.
        self._raise_if_stopped()
        record = self.recorded.get(unit.key)
        if record is None or _only_failed(record):
            self._ends_replay(unit, None)
            return None
        if record.digest != unit.digest:
            if self.divergence == "strict":
                raise self.stop(
                    Divergence(
                        f"{unit.label} differs from the unit this run recorded at the same point "
                        f"({unit.key}). The program or its inputs changed since the run started."
                    )
                )
            self._taint(unit, record)
            return None
        if record.status == "failed" and unit.failed:
            return _REENTER if unit.reentrant and unit.key in self._parents else record
        if record.status == "started":
            self._ends_replay(unit, None)
            if record.payload is None:
                self.interrupted(unit)
            else:
                print(
                    f"kedi-durable: {unit.label} started in an earlier attempt and never finished; "
                    "its agent works on it, following that",
                    file=sys.stderr,
                    flush=True,
                )
            return None
        if record.status == "failed":
            self._ends_replay(unit, record.payload)
            return None
        if unit.reentrant and unit.key in self._parents:
            return _REENTER
        if unit.about is not None and self._runs_again(unit, unit.about):
            with self._lock:
                self._asked_again[unit.key] = record
                inside = [key for key in self.recorded if within(key, unit.key)]
            # What its handler did the first time (a judge's requests, a change of a prelude's
            # value) is done again too.
            self.preludes.void([unit.key])
            self._make_void(unit, inside)
            return None
        if unit.astray is not None and self.divergence != "strict":
            self._conflict(unit.astray, record.seq)
        return record

    def _taint(self, unit: Unit, changed: RecordedUnit) -> None:
        """Lenient: the unit runs live though it has a record. What was recorded after that one may
        have been built from it, so what this attempt did not come to yet is no part of the run
        any more."""
        self.preludes.void_from(changed.seq)
        with self._lock:
            after = [
                key
                for key, record in self.recorded.items()
                if changed.seq <= record.seq < self._first and key not in self._settled_keys
            ]
        self._forgotten(unit, after)

    def _conflict(self, message: str, record: int | None) -> NoReturn:
        """A value cannot be what the records and this attempt both say. The ones from ``record``
        on are those that do not fit: a lenient run goes back to before them."""
        again = self._ended_since(record)
        if _in_a_turn(again):
            message += ". No run goes back past a harness's turn, which keeps what it did"
        if not again or _in_a_turn(again):
            raise self.stop(Divergence(message))
        if self.divergence == "lenient":
            raise self.stop(GoesBack(message, record))
        raise self.stop(
            Divergence(
                f"{message}. With --lenient the run goes back to before that: {_run(again.values())}"
            )
        )

    def _ended_since(self, record: int | None) -> dict[str, RecordedUnit]:
        """What the run did from that record on, and does again if it goes back to before it."""
        if record is None or record >= self._first:
            return {}  # (what this attempt recorded is in nothing's way)
        units = sorted(self.recorded.items(), key=lambda item: item[1].seq)
        return {k: unit for k, unit in units if unit.seq >= record and unit.status != "started"}

    def goes_back(self) -> bool:
        """A lenient run that stopped at records that do not fit starts over without them. Returns
        whether it does; otherwise the stop stands."""
        back = self._stopped
        if not isinstance(back, GoesBack):
            return False
        with self._idle:  # a line that still runs would do its work beside its next run
            if not self._idle.wait_for(lambda: not self._at_work, LAST_LINES):
                return False
        again = self._ended_since(back.record)  # with those that ended since the stop
        if not again or _in_a_turn(again):
            return False
        message = f"{back}. Going back to before that: {_run(again.values())}"
        calls = any(unit.kind == "tool" for unit in again.values())
        if calls and self.interrupted_tools == "ask" and not self._agreed(f"{message}; go back?"):
            print("kedi-durable: not going back: nobody agreed to it", file=sys.stderr, flush=True)
            return False
        self.journal.go_back(self.run_id, back.record).result()
        print(f"kedi-durable: warning: {message}", file=sys.stderr, flush=True)
        return True

    # Approvals -------------------------------------------------------------------------------

    def _asks_again(self, approval: str, about: str | None = None) -> bool:
        """Whether a finished approval is asked again: the call it decided (``about``) began on
        that answer, and runs again."""
        record = self.recorded[approval]
        if record.kind != "approval":
            return False
        if about is None:  # told from the keys: see DurableHook._approval_unit
            about = f"tool:{approval.partition(':')[2].rpartition('#')[0]}"
            outer = [key for key in around(approval) if key in self.recorded]
            if about not in self.recorded and outer and outer[-1].startswith("tool:turn:"):
                about = outer[-1]
        call = self.recorded.get(about)
        if call is None or call.status == "done":
            return False
        if within(approval, about):
            # Asked inside the call (a harness turn's): it runs again, or replays a failure.
            return call.status == "started"
        return call.seq > record.seq

    def _runs_again(self, unit: Unit, about: str) -> bool:
        """Whether an approval is asked again now, after the call it decided met the policy for
        interrupted ones."""
        if not self._asks_again(unit.key, about):
            return False
        call = self.recorded[about]
        if within(unit.key, about):
            return True
        if self._only_replays(unit):
            return False  # the call itself ends the replay
        if call.status == "started":
            self.interrupted(Unit("tool", about, call.digest, call.label, True, risk=unit.risk))
        return True

    def _waits(self, unit: Unit) -> Future[None]:
        """The call needs an approval, and has not begun: the run records that instead of its
        start, so a resume lets it ask first, whatever became of it."""
        self.preludes.gives_way(unit.key)
        wait = replace(unit, kind="wait", key=_wait_of(unit))
        self._forgotten(wait, [unit.key])
        return self._record(wait, "done", None)

    def _waited(self, unit: Unit) -> bool:
        record = self.recorded.get(_wait_of(unit))
        return record is not None and record.digest == unit.digest

    async def _ask_first(self, unit: Unit, call: Callable[[], Awaitable[Any]]) -> Any:
        """Let a call that needs an approval say so. It is no unit yet: what decides it (its
        hooks) replays, and the call itself is looked up once it is approved. One that needs none
        now has run: the program is another one, which only a lenient run goes on with."""
        self._raise_if_stopped()
        token = _current_unit.set(unit)
        try:
            payload = await call()
        finally:
            _current_unit.reset(token)
        if self.divergence == "strict":
            raise self.stop(
                Divergence(
                    f"{unit.label} waited for an approval in an earlier attempt, and ran without "
                    "one now: its risk, or what the program approves, is not what it was"
                )
            )
        if self.recorded.get(unit.key) is not None:
            print(
                f"kedi-durable: warning: {unit.label} ran again: an earlier attempt began it, or "
                "finished it, once it was approved",
                file=sys.stderr,
                flush=True,
            )
        self._taint(unit, self.recorded[_wait_of(unit)])
        await self._akept(self._record(unit, "done", payload))
        self.counts.live += 1
        return payload

    def first_answer(self, unit: Unit) -> str | bytes | None:
        """What an approval that is asked again answered the first time."""
        record = self._asked_again.get(unit.key)
        return None if record is None else record.payload

    def another_call(self, unit: Unit) -> None:
        """An approval, asked again, answered otherwise than the first time: its call is another
        one now, and nothing of the one that was cut answers for it. Kept: what this attempt
        reached before the approval (the call's hooks)."""
        parent = _current_unit.get()
        about = cast("str", unit.about)
        asked = unit.key.rpartition("#")[0]  # the call's approvals: "approval:<statement>:<id>"
        with self._lock:
            keys = [
                key
                for key in self.recorded
                if (
                    key == about
                    or within(key, about)
                    or key.startswith(f"{asked}#")
                    or f":{asked}#" in key
                )
                and key not in self._settled_keys
                and key != unit.key
                and not (parent is not None and parent.key == key)
            ]
        self._make_void(unit, keys)

    def _make_void(self, unit: Unit, keys: list[str]) -> None:
        """What these units did is no part of the run any more: their records go with the
        approval's new answer."""
        self.preludes.void(keys)
        self._forgotten(unit, keys)

    def _forgotten(self, unit: Unit, keys: list[str]) -> None:
        """Forget these records, on disk in one transaction with the next one of ``unit``."""
        with self._lock:
            for key in keys:
                self.recorded.pop(key, None)
            self._void.setdefault(unit.key, []).extend(keys)
        self.order.drop(keys)

    def _only_replays(self, unit: Unit) -> bool:
        """Whether the unit is inside a finished call that runs again to replay, where nothing runs
        for real. (A lenient run may have changed since, and runs what is new live.)"""
        if not _replaying.get() or self.divergence == "strict":
            return _replaying.get()
        record = self.recorded.get(unit.key)
        return record is not None and record.digest == unit.digest

    def _ends_replay(self, unit: Unit, payload: str | bytes | None) -> None:
        """A finished call that replays ran no further than its finished units."""
        if self._only_replays(unit):
            self.preludes.restore(unit.key, unit.given)
            if payload is not None:
                unit.again()
            raise ReplayedFailure(
                f"{unit.label} did not finish when the call around it ran, and a replay runs "
                "nothing for real",
                payload,
            )

    @_own_work
    def _reentered(self, unit: Unit) -> None:
        """After a finished call replayed: every Python unit it recorded must have replayed, or
        what one of them wrote is missing from the program."""
        if self._stopped is not None:
            return
        self.preludes.restore(unit.key)
        if self.divergence != "strict":
            return
        for key, record in list(self.recorded.items()):
            if record.kind != "python" or record.status != "done" or key in self._settled_keys:
                continue
            if [outer for outer in around(key) if outer in self.recorded][-1:] == [unit.key]:
                raise self.stop(
                    Divergence(
                        f"{unit.label} replayed without reaching {record.label}, which ran in it "
                        "the first time: what that wrote to the program would be lost"
                    )
                )

    def unfinished(self, label: str) -> None:
        """A unit an earlier attempt started and never finished, which this attempt did not
        reach (a harness turn's call the harness did not make again): its outcome stays unknown.
        ``ask`` asks whether to go on, and otherwise stops with :class:`UnknownOutcome`."""
        message = f"{label} started in an earlier attempt, never finished, and was not run again"
        if self.interrupted_tools == "ask":
            self._ask(message, "go on without it?")
        else:
            print(f"kedi-durable: warning: {message}", file=sys.stderr, flush=True)

    def _ask(self, message: str, question: str) -> None:
        """Ask whether to go on, or stop where there is nobody to ask, or the answer is no."""
        if not self._agreed(f"{message}; {question}"):
            raise self.stop(
                UnknownOutcome(
                    f"{message}; its outcome is unknown. Check what it did, then continue the run "
                    "on a terminal, where Kedi asks, or with --interrupted-tools rerun"
                )
            )

    def _agreed(self, question: str) -> bool:
        confirm = self.confirm
        if confirm is None and sys.stdin is not None and sys.stdin.isatty():
            confirm = _ask_on_terminal
        return confirm is not None and confirm(question)

    def interrupted(self, unit: Unit) -> None:
        """The policy for a unit that an earlier attempt started and never finished."""
        if unit.key in self._met:
            return  # its approval, asked again, came first
        self._met.add(unit.key)
        message = f"{unit.label} started in an earlier attempt and never finished"
        if unit.risk == "read_only":
            # Running a read-only tool again changes nothing, whatever the policy (P1).
            print(
                f"kedi-durable: {message}; it is read-only, running it again",
                file=sys.stderr,
                flush=True,
            )
            self.counts.rerun_interrupted += 1
            return
        if self.interrupted_tools == "ask":
            self._ask(message, "run it again?")
        else:
            again = (
                "the harness continues it if it can, or starts it again"
                if unit.kind == "turn"
                else "running it again"
            )
            print(f"kedi-durable: warning: {message}; {again}", file=sys.stderr, flush=True)
        self.counts.rerun_interrupted += 1

    def _starts(self, unit: Unit) -> Future[None] | None:
        """The unit's own code runs from here on. Returns the record of its start, if it has one."""
        with self._idle:
            self._at_work.add(unit.key)
        if unit.kind != "model" and self.steps.begins(unit.key):
            self._raise_if_stopped()
            unit.runs()
        self._begins(unit)
        started = self._record(unit, "started", self.work(unit)) if unit.effectful else None
        if unit.kind != "python":  # a line, its look and its record are one step
            self.steps.ends(unit.key)
        return started

    @_own_work
    def _came_to_its_start(self, unit: Unit) -> None:
        self._raise_if_stopped()
        unit.begins()
        self.order.has_begun(unit.key)

    @_own_work
    def _begins(self, unit: Unit) -> None:
        """What the values hold that the unit's code can reach. (A model request has none.)"""
        if unit.kind != "model":
            self.preludes.begins(unit.key, unit.code)

    @_own_work
    def _replayed(self, unit: Unit) -> None:
        """The unit's record answers for it."""
        self.preludes.restore(unit.key, unit.given)
        unit.again()
        self.counts.replayed += 1

    @_own_work
    def _record(
        self, unit: Unit, status: str, payload: str | bytes | Answer | None
    ) -> Future[None]:
        if status == "started" or unit.kind in ("model", "wait"):
            return self._write(unit, status, payload)
        self.steps.begins(unit.key)  # its record holds no part of a short line beside it
        try:
            return self._write(unit, status, payload)
        finally:
            if unit.kind != "python":  # the value of a line is not in its binding yet
                self.steps.ends(unit.key)

    def _write(self, unit: Unit, status: str, payload: str | bytes | Answer | None) -> Future[None]:
        with self.preludes.lock:  # what the unit did to the values, and its place in the order
            did, stale = None, []
            if unit.kind not in ("model", "wait"):
                if status == "started":
                    did = self.preludes.began(unit.key)
                else:
                    did, payload, stale = self.preludes.leaves(
                        unit, payload, record=self._seq, done=status == "done"
                    )
            nothing = status == "failed" and payload is None and did is None
            if nothing and unit.effectful:
                stale = [unit.key]  # its start
            self._forgotten(unit, stale)
            with self._lock:
                void = [key for key in self._void.pop(unit.key, ()) if key not in self.recorded]
                # Submitted under the lock: the journal commits records in the order of their seq.
                if nothing:
                    future = self.journal.delete_units(self.run_id, void)
                else:
                    said = cast("str | bytes | None", payload)
                    start = self.recorded.get(unit.key)
                    if status == "started":
                        began: int | None = self._seq
                    else:
                        began = start.began if start and start.status == "started" else None
                    record = RecordedUnit(
                        unit.kind, status, unit.digest, said, unit.label, self._seq, did, began
                    )
                    self._seq += 1
                    self.recorded[unit.key] = record
                    # What the unit did to the artifact inventories goes to disk with its record.
                    ended = status != "started"
                    changed = self.artifacts.changes() if ended and self.artifacts else ()
                    future = self.journal.put_unit(self.run_id, unit.key, record, changed, void)
                    if ended and did is not None:
                        self.preludes.recorded(unit.key, record.seq)
                if unit.batched:
                    self._queued = future
        if unit.batched:
            future.add_done_callback(self._noted)
        return future

    def _failed(
        self, unit: Unit, error: Exception, failure: Callable[[Exception], bytes | None] | None
    ) -> Future[None]:
        """A unit raised. Its record holds the failure when the caller gives one, and what the unit
        did to the values of the preludes. Without a failure it answers for nothing, nor do the
        approvals that let a tool run: the unit runs again if the run comes back to it, and is
        asked about again."""
        payload = failure(error) if failure is not None else None
        if payload is None and unit.kind == "tool":
            asked = f"approval:{unit.key.partition(':')[2]}#"
            with self._lock:
                answers = [
                    key for key in self.recorded if key.startswith(asked) or f":{asked}" in key
                ]
                for key in answers:
                    if self.recorded[key].prelude is not None:
                        failed = replace(self.recorded[key], status="failed", payload=None)
                        self.recorded[key] = failed
                        self.journal.put_unit(self.run_id, key, failed)
            self._forgotten(unit, [key for key in answers if not _only_failed(self.recorded[key])])
        return self._record(unit, "failed", payload)

    def _left_open(self, unit: Unit) -> None:
        """A turn failed, and its work goes on outside Kedi: the journal keeps its start, for the
        next attempt. In this one the request failed, as in a plain run: made again, it is new."""
        with self._lock:
            self.recorded.pop(unit.key, None)

    def _kept(self, record: Future[None]) -> None:
        """Wait until the journal has the record, and so every earlier one: it commits in order.
        One it cannot write (a full disk) stops the run: a later record would replay without it."""
        error = record.exception()
        if error is not None:
            lost = f"the journal could not record a unit of run {self.run_id!r}: {error}"
            raise self.stop(DurableError(lost)) from error

    async def _akept(self, record: Future[None]) -> None:
        if not record.done():
            # Shielded: a task that is cancelled while it waits here did its work, and the states
            # that later records hold have it. So its own record must reach the journal too.
            with suppress(Exception):
                await asyncio.shield(asyncio.wrap_future(record))
        self._kept(record)

    def _noted(self, record: Future[None]) -> None:
        with suppress(DurableError):
            self._kept(record)

    def stop(self, error: DurableError) -> DurableError:
        """Stop the run: no unit runs or replays after this one, and the open turns end. Returns
        the error to raise, here: a unit this code runs in is not recorded."""
        inside = _current_unit.get()
        with self._lock:
            if self._stopped is None:
                self._stopped = error
            if inside is not None:
                self._stopped_in.add(inside.key)
            turns = list(self._turns)
        self.order.stop()
        for end in turns:
            end()
        return self._stopped

    @contextmanager
    def turn(self, end: Callable[[], None]) -> Iterator[None]:
        """While a harness turn is open. ``end`` ends it when the run stops: a harness that went on
        would work for nothing, and its model from the error of the call that stopped the run."""
        with self._lock:
            self._turns.append(end)
        try:
            if self._stopped is not None:
                end()
            yield
        finally:
            with self._lock:
                self._turns.remove(end)

    def _raise_if_stopped(self) -> None:
        if self._stopped is not None:
            raise self.stop(self._stopped)

    def ended(self) -> None:
        """The program came to its end. What nothing waited for is on disk, or the run stops here;
        one that stopped before did not end, though the program caught that error."""
        if self._queued is not None:
            self._kept(self._queued)
        self._raise_if_stopped()

    def _raise_swallowed_stop(self, unit: Unit) -> None:
        """Code that was told the run stopped can catch that and go on (a ``try`` around a call of
        a Kedi procedure), and so can a harness's model. What it makes of it is not what the run
        would have given: a unit the run stopped in is not recorded, however it ends, nor is a
        turn that ends after a stop. Other units that finish then are: they did their work."""
        if self._stopped is None:
            return
        told = [key for key in list(self._stopped_in) if key == unit.key or within(key, unit.key)]
        if told or unit.kind == "turn":
            raise self._stopped

    @property
    def stopped(self) -> DurableError | None:
        return self._stopped

    # The requests a unit makes ------------------------------------------------------------------

    def whole(self, unit: Unit, code: Callable[[], Any]) -> Any:
        """Run the unit's code, to the end of the requests it made. It waits by itself only for
        those whose answers it uses, and Kedi for the rest when the program ends. A record made
        before that would answer for what those requests never did."""
        try:
            value = code()
        except Exception:
            self.end_requests(unit)
            raise
        self.end_requests(unit)
        return value

    async def awhole(self, unit: Unit, code: Callable[[], Awaitable[Any]]) -> Any:
        try:
            value = await code()
        except Exception:
            await self._aend_requests(unit)
            raise
        await self._aend_requests(unit)
        return value

    def end_requests(self, unit: Unit) -> None:
        for request in unit.requests:  # there can be more of them by then
            with self._ends(unit, request), suppress(CancelledError):
                request.exception()

    async def _aend_requests(self, unit: Unit) -> None:
        for request in unit.requests:
            with self._ends(unit, request):
                ended = asyncio.wrap_future(request)
                await asyncio.wait([ended])
                _ = ended.cancelled() or ended.exception()  # it is read from the request itself

    @contextmanager
    def _ends(self, unit: Unit, request: Future[Any]) -> Iterator[None]:
        """The body waits for a request the unit made. If it failed the run stops, as a plain one
        does at its end, and the next start makes it again: the unit is not over without it."""
        try:
            with waiting(request):
                yield
        except EndlessWaitError:
            raise self.stop(
                DurableError(
                    f"{unit.label} made a request that needs the answer it is itself a part of. A "
                    "durable run records the two together, so neither could ever go on: make that "
                    "request outside of it, or run the program without durability"
                )
            ) from None
        try:
            error = request.exception()
        except CancelledError:  # as another one failed: the program ends with that error
            raise self.stop(
                RequestFailed(f"a request that {unit.label} made was cancelled")
            ) from None
        if isinstance(error, Exception):
            raise self.stop(RequestFailed(f"a request that {unit.label} made failed", error))
        if error is not None:
            raise error

    def _start_waits(self, unit: Unit) -> bool:
        return not unit.batched or self.interrupted_tools == "ask"

    async def arun(
        self,
        unit: Unit,
        call: Callable[[], Awaitable[Any]],
        *,
        failure: Callable[[Exception], bytes | None] | None = None,
        waits: tuple[type[Exception], ...] = (),
        goes_on: Callable[[], bool] = lambda: False,
    ) -> Any:
        """Run or replay ``unit``. ``waits``: the errors by which a call says, before it does
        anything, that it needs an approval first. ``goes_on``: whether the work of a turn that
        failed goes on outside Kedi, so the next attempt can follow it."""
        if waits and self._waited(unit):
            try:
                return await self._ask_first(unit, call)
            finally:
                self._settled(unit, failed=True)
        failed = True
        try:
            await self.order.acomes(unit, live=not self._only_replays(unit))
            replay = self._before(unit)
            if replay is _REENTER:
                token, replays = _current_unit.set(unit), _replaying.set(True)
                try:
                    payload = await call()
                    self._raise_swallowed_stop(unit)
                    self._reentered(unit)
                except Exception:
                    self._reentered(unit)
                    raise
                finally:
                    _replaying.reset(replays)
                    _current_unit.reset(token)
                self.counts.replayed += 1
                failed = False
                return payload
            if replay is not None:
                self._replayed(unit)
                failed = False
                return replay.payload
            if not unit.batched and self._queued is not None:
                await self._akept(self._queued)
                self._raise_if_stopped()
            started = self._starts(unit)
            if started is not None and self._start_waits(unit):
                await self._akept(started)
            token = _current_unit.set(unit)
            try:
                payload = await call()
                self._raise_swallowed_stop(unit)
            except waits:
                await self._akept(self._waits(unit))
                raise
            except Exception as error:
                # The unit failed and its failure reaches the program, so its outcome is known.
                # Cancellation and Ctrl-C are not Exceptions: a unit stopped that way keeps its
                # started marker, and a resume warns before running it again. So does a unit
                # the run itself stopped in: it may have done its work first.
                if goes_on():
                    self._left_open(unit)
                elif unit.kind != "model" and error is not self._stopped:
                    self._raise_swallowed_stop(unit)
                    settled = self._failed(unit, error, failure)
                    if not unit.batched:
                        await self._akept(settled)
                raise
            finally:
                _current_unit.reset(token)
            done = self._record(unit, "done", payload)
            if not unit.batched:
                await self._akept(done)
            self.counts.live += 1
            failed = False
            return payload
        finally:
            self.steps.ends(unit.key)
            self.preludes.ends(unit.key)
            self.order.ended(unit.key)
            self._settled(unit, failed=failed)

    def run(
        self,
        unit: Unit,
        call: Callable[[], Any],
        *,
        failure: Callable[[Exception], bytes | None] | None = None,
    ) -> Any:
        failed = True
        try:
            began = self.order.begins(unit)
            if began:
                self._came_to_its_start(unit)
            unit.comes(self.order.comes(unit, live=not self._only_replays(unit)) or began)
            replay = self._before(unit)
            if replay is _REENTER:
                token, replays = _current_unit.set(unit), _replaying.set(True)
                try:
                    payload = call()
                    self._raise_swallowed_stop(unit)
                    self._reentered(unit)
                except Exception:
                    self._reentered(unit)
                    raise
                finally:
                    _replaying.reset(replays)
                    _current_unit.reset(token)
                self.counts.replayed += 1
                failed = False
                return payload
            if replay is not None:
                self._replayed(unit)
                failed = False
                return replay.payload
            if not unit.batched and self._queued is not None:
                self._kept(self._queued)
                self._raise_if_stopped()
            started = self._starts(unit)
            if started is not None and self._start_waits(unit):
                self._kept(started)
            token = _current_unit.set(unit)
            try:
                payload = call()
                self._raise_swallowed_stop(unit)
            except Exception as error:
                if unit.kind != "model" and error is not self._stopped:
                    self._raise_swallowed_stop(unit)
                    settled = self._failed(unit, error, failure)
                    if not unit.batched:
                        self._kept(settled)
                raise
            finally:
                _current_unit.reset(token)
            done = self._record(unit, "done", payload)
            if not unit.batched:
                self._kept(done)
            self.counts.live += 1
            failed = False
            return payload
        finally:
            self.preludes.ends(unit.key)
            self.order.leaves(unit.key)
            unit.ended(partial(self._is_over, unit.key))
            self._settled(unit, failed=failed)

    def _is_over(self, key: str) -> None:
        """The unit ended, and what its value is for has it: a statement gives it to a binding."""
        self.steps.ends(key)
        self.order.ended(key)


def _wait_of(call: Unit) -> str:
    """The key of the record that a call which needs an approval has not begun."""
    return f"wait:{call.key.partition(':')[2]}"


def _run(units: Collection[RecordedUnit]) -> str:
    """Words for finished units that run again."""
    calls = ", ".join(unit.label for unit in units if unit.kind == "tool")
    among = f" ({calls} among them)" if calls else ""
    return f"{len(units)} finished step{'s run' if len(units) > 1 else ' runs'} again{among}"


def _in_a_turn(keys: Iterable[str]) -> bool:
    """Whether one of the units is a harness's turn, or ran in one."""
    return any(unit.startswith("turn:") for key in keys for unit in (*around(key), key))


def _only_failed(record: RecordedUnit) -> bool:
    """A record that holds nothing but what a unit that failed did to the preludes' values."""
    return record.status == "failed" and record.payload is None


_KEDI_STEPS = frozenset({"approval", "hook"})
"""Units Kedi itself runs around a tool's body (deciding whether it runs), not the tool's code: a
tool that replays does not reach them. One that runs again replays its hooks and asks its
approvals."""

_REENTER: Any = RecordedUnit("tool", "done", "", None, "re-entered")
"""``_before``'s answer for a finished unit with units inside: run it, its inner units replay."""


def _ask_on_terminal(question: str) -> bool:
    print(f"kedi-durable: {question} [y/N] ", end="", file=sys.stderr, flush=True)
    answer = sys.stdin.readline().strip().lower()
    return answer in ("y", "yes")
