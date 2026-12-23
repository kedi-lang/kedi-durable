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
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

from .store import Journal, RecordedUnit

InterruptedTools = Literal["rerun", "ask"]
DivergenceMode = Literal["strict", "lenient"]

_current_unit: ContextVar[Unit | None] = ContextVar("kedi_durable_current_unit", default=None)
_replaying: ContextVar[bool] = ContextVar("kedi_durable_replaying", default=False)
"""Inside a finished call that runs again to replay: no unit in it runs live."""


def current_unit() -> Unit | None:
    """The unit whose call is running in this context (None outside a unit)."""
    return _current_unit.get()


class DurableError(RuntimeError):
    """A durable run cannot continue."""


class Divergence(DurableError):
    """The program asked for a different unit than the one recorded at this point."""


class UnknownOutcome(DurableError):
    """A unit started in an earlier attempt and never finished, and the policy is ``ask``."""


class ConcurrentRepeat(DurableError):
    """Two units from the same Kedi site ran at once, so their keys would depend on timing."""


class ReplayedFailure(Exception):
    """A finished call that replays reached a unit that did not finish when the call ran: it
    failed there, and the call with it. ``payload`` is what was recorded of the failure."""

    def __init__(self, message: str, payload: str | bytes | None = None) -> None:
        super().__init__(message)
        self.payload = payload


class DuplicateUnit(DurableError):
    """Two units in one attempt got the same key (for example, two tool calls with one id)."""


@dataclass(frozen=True)
class Unit:
    kind: str  # "model", "tool", "python", "approval", "hook" or "turn"
    key: str
    digest: str
    label: str  # what a person reads in a warning, e.g. "tool lookup({"city": "Ankara"})"
    effectful: bool  # its start is recorded before it runs (a tool, Python, a harness turn)
    slot: tuple[str, str] | None = None  # (kind, site) while counted by occurrence
    occurrence: int | None = None
    risk: str | None = None  # a tool's declared risk, when Kedi passes it
    batched: bool = False  # its records do not wait for the disk (Python)
    reentrant: bool = False  # a tool that is a Kedi procedure: everything it does is units
    failed: bool = False  # a call recorded as failed, named again to replay that
    about: str | None = None  # an approval: the key of the tool call it decides
    site: str | None = None  # a turn's call: the statement of its turn, where it is approved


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
    interrupted_tools: InterruptedTools = "rerun"
    divergence: DivergenceMode = "strict"
    confirm: Callable[[str], bool] | None = None
    counts: UnitCounts = field(default_factory=UnitCounts)
    _occurrences: dict[tuple[str, str], int] = field(default_factory=dict)
    _in_flight: dict[tuple[str, str], int] = field(default_factory=dict)
    _settled_keys: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _seq: int = 0
    _live_from: int | None = None  # lenient: records from this seq on are not replayed
    _write_failure: BaseException | None = None
    _queued: Future[None] | None = None  # the last record nothing waits for
    _stopped: DurableError | None = None  # why a strict run stopped; no unit runs after it
    _parents: set[str] = field(default_factory=set)  # keys of units that have units inside
    _met: set[str] = field(default_factory=set)  # cut calls that met the interrupted-tool policy
    _asked_again: dict[str, RecordedUnit] = field(default_factory=dict)  # approvals, by key
    _void: dict[str, list[str]] = field(default_factory=dict)  # what an approval's answer undoes
    artifacts: Any = None  # the run's artifact inventories (inventories.Inventories), if any

    def __post_init__(self) -> None:
        self._seq = max((unit.seq for unit in self.recorded.values()), default=0) + 1
        for key in self.recorded:
            # A unit inside another is keyed "<kind>:<outer key>><its own call path>".
            site = key.split(":", 1)[1]
            for index, char in enumerate(site):
                if char == ">" and site[:index] in self.recorded:
                    self._parents.add(site[:index])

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
            site = f"{parent.key}>{site}"
            with self._lock:
                self._parents.add(parent.key)
        if effectful is None:
            effectful = kind == "tool"
        if call_id is not None:
            key = f"{kind}:{site}:{call_id}"
            with self._lock:
                if key in self._settled_keys:
                    raise DuplicateUnit(
                        f"{label} reuses the call id {call_id!r} of an earlier tool call in this "
                        "run at the same Kedi statement, so its recorded result would be replayed "
                        "for a different call"
                    )
            return Unit(
                kind, key, digest, label, effectful, risk=risk, batched=batched, reentrant=reentrant
            )
        slot = (kind, site)
        with self._lock:
            if self._in_flight.get(slot):
                raise ConcurrentRepeat(
                    f"{label} runs at the same time as another {kind} unit from the same Kedi "
                    f"statement ({site or 'top level'}). A durable run cannot tell them apart "
                    "on resume; run them one after another."
                )
            n = self._occurrences.get(slot, 0)
            self._occurrences[slot] = n + 1
            self._in_flight[slot] = 1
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
    ) -> Unit:
        """A tool unit under a key its caller chose (a harness turn's call, named by its tool,
        arguments and occurrence in the turn; or such a call replayed out of that order)."""
        if key in self._settled_keys:
            raise DuplicateUnit(f"{label} was named twice in this attempt ({key})")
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
        )

    def _settled(self, unit: Unit, *, failed: bool) -> None:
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

    def started_before(self, unit: Unit) -> bool:
        """Whether an earlier attempt started this unit, as it is now, and never finished it."""
        record = self.recorded.get(unit.key)
        return record is not None and record.status == "started" and record.digest == unit.digest

    def _before(self, unit: Unit) -> RecordedUnit | None:
        """The recorded payload to replay, or None to run the unit live (after any warnings)."""
        self.raise_write_failure()
        if self._stopped is not None:
            # Units that run in parallel with the one that stopped the run, or were built from
            # it through a replayed unit, neither run nor replay.
            raise self._stopped
        record = self.recorded.get(unit.key)
        if record is None:
            self._ends_replay(unit, None)
            return None
        if record.digest != unit.digest:
            if self.divergence == "strict":
                self._stopped = Divergence(
                    f"{unit.label} differs from the unit this run recorded at the same point "
                    f"({unit.key}). The program or its inputs changed since the run started."
                )
                raise self._stopped
            self._taint(record)
            return None
        if record.status == "failed" and unit.failed:
            return _REENTER if unit.reentrant and unit.key in self._parents else record
        if record.status != "done":
            self._ends_replay(unit, record.payload)
            if record.status == "started":
                self._interrupted(unit)
            return None
        if self._live_from is not None and record.seq > self._live_from:
            return None  # it may have been built from a unit that ran live in this attempt
        if unit.reentrant and unit.key in self._parents:
            return _REENTER
        if unit.about is not None and self._runs_again(unit.about, record, unit.risk):
            with self._lock:
                self._asked_again[unit.key] = record
                # What its handler did the first time (a judge's requests) is done again too.
                self._make_void(unit, [key for key in self.recorded if _within(key, unit.key)])
            return None
        return record

    def _taint(self, record: RecordedUnit) -> None:
        """Lenient: what was recorded after this unit may have been built from it."""
        with self._lock:
            if self._live_from is None or record.seq < self._live_from:
                self._live_from = record.seq

    # Approvals -------------------------------------------------------------------------------

    def _runs_again(self, about: str, record: RecordedUnit, risk: str | None) -> bool:
        """Whether the call an approval decided began on that answer, and runs again now."""
        call = self.recorded.get(about)
        if call is None or call.status == "done" or call.seq < record.seq:
            return False
        parent = _current_unit.get()
        if parent is not None and parent.key == about:
            # Asked inside the call (a harness turn's): it runs now, or replays a failure.
            return call.status == "started"
        if _replaying.get() and self.divergence == "strict":
            return False  # the call itself ends the replay
        if call.status == "started":
            self._interrupted(Unit("tool", about, call.digest, call.label, True, risk=risk))
        return True

    def _waits(self, unit: Unit) -> Future[None]:
        """The call needs an approval, and has not begun: the run records that instead of its
        start, so a resume lets it ask first, whatever became of it."""
        wait = replace(unit, kind="wait", key=f"wait:{unit.key}")
        with self._lock:
            self._make_void(wait, [unit.key])
        return self._record(wait, "done", None)

    def _waited(self, unit: Unit) -> bool:
        record = self.recorded.get(f"wait:{unit.key}")
        return (
            record is not None
            and record.digest == unit.digest
            and (self._live_from is None or record.seq <= self._live_from)
        )

    async def _ask_first(self, unit: Unit, call: Callable[[], Awaitable[Any]]) -> Any:
        """Let a call that needs an approval say so. It is no unit yet: what decides it (its
        hooks) replays, and the call itself is looked up once it is approved. One that needs none
        now has run: the program is another one, which only a lenient run goes on with."""
        if self._stopped is not None:
            raise self._stopped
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
        self._taint(self.recorded[f"wait:{unit.key}"])
        await asyncio.wrap_future(self._record(unit, "done", payload))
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
            self._make_void(
                unit,
                [
                    key
                    for key in self.recorded
                    if (
                        key == about
                        or _within(key, about)
                        or key.startswith(f"{asked}#")
                        or f":{asked}#" in key
                    )
                    and key not in self._settled_keys
                    and key != unit.key
                    and not (parent is not None and parent.key == key)
                ],
            )

    def _make_void(self, unit: Unit, keys: list[str]) -> None:
        """Forget these records, on disk in one transaction with the approval's new answer."""
        for key in keys:
            del self.recorded[key]
        self._void.setdefault(unit.key, []).extend(keys)

    def _ends_replay(self, unit: Unit, payload: str | bytes | None) -> None:
        """A finished call that replays ran no further than its finished units (a lenient run
        may have changed since, and runs what is new live)."""
        if _replaying.get() and self.divergence == "strict":
            raise ReplayedFailure(
                f"{unit.label} did not finish when the call around it ran, and a replay runs "
                "nothing for real",
                payload,
            )

    def _reentered(self, unit: Unit) -> None:
        """After a finished call replayed: every Python unit it recorded must have replayed, or
        what one of them wrote is missing from the program."""
        if self.divergence != "strict" or self._stopped is not None:
            return
        prefix = f"{unit.key}>"
        for key, record in list(self.recorded.items()):
            kind, site = key.split(":", 1)
            if kind != "python" or record.status != "done" or key in self._settled_keys:
                continue
            if site.startswith(prefix) and not any(
                char == ">" and site[:index] in self.recorded
                for index, char in enumerate(site)
                if index >= len(prefix)
            ):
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
            confirm = self.confirm
            if confirm is None and sys.stdin is not None and sys.stdin.isatty():
                confirm = _ask_on_terminal
            if confirm is None or not confirm(f"{message}; go on without it?"):
                self._stopped = UnknownOutcome(f"{message}; its outcome is unknown")
                raise self._stopped
        else:
            print(f"kedi-durable: warning: {message}", file=sys.stderr, flush=True)

    def _interrupted(self, unit: Unit) -> None:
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
            confirm = self.confirm
            if confirm is None and sys.stdin is not None and sys.stdin.isatty():
                confirm = _ask_on_terminal
            if confirm is None or not confirm(f"{message}; run it again?"):
                self._stopped = UnknownOutcome(f"{message}; its outcome is unknown")
                raise self._stopped
        else:
            again = (
                "the harness continues it where it can"
                if unit.kind == "turn"
                else "running it again"
            )
            print(f"kedi-durable: warning: {message}; {again}", file=sys.stderr, flush=True)
        self.counts.rerun_interrupted += 1

    def _record(self, unit: Unit, status: str, payload: str | bytes | None) -> Future[None]:
        with self._lock:
            record = RecordedUnit(unit.kind, status, unit.digest, payload, unit.label, self._seq)
            self._seq += 1
            self.recorded[unit.key] = record
            # What the unit did to the artifact inventories goes to disk with its record.
            changed = self.artifacts.changes() if status != "started" and self.artifacts else ()
            void = [key for key in self._void.pop(unit.key, ()) if key not in self.recorded]
            # Submitted under the lock: the journal commits records in the order of their seq.
            future = self.journal.put_unit(self.run_id, unit.key, record, changed, void)
            if unit.batched:
                self._queued = future
        if unit.batched:
            future.add_done_callback(self._noted)
        return future

    def _forget(self, unit: Unit) -> Future[None]:
        """No record of a unit that raised, nor of the answers that let a tool run: it runs again
        if the run comes back to it, and is asked about again."""
        approvals = f"approval:{unit.key.split(':', 1)[1]}#"
        with self._lock:
            keys = [unit.key]
            if unit.kind == "tool":
                keys += [
                    k for k in self.recorded if k.startswith(approvals) or f":{approvals}" in k
                ]
            for key in keys:
                self.recorded.pop(key, None)
            future = self.journal.delete_units(self.run_id, keys)
            if unit.batched:
                self._queued = future
        if unit.batched:
            future.add_done_callback(self._noted)
        return future

    def _failed(
        self, unit: Unit, error: Exception, failure: Callable[[Exception], bytes | None] | None
    ) -> Future[None]:
        """A unit raised: record the failure when the caller gives one, or forget the start."""
        payload = failure(error) if failure is not None else None
        return self._forget(unit) if payload is None else self._record(unit, "failed", payload)

    def _flushed(self) -> Future[None] | None:
        """The last queued record, if it is not on disk yet: the journal commits in order, so
        once it is, every earlier record is too."""
        queued = self._queued
        return None if queued is None or queued.done() else queued

    def _noted(self, future: Future[None]) -> None:
        error = future.exception()
        if error is not None and self._write_failure is None:
            self._write_failure = error

    def stop(self, error: DurableError) -> DurableError:
        """Stop the run: no unit runs or replays after this one."""
        with self._lock:
            if self._stopped is None:
                self._stopped = error
        return self._stopped

    def _raise_swallowed_stop(self, unit: Unit) -> None:
        """A harness turn that ends after the run stopped is not recorded: the stop may have
        been raised inside one of its calls and handed to the model as the tool's error (a Codex
        tool callback does that), so its answer is not what the run would have given. Other
        units that finish then are recorded: they did their work."""
        if unit.kind == "turn" and self._stopped is not None:
            raise self._stopped

    @property
    def stopped(self) -> DurableError | None:
        return self._stopped

    def raise_write_failure(self) -> None:
        """Stop the run if a record that nothing waited for did not reach the journal: later
        records would replay without it."""
        if self._write_failure is not None:
            raise DurableError(
                f"the journal could not record a unit of run {self.run_id!r}: {self._write_failure}"
            ) from self._write_failure

    def _start_waits(self, unit: Unit) -> bool:
        return not unit.batched or self.interrupted_tools == "ask"

    async def arun(
        self,
        unit: Unit,
        call: Callable[[], Awaitable[Any]],
        *,
        failure: Callable[[Exception], bytes | None] | None = None,
        waits: tuple[type[Exception], ...] = (),
    ) -> Any:
        """Run or replay ``unit``. ``waits``: the errors by which a call says, before it does
        anything, that it needs an approval first."""
        failed = True
        try:
            if waits and self._waited(unit):
                return await self._ask_first(unit, call)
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
                self.counts.replayed += 1
                failed = False
                return replay.payload
            if not unit.batched:
                queued = self._flushed()
                if queued is not None:
                    await asyncio.wrap_future(queued)
                self.raise_write_failure()
            if unit.effectful:
                started = self._record(unit, "started", None)
                if self._start_waits(unit):
                    await asyncio.wrap_future(started)
            token = _current_unit.set(unit)
            try:
                payload = await call()
                self._raise_swallowed_stop(unit)
            except waits:
                await asyncio.wrap_future(self._waits(unit))
                raise
            except Exception as error:
                # The unit failed and its failure reaches the program, so its outcome is known.
                # Cancellation and Ctrl-C are not Exceptions: a unit stopped that way keeps its
                # started marker, and a resume warns before running it again. So does a unit
                # the run itself stopped in: it may have done its work first.
                if unit.effectful and error is not self._stopped:
                    settled = self._failed(unit, error, failure)
                    if not unit.batched:
                        await asyncio.wrap_future(settled)
                raise
            finally:
                _current_unit.reset(token)
            done = self._record(unit, "done", payload)
            if not unit.batched:
                await asyncio.wrap_future(done)
            self.counts.live += 1
            failed = False
            return payload
        finally:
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
                self.counts.replayed += 1
                failed = False
                return replay.payload
            if not unit.batched:
                queued = self._flushed()
                if queued is not None:
                    queued.result()
                self.raise_write_failure()
            if unit.effectful:
                started = self._record(unit, "started", None)
                if self._start_waits(unit):
                    started.result()
            token = _current_unit.set(unit)
            try:
                payload = call()
                self._raise_swallowed_stop(unit)
            except Exception as error:
                if unit.effectful and error is not self._stopped:
                    settled = self._failed(unit, error, failure)
                    if not unit.batched:
                        settled.result()
                raise
            finally:
                _current_unit.reset(token)
            done = self._record(unit, "done", payload)
            if not unit.batched:
                done.result()
            self.counts.live += 1
            failed = False
            return payload
        finally:
            self._settled(unit, failed=failed)


def _within(key: str, outer: str) -> bool:
    """Whether the unit ``key`` ran inside the unit ``outer``, at any depth: a unit inside another
    is keyed "<kind>:<outer key>><its own call path>"."""
    return f":{outer}>" in key


_KEDI_STEPS = frozenset({"approval", "hook"})
"""Units Kedi itself runs around a tool's body (deciding whether it runs), not the tool's code: a
tool that replays does not reach them. One that runs again replays its hooks and asks its
approvals."""

_REENTER: Any = RecordedUnit("tool", "done", "", None, "re-entered")
"""``_before``'s answer for a finished tool with units inside: run it, its inner units replay."""


def _ask_on_terminal(question: str) -> bool:
    print(f"kedi-durable: {question} [y/N] ", end="", file=sys.stderr, flush=True)
    answer = sys.stdin.readline().strip().lower()
    return answer in ("y", "yes")
