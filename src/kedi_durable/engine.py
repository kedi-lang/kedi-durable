"""The durable run: records each unit as it finishes and replays recorded units on resume.

A unit is one model request or one tool call. Before a unit runs, the run looks it up by its key:

- **Recorded and finished, same digest:** the recorded payload is returned and nothing is sent.
- **Recorded with another digest:** the program asked a different request here. Strict mode
  raises :class:`Divergence`. Lenient mode runs the unit live and replaces the record.
- **A tool that started and never finished:** its outcome is unknown. ``interrupted_tools``
  decides: ``rerun`` runs it again with a warning; ``ask`` asks on a terminal and otherwise stops
  with :class:`UnknownOutcome`.
- **Not recorded:** the unit runs live.

A tool's start is committed before its body runs, and every result is committed before the unit
returns, so a crash at any point leaves the journal saying what is known.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal

from .store import Journal, RecordedUnit

InterruptedTools = Literal["rerun", "ask"]

_current_unit: ContextVar["Unit | None"] = ContextVar("kedi_durable_current_unit", default=None)


def current_unit() -> "Unit | None":
    """The unit whose call is running in this context (None outside a unit)."""
    return _current_unit.get()
DivergenceMode = Literal["strict", "lenient"]


class DurableError(RuntimeError):
    """A durable run cannot continue."""


class Divergence(DurableError):
    """The program asked for a different unit than the one recorded at this point."""


class UnknownOutcome(DurableError):
    """A tool started in an earlier attempt and never finished, and the policy is ``ask``."""


class ConcurrentRepeat(DurableError):
    """Two units from the same Kedi site ran at once, so their keys would depend on timing."""


class DuplicateUnit(DurableError):
    """Two units in one attempt got the same key (for example, two tool calls with one id)."""


@dataclass(frozen=True)
class Unit:
    kind: str  # "model" or "tool"
    key: str
    digest: str
    label: str  # what a person reads in a warning, e.g. "tool lookup({"city": "Ankara"})"
    effectful: bool  # a tool: its start is recorded before it runs
    slot: tuple[str, str] | None = None  # (kind, site) while counted by occurrence
    occurrence: int | None = None
    risk: str | None = None  # a tool's declared risk, when Kedi passes it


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
    ) -> Unit:
        """Name a unit at the current call path.

        A tool call with an id (the model's ``tool_call_id``) is keyed by it: the model response
        that holds the id is itself recorded, so the id is the same on resume, and tool calls
        from one response may run in any order. Other units are keyed by their occurrence at
        their call path. Two such units in flight at once from one site would make that
        occurrence depend on timing, so the second is refused.
        """
        if site is None:
            site = self.path()
        if call_id is not None:
            key = f"{kind}:{site}:{call_id}"
            with self._lock:
                if key in self._settled_keys:
                    raise DuplicateUnit(
                        f"{label} reuses the call id {call_id!r} of an earlier tool call in this "
                        "run at the same Kedi statement, so its recorded result would be replayed "
                        "for a different call"
                    )
            return Unit(kind, key, digest, label, kind == "tool", risk=risk)
        slot = (kind, site)
        with self._lock:
            if self._in_flight.get(slot):
                raise ConcurrentRepeat(
                    f"{label} runs at the same time as another {kind} request from the same "
                    f"Kedi statement ({site or 'top level'}). A durable run cannot tell such "
                    "requests apart on resume; run them one after another."
                )
            n = self._occurrences.get(slot, 0)
            self._occurrences[slot] = n + 1
            self._in_flight[slot] = 1
        return Unit(kind, f"{kind}:{site}#{n}", digest, label, kind == "tool", slot, n, risk)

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

    def _before(self, unit: Unit) -> RecordedUnit | None:
        """The recorded payload to replay, or None to run the unit live (after any warnings)."""
        record = self.recorded.get(unit.key)
        if record is None:
            return None
        if record.digest != unit.digest:
            if self.divergence == "strict":
                raise Divergence(
                    f"{unit.label} differs from the request this run recorded at the same point "
                    f"({unit.key}). The program or its inputs changed since the run started."
                )
            return None
        if record.status == "done":
            return record
        self._interrupted(unit)
        return None

    def _interrupted(self, unit: Unit) -> None:
        message = f"{unit.label} started in an earlier attempt and never finished"
        if unit.risk == "read_only":
            # Running a read-only tool again changes nothing, whatever the policy (P1).
            print(f"kedi-durable: {message}; it is read-only, running it again", file=sys.stderr, flush=True)
            self.counts.rerun_interrupted += 1
            return
        if self.interrupted_tools == "ask":
            confirm = self.confirm
            if confirm is None and sys.stdin is not None and sys.stdin.isatty():
                confirm = _ask_on_terminal
            if confirm is None or not confirm(f"{message}; run it again?"):
                raise UnknownOutcome(f"{message}; its outcome is unknown")
        else:
            print(f"kedi-durable: warning: {message}; running it again", file=sys.stderr, flush=True)
        self.counts.rerun_interrupted += 1

    def _record(self, unit: Unit, status: str, payload: str | None) -> Any:
        record = RecordedUnit(unit.kind, status, unit.digest, payload, unit.label)
        self.recorded[unit.key] = record
        return self.journal.put_unit(self.run_id, unit.key, record)

    def _forget(self, unit: Unit) -> Any:
        self.recorded.pop(unit.key, None)
        return self.journal.delete_unit(self.run_id, unit.key)

    async def arun(self, unit: Unit, call: Callable[[], Awaitable[str]]) -> str:
        failed = True
        try:
            replay = self._before(unit)
            if replay is not None:
                self.counts.replayed += 1
                failed = False
                return replay.payload or ""
            if unit.effectful:
                await asyncio.wrap_future(self._record(unit, "started", None))
            token = _current_unit.set(unit)
            try:
                payload = await call()
            except Exception:
                # The unit failed and its failure reaches the program, so its outcome is known.
                # Cancellation and Ctrl-C are not Exceptions: a tool stopped that way keeps its
                # started marker, and a resume warns before running it again.
                if unit.effectful:
                    await asyncio.wrap_future(self._forget(unit))
                raise
            finally:
                _current_unit.reset(token)
            await asyncio.wrap_future(self._record(unit, "done", payload))
            self.counts.live += 1
            failed = False
            return payload
        finally:
            self._settled(unit, failed=failed)

    def run(self, unit: Unit, call: Callable[[], str]) -> str:
        failed = True
        try:
            replay = self._before(unit)
            if replay is not None:
                self.counts.replayed += 1
                failed = False
                return replay.payload or ""
            if unit.effectful:
                self._record(unit, "started", None).result()
            token = _current_unit.set(unit)
            try:
                payload = call()
            except Exception:
                if unit.effectful:
                    self._forget(unit).result()
                raise
            finally:
                _current_unit.reset(token)
            self._record(unit, "done", payload).result()
            self.counts.live += 1
            failed = False
            return payload
        finally:
            self._settled(unit, failed=failed)


def _ask_on_terminal(question: str) -> bool:
    print(f"kedi-durable: {question} [y/N] ", end="", file=sys.stderr, flush=True)
    answer = sys.stdin.readline().strip().lower()
    return answer in ("y", "yes")
