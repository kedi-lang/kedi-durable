"""A harness turn's Kedi tool calls are units inside the turn's (P1, finding 6), driven through the
hook with a scripted harness: each attempt is a new run over the same journal, as after a crash.

The procedure ``note`` writes to the program (``state``) and has a unit inside it (``effects``
counts the times that unit really ran). A replay that runs the procedure again with its unit
replaying makes the write again without the effect."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
from kedi.errors import KediTraceFrame

from kedi_durable import seam
from kedi_durable.engine import Divergence, DurableRun, UnknownOutcome
from kedi_durable.hooks import DurableHook
from kedi_durable.naming import digest_of
from kedi_durable.store import Journal


class Killed(BaseException):
    """The process dies: not an Exception, so a unit it stops keeps its start record."""


@dataclass
class Notes:
    active: bool = False
    adapter: str = "codex"
    events: list[Any] = field(default_factory=list)


@dataclass(frozen=True)
class Turn:
    notes: Notes
    call: Any
    continues: bool
    adapter: str = "codex"
    subject: Any = field(default_factory=lambda: {"prompt": "note a and b"})
    unrecorded: str | None = None
    frames: tuple[Any, ...] = (KediTraceFrame(kind="template", label="raw invoke w"),)


@dataclass(frozen=True)
class Call:
    notes: Notes
    tool: str
    arguments: dict[str, Any]
    adapter: str = "codex"
    call_id: str | None = None
    risk: str | None = "mutating"
    procedure: bool = True


class World:
    """One attempt: a run over the journal, the program's state, and the scripted harness."""

    def __init__(self, journal: Journal, *, kill_in: str | None = None, policy: str = "rerun"):
        self.run = DurableRun(
            journal,
            "r1",
            journal.units("r1"),
            lambda: "",
            interrupted_tools=policy,  # type: ignore[arg-type]
            confirm=lambda question: "go on without it" not in question,
        )
        self.hook = DurableHook(seam.active_run)
        self.state: list[str] = []
        self.kill_in = kill_in
        self.notes = Notes()

    def note(self, x: str) -> str:
        """The procedure: a unit inside it, then its write to the program."""
        unit = self.run.name("python", digest_of(x), f"append {x}", site="append", effectful=True)

        def body() -> bytes:
            EFFECTS.append(x)
            if x == self.kill_in:
                raise Killed
            return b""

        self.run.run(unit, body)
        self.state.append(x)
        return f"noted {x}"

    def call(self, tool: str, arguments: dict[str, Any], call_id: str | None) -> str:
        return self.note(**arguments)

    def harness_calls(self, *words: str) -> Any:
        """The harness's turn: it calls ``note`` for each word, through the hook."""

        def run_turn(interrupted: bool = False) -> Any:
            self.notes.active = True
            try:
                for word in words:
                    call = Call(self.notes, "note", {"x": word})
                    self.hook.harness_tool_sync(call, lambda w=word: self.note(w))
            finally:
                self.notes.active = False
            return Record("answer", ())

        return run_turn

    def turn(self, *words: str, continues: bool = True) -> Any:
        seam.activate(self.run)
        try:
            turn = Turn(self.notes, self.call, continues)
            return self.hook.harness_turn_sync(turn, self.harness_calls(*words))
        finally:
            seam.deactivate(self.run)


@dataclass(frozen=True)
class Record:
    value: Any
    events: tuple[Any, ...]


EFFECTS: list[str] = []


@pytest.fixture
def journal(tmp_path: Any) -> Any:
    EFFECTS.clear()
    with Journal(tmp_path / "journal.sqlite", fullfsync=False) as opened:
        yield opened


def test_a_finished_turn_replays_its_calls_writes_without_the_harness(journal: Journal) -> None:
    first = World(journal)
    assert first.turn("a", "b").value == "answer"
    assert first.state == ["a", "b"]
    again = World(journal)
    assert again.turn("never called").value == "answer"  # the harness does not run
    assert again.state == ["a", "b"]
    assert EFFECTS == ["a", "b"]


def test_an_interrupted_turn_makes_its_finished_calls_writes_before_it_continues(
    journal: Journal,
) -> None:
    """The run dies inside the second call. Codex does not repeat the call it finished, so its
    write is made again first; the call it repeats resumes inside it."""
    first = World(journal, kill_in="b")
    with pytest.raises(Killed):
        first.turn("a", "b")
    assert first.state == ["a"]
    resumed = World(journal)
    assert resumed.turn("b", "c").value == "answer"
    assert resumed.state == ["a", "b", "c"]
    assert EFFECTS == ["a", "b", "b", "c"]  # b's unit never finished: it ran again


def test_a_resent_turn_replays_the_calls_it_makes_again(journal: Journal) -> None:
    """A bridge sends the turn again from the start: its calls arrive again and replay."""
    first = World(journal, kill_in="b")
    with pytest.raises(Killed):
        first.turn("a", "b", continues=False)
    resumed = World(journal)
    assert resumed.turn("a", "b", continues=False).value == "answer"
    assert resumed.state == ["a", "b"]
    assert EFFECTS == ["a", "b", "b"]


def test_a_resent_turn_that_skips_a_finished_call_stops_a_strict_run(journal: Journal) -> None:
    first = World(journal, kill_in="b")
    with pytest.raises(Killed):
        first.turn("a", "b", continues=False)
    resumed = World(journal)
    with pytest.raises(Divergence, match=r"note.*\"a\".*did not call it again"):
        resumed.turn("c", continues=False)


def test_a_call_the_harness_does_not_make_again_meets_the_interrupted_policy(
    journal: Journal,
) -> None:
    first = World(journal, kill_in="b")
    with pytest.raises(Killed):
        first.turn("a", "b")
    asked = World(journal, policy="ask")
    with pytest.raises(UnknownOutcome, match="was not run again"):
        asked.turn("c")
