"""A harness turn's Kedi tool calls are units inside the turn's (P1, finding 6), driven through the
hook with a scripted harness: each attempt is a new run over the same journal, as after a crash.

The procedure ``note`` writes to the program (``state``) and has a unit inside it (``effects``
counts the times that unit really ran). A replay that runs the procedure again with its unit
replaying makes the write again without the effect."""

from __future__ import annotations

import asyncio
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from functools import partial
from threading import Event, Thread
from time import sleep
from typing import Any

import pytest
from kedi.errors import KediTraceFrame

from kedi_durable import order, seam
from kedi_durable.codec import Unrecordable
from kedi_durable.engine import Divergence, DurableRun, UnknownOutcome
from kedi_durable.errors import RequestFailed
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
    kept: bool = False
    earlier: tuple[Any, ...] = ()
    stopped: Event = field(default_factory=Event)


@dataclass(frozen=True)
class Turn:
    notes: Notes
    call: Any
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
    fn: Any = None


class World:
    """One attempt: a run over the journal, the program's state, and the scripted harness."""

    def __init__(
        self,
        journal: Journal,
        *,
        kill_in: str | None = None,
        kill_on: int = 1,
        policy: str = "rerun",
        divergence: str = "strict",
        confirm: Any = lambda question: "go on without it" not in question,
    ):
        self.run = DurableRun(
            journal,
            "r1",
            journal.units("r1"),
            lambda: "",
            interrupted_tools=policy,  # type: ignore[arg-type]
            divergence=divergence,  # type: ignore[arg-type]
            confirm=confirm,
        )
        self.hook = DurableHook(seam.active_run)
        self.state: list[str] = []
        self.kill_in = kill_in
        self.kill_on = kill_on
        self.notes = Notes()
        self.errors: list[str] = []
        self.names: list[str | None] = []
        self.bad: tuple[str, ...] = ()
        self.risk = "mutating"
        self.procedure = True
        self.left: Any = None  # makes the requests that a call, or a step, leaves behind

    def note(self, x: str) -> str:
        """The procedure: a unit inside it, then its write to the program."""
        unit = self.run.name("python", digest_of(x), f"append {x}", site="append", effectful=True)

        def body() -> bytes:
            EFFECTS.append(x)
            if x == self.kill_in and EFFECTS.count(x) == self.kill_on:
                raise Killed
            return b""

        self.run.run(unit, body)
        self.state.append(x)
        return f"noted {x}"

    def call(self, tool: str, arguments: dict[str, Any], call_id: str | None) -> str:
        return self.fail_after(**arguments)

    def fail_after(self, x: str) -> str:
        """``note``, which then fails for the words in ``bad`` with an error a model can read."""
        said = self.note(x)
        if self.left is not None:
            self.hook.requested(self.left(x))
        if x in self.bad:
            raise LookupError(f"no {x}")
        return said

    def made(self, word: str, swallow: bool) -> None:
        call = Call(self.notes, "note", {"x": word}, risk=self.risk, procedure=self.procedure)
        try:
            self.hook.harness_tool_sync(call, lambda: self.fail_after(word))
        except Exception as error:
            if not swallow:
                raise
            self.errors.append(type(error).__name__)

    def harness_calls(self, *words: str | tuple[str, ...], kept: bool, swallow: bool) -> Any:
        """The harness's turn: it calls ``note`` for each word, through the hook, and for those of a
        tuple at the same time. ``kept``: on
        resume, the harness goes on with the earlier attempt (Codex continuing on its thread).
        ``swallow``: a call's error goes back to the model as text (a Codex tool callback).
        ``"die"`` as a word: the process dies there, after the calls before it; ``"503"``: the
        turn fails there with an ordinary error; ``"cut"``: a session's interrupt or a deadline ends
        the harness's own wait; ``"step"``: a handler of the program leaves a
        request behind, around a tool of the harness's own."""

        def run_turn(interrupted: bool = False, name: str | None = None) -> Any:
            self.names.append(name)
            self.notes.kept = kept and interrupted
            self.notes.active = True
            try:
                for word in words:
                    if word == "die":
                        raise Killed
                    if word == "503":
                        raise RuntimeError("503 from the harness")
                    if word == "cut":
                        raise CancelledError
                    if word == "step":
                        self.hook.requested(self.left(word))
                        continue
                    if isinstance(word, str):
                        self.made(word, swallow)
                        continue
                    with ThreadPoolExecutor() as pool:
                        made = [
                            pool.submit(copy_context().run, self.made, w, swallow) for w in word
                        ]
                    for call in made:
                        call.result()
            finally:
                self.notes.active = False
            return Record("answer", ())

        return run_turn

    def turn(self, *words: str | tuple[str, ...], kept: bool = False, swallow: bool = False) -> Any:
        seam.activate(self.run)
        try:
            turn = Turn(self.notes, self.call)
            return self.hook.harness_turn_sync(
                turn, self.harness_calls(*words, kept=kept, swallow=swallow)
            )
        finally:
            seam.deactivate(self.run)


@dataclass(frozen=True)
class Record:
    value: Any
    events: tuple[Any, ...]


EFFECTS: list[str] = []


class Steps(World):
    """Its calls have two steps each. Where these really run, they do so in the order ``steps``.
    ``ended``: all of them, as they ended or replayed."""

    def __init__(self, journal: Journal, *steps: str, **settings: Any) -> None:
        super().__init__(journal, **settings)
        self.steps = steps
        self.ended: list[str] = []
        self.dead = False
        told = self.run.order.ended

        def ended(key: str) -> None:
            if key.startswith("python:"):
                self.ended.append(key.rpartition(">>")[2].partition("#")[0])
            told(key)

        self.run.order.ended = ended  # type: ignore[method-assign]

    def note(self, x: str) -> str:
        for step in (f"{x}1", f"{x}2"):
            unit = self.run.name("python", digest_of(step), step, site=step, effectful=True)
            self.run.run(unit, partial(self.step, step))
        return f"noted {x}"

    def step(self, name: str) -> bytes:
        while not self.dead and next(s for s in self.steps if s not in EFFECTS) != name:
            sleep(0.01)
        if self.dead or name == self.kill_in:
            self.dead = True
            raise Killed
        sleep(0.05)  # what ended before it is recorded
        EFFECTS.append(name)
        return b""


TOGETHER = ("a1", "b1", "b2", "a2")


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


def _killed_in_b(journal: Journal, *words: str) -> None:
    first = World(journal, kill_in="b")
    with pytest.raises(Killed):
        first.turn(*(words or ("a", "b")))
    assert first.state == ["a"]


def test_a_turn_has_one_name_on_every_attempt_and_no_other_runs(
    journal: Journal, tmp_path: Any
) -> None:
    """A harness names what it keeps for a turn outside Kedi by the turn's name (a Claude
    session), and finds that again after a crash: the same name on the next attempt. A run
    started over in a new journal at the same path, with the same id, has other names: it found
    the first run's sessions, was asked to continue them, and ended without its tools' writes
    and with no error."""

    def world(opened: Journal, **settings: Any) -> World:
        opened.claim_run("r1", program="p.kedi", files="{}", identity="{}", policy="rerun")
        return World(opened, **settings)

    first = world(journal, kill_in="b")
    with pytest.raises(Killed):
        first.turn("a", "b")
    resumed = world(journal)
    resumed.turn("a", "b")
    assert first.names == resumed.names and len(first.names[0] or "") == 64
    for attempt in range(2):  # the same path, twice: the second journal is a new one
        with Journal(tmp_path / "again.sqlite", fullfsync=False) as again:
            other = world(again)
            other.turn("a", "b")
            assert other.names != first.names
            if attempt == 0:
                earlier = other.names
        (tmp_path / "again.sqlite").unlink()
    assert other.names != earlier


def test_a_kept_turn_makes_a_finished_calls_writes_before_the_next_call(journal: Journal) -> None:
    """Codex goes on with the cut attempt and does not repeat the call it finished: that call's
    write is made, in its place, before the call Codex makes again (it resumes inside it)."""
    _killed_in_b(journal)
    resumed = World(journal)
    assert resumed.turn("b", "c", kept=True).value == "answer"
    assert resumed.state == ["a", "b", "c"]
    assert EFFECTS == ["a", "b", "b", "c"]  # b's unit never finished: it ran again


def test_a_kept_turn_whose_harness_makes_a_finished_call_again_stops_a_strict_run(
    journal: Journal,
) -> None:
    """Codex goes on with an attempt that finished ``a``, and makes ``a`` again: a call whose
    answer never reached it, or a new one (the same procedure again)? Either guess can lose or
    double a write: a strict run stops; a lenient one takes it as the same call."""
    _killed_in_b(journal)
    with pytest.raises(Divergence, match="it may repeat that call, or make a new one"):
        World(journal).turn("a", "b", kept=True)
    lenient = World(journal, divergence="lenient")
    assert lenient.turn("a", "b", kept=True).value == "answer"
    assert lenient.state == ["a", "b"]


@pytest.mark.parametrize("procedure", [False, True], ids=["python", "procedure"])
def test_a_tool_that_only_reads_runs_again_when_codex_asks_it_again(
    journal: Journal, procedure: bool
) -> None:
    """``job_status()`` said that the job runs. The recorded answer would say so for ever."""
    jobs = iter(["running", "running", "done"])
    said: list[str] = []

    def asks(*words: str) -> World:
        world = World(journal)
        world.risk, world.procedure = "read_only", procedure
        world.fail_after = lambda x: said.append(next(jobs)) or said[-1]  # type: ignore[method-assign]
        return world

    for _ in range(2):
        with pytest.raises(Killed):
            asks().turn("status", "die", kept=bool(said))
    asks().turn("status", kept=True)
    assert said == ["running", "running", "done"]
    assert asks().turn("no harness", kept=True).value == "answer", "the turn is over"
    assert said[3:] == []


def test_a_kept_turn_cut_after_a_call_stops_when_the_call_comes_again(journal: Journal) -> None:
    first = World(journal)
    with pytest.raises(Killed):
        first.turn("a", "die")
    with pytest.raises(Divergence, match="cannot tell"):
        World(journal).turn("a", kept=True)


def test_a_kept_turn_cut_in_a_repeated_call_takes_the_cut_one(journal: Journal) -> None:
    """The turn made ``a`` twice and was cut in the second; Codex makes the cut call again (as
    the live check saw): it is the cut one, and the first one's write is made before it."""
    first = World(journal, kill_in="a", kill_on=2)
    with pytest.raises(Killed):
        first.turn("a", "a")
    resumed = World(journal)
    assert resumed.turn("a", kept=True).value == "answer"
    assert resumed.state == ["a", "a"]
    assert EFFECTS == ["a", "a", "a"]  # the cut call's unit ran again, the first did not


def test_a_kept_turn_makes_a_new_call_after_the_cut_one(journal: Journal) -> None:
    """After the call it was cut in, Codex makes the finished call's tool again: by then that
    call's write was made in its place, so this one is new, and runs."""
    _killed_in_b(journal)
    resumed = World(journal)
    assert resumed.turn("b", "a", kept=True).value == "answer"
    assert resumed.state == ["a", "b", "a"]
    assert EFFECTS == ["a", "b", "b", "a"]


def test_a_kept_turn_that_makes_no_call_makes_its_finished_calls_writes(journal: Journal) -> None:
    """The attempt finished on Codex's thread and was never recorded: Codex makes no call, and
    the writes of the calls it finished are made when the turn ends."""
    first = World(journal)
    with pytest.raises(Killed):
        first.turn("a", "b", "die")
    resumed = World(journal)
    assert resumed.turn(kept=True).value == "answer"
    assert resumed.state == ["a", "b"]
    assert EFFECTS == ["a", "b"]


def test_a_turn_sent_again_replays_the_calls_it_makes_again(journal: Journal) -> None:
    """A bridge sends the turn again from its start, and so does Codex when the attempt never
    reached its thread: the calls arrive again and replay, none twice."""
    _killed_in_b(journal)
    resumed = World(journal)
    assert resumed.turn("a", "b").value == "answer"
    assert resumed.state == ["a", "b"]
    assert EFFECTS == ["a", "b", "b"]


def test_a_resent_turn_that_skips_a_finished_call_stops_a_strict_run(journal: Journal) -> None:
    _killed_in_b(journal)
    resumed = World(journal)
    with pytest.raises(Divergence, match=r"note.*\"a\".*did not call it again"):
        resumed.turn("c")


def test_a_call_the_harness_does_not_make_again_meets_the_interrupted_policy(
    journal: Journal,
) -> None:
    _killed_in_b(journal)
    asked = World(journal, policy="ask")
    with pytest.raises(UnknownOutcome, match="was not run again"):
        asked.turn("c", kept=True)


def test_a_stop_a_harness_hands_its_model_still_stops_the_run(journal: Journal) -> None:
    """Under ask, the call the run died in is not run again (the answer is no): it stops with
    UnknownOutcome. A Codex tool callback hands that error to the model, and the turn goes on to
    an answer; the turn is not recorded, and the run stops."""
    _killed_in_b(journal)
    asked = World(journal, policy="ask", confirm=lambda question: "turn's tool" not in question)
    with pytest.raises(UnknownOutcome, match="note"):
        asked.turn("b", "c", kept=True, swallow=True)
    assert asked.errors == ["UnknownOutcome", "UnknownOutcome"]
    [turn] = [record for key, record in journal.units("r1").items() if key.startswith("turn:")]
    assert turn.status == "started"


def test_a_call_that_failed_in_a_finished_turn_makes_its_writes_again(journal: Journal) -> None:
    """The harness hands its model the error of ``a``, which had written, and goes on."""
    first = World(journal)
    first.bad = ("a",)
    assert first.turn("a", "b", swallow=True).value == "answer" and first.errors == ["LookupError"]
    again = World(journal)
    again.bad = ("a",)
    assert again.turn().value == "answer"
    assert again.state == first.state == ["a", "b"]
    assert EFFECTS == ["a", "b"]


def test_a_kept_turn_makes_a_failed_calls_writes_and_its_retry_is_new(journal: Journal) -> None:
    """Codex read that ``a`` failed, was cut, goes on, and tries ``a`` again: a new call."""
    first = World(journal)
    first.bad = ("a",)
    with pytest.raises(Killed):
        first.turn("a", "die", swallow=True)
    resumed = World(journal)
    assert resumed.turn("a", kept=True).value == "answer"
    assert resumed.state == ["a", "a"] and EFFECTS == ["a", "a"]


def test_a_turn_that_failed_after_a_call_can_be_resumed(journal: Journal) -> None:
    """An ordinary error (a 503) ends the turn and the run. The harness may hold what the turn
    did, so the resume is told it was attempted, as after a crash."""
    first = World(journal)
    with pytest.raises(RuntimeError, match="503"):
        first.turn("a", "503")
    resumed = World(journal)
    assert resumed.turn(kept=True).value == "answer"  # Codex does not make the call again
    assert resumed.state == ["a"] and EFFECTS == ["a"]


def test_a_turn_that_was_cut_from_outside_did_not_fail(journal: Journal) -> None:
    """What it did outside is unknown, as after a crash: the next start meets the policy. A turn
    that failed is tried again without a question."""
    with pytest.raises(asyncio.CancelledError):
        World(journal).turn("a", "cut")
    with pytest.raises(UnknownOutcome):
        World(journal, policy="ask", confirm=lambda _: False).turn("a")
    assert World(journal, policy="ask", confirm=lambda _: True).turn("a").value == "answer"
    assert EFFECTS == ["a"]


def test_a_failed_turn_tried_again_in_one_process_makes_new_calls(journal: Journal) -> None:
    """The program catches the error and asks again: both tries wrote, and both writes replay."""
    first = World(journal)
    with pytest.raises(RuntimeError, match="503"):
        first.turn("a", "503")
    assert first.turn("a").value == "answer"
    assert first.state == ["a", "a"]
    resumed = World(journal)
    assert resumed.turn().value == "answer"
    assert resumed.state == ["a", "a"] and EFFECTS == ["a", "a"]


def test_a_resent_turn_may_skip_a_python_tool_that_only_reads(journal: Journal) -> None:
    """Its call left nothing in the program or outside: a model that chooses otherwise the second
    time does not make the run impossible to resume."""
    first = World(journal)
    first.risk, first.procedure = "read_only", False
    first.note = lambda x: f"read {x}"  # type: ignore[method-assign]
    with pytest.raises(Killed):
        first.turn("a", "die")
    assert World(journal).turn("b").value == "answer"


def test_a_value_that_cannot_be_recorded_stops_a_run_whose_harness_swallows_errors(
    journal: Journal,
) -> None:
    """The call's record cannot be written. Handed to the model as the tool's error, the turn
    would go on, and a resume would not find the call."""
    first = World(journal)
    first.note = lambda x: (n for n in range(2))  # type: ignore[assignment,method-assign,return-value]
    with pytest.raises(Unrecordable):
        first.turn("a", "b", swallow=True)


def test_a_turn_sent_again_tries_a_failed_call_again(journal: Journal) -> None:
    """A bridge's turn died after a call that failed. Sent again, the call is made again: what it
    finished replays, and the step that failed runs, as for a tool the run died in."""
    first = World(journal)
    first.bad = ("a",)
    with pytest.raises(Killed):
        first.turn("a", "die", swallow=True)
    resumed = World(journal)
    assert resumed.turn("a").value == "answer" and resumed.errors == []
    assert resumed.state == ["a"] and EFFECTS == ["a"]


@pytest.mark.parametrize("word", ["a", "step"])
def test_a_call_and_a_turn_end_after_the_requests_made_in_them(journal: Journal, word: str) -> None:
    """Also where a finished turn makes its call again."""
    ended: list[tuple[str, list[str]]] = []

    def left(x: str) -> Future[str]:
        def end() -> None:
            sleep(0.05)
            ended.append((x, [unit.status for unit in journal.units("r1").values()]))
            answer.set_result("fig")

        answer: Future[str] = Future()
        Thread(target=end).start()
        return answer

    for attempt in range(2):
        world = World(journal)
        world.left = left
        assert world.turn(word).value == "answer"
        assert len(ended) == (1 if word == "step" else attempt + 1)
    before = ["started"] if word == "step" else ["started", "started", "done"]
    assert ended[0] == (word, before)  # the turn, its call, and the unit in that


def test_a_request_that_fails_in_a_call_stops_the_turn(journal: Journal) -> None:
    def left(x: str) -> Future[str]:
        answer: Future[str] = Future()
        answer.set_exception(ConnectionError("no answer"))
        return answer

    first = World(journal)
    first.left = left
    with pytest.raises(RequestFailed, match="a request that .* made failed") as stopped:
        first.turn("a", swallow=True)  # its error goes back to the model, and the run ends for it
        first.run.ended()
    assert isinstance(stopped.value.error, ConnectionError)
    assert World(journal).turn("a").value == "answer"
    assert EFFECTS == ["a"]  # the call ran again, and what had finished in it did not


def test_calls_made_at_the_same_time_replay_at_the_same_time(journal: Journal) -> None:
    """In a finished turn, each step finds what the ones before it did, of all the calls."""
    first = Steps(journal, *TOGETHER)
    assert first.turn(("a", "b")).value == "answer"
    again = Steps(journal)
    assert again.turn("never called").value == "answer"
    assert again.ended == first.ended == [*TOGETHER] == EFFECTS


@pytest.mark.parametrize("kept", [True, False])
def test_a_cut_call_replays_beside_the_one_that_ran_beside_it(journal: Journal, kept: bool) -> None:
    """The harness makes the cut call again, or (sent again) both. What finished replays where it
    was: the other call's steps come between the two of the cut one."""
    with pytest.raises(Killed):
        Steps(journal, *TOGETHER, kill_in="a2").turn(("a", "b"))
    resumed = Steps(journal, "a2", "c1", "c2")
    assert resumed.turn("a" if kept else ("a", "b"), "c", kept=kept).value == "answer"
    assert resumed.ended == [*TOGETHER, "c1", "c2"] == EFFECTS


def test_a_new_call_comes_after_all_that_ended_before_it(journal: Journal) -> None:
    with pytest.raises(Killed):
        Steps(journal, *TOGETHER, "c1", kill_in="c1").turn(("a", "b"), "c")
    resumed = Steps(journal, "d1", "d2", "c1", "c2")
    assert resumed.turn("d", "c", kept=True).value == "answer"
    assert resumed.ended == [*TOGETHER, "d1", "d2", "c1", "c2"] == EFFECTS


def test_a_call_that_ran_beside_the_cut_one_and_comes_again_cannot_be_told(
    journal: Journal,
) -> None:
    """It replays by itself then, beside the cut one: the repeat may be that call, or a new one."""
    with pytest.raises(Killed):
        Steps(journal, *TOGETHER, kill_in="a2").turn(("a", "b"))
    with pytest.raises(Divergence, match="cannot tell which"):
        Steps(journal, "a2").turn("a", "b", kept=True)
    lenient = Steps(journal, "a2", divergence="lenient")
    assert lenient.turn("a", "b", kept=True).value == "answer"
    assert lenient.ended == [*TOGETHER] == EFFECTS


@pytest.mark.waits_in_vain
def test_a_model_that_makes_its_calls_one_by_one_this_time_gets_through(
    journal: Journal, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The turn is sent again. The cut step waits for those of the other call, which come only after
    it now: it goes on without them, with a warning."""
    monkeypatch.setattr(order, "LIMIT", 0.02)
    with pytest.raises(Killed):
        Steps(journal, *TOGETHER, kill_in="a2").turn(("a", "b"))
    resumed = Steps(journal, "a2")
    assert resumed.turn("a", "b").value == "answer"
    assert resumed.ended == ["a1", "a2", "b1", "b2"] and EFFECTS == [*TOGETHER]
    assert "going on without it" in capsys.readouterr().err
