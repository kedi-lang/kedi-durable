from __future__ import annotations

import asyncio
import contextlib
import io
import itertools
import sys
import threading
import time
from concurrent.futures import Future
from contextvars import Context
from pathlib import Path
from typing import Any

import pytest

import kedi_durable
from kedi_durable import engine
from kedi_durable.engine import (
    ConcurrentRepeat,
    Divergence,
    DurableError,
    DurableRun,
    UnknownOutcome,
)
from kedi_durable.store import Journal, RecordedUnit


@pytest.fixture
def journal(tmp_path: Path):
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        yield journal


def make_run(journal: Journal, site: str = "s", **kw) -> DurableRun:
    _, recorded = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
    return DurableRun(journal, "r", recorded, lambda: site, **kw)


def test_a_finished_unit_replays_without_running(journal: Journal) -> None:
    first = make_run(journal)
    assert first.run(first.name("model", "d1", "a model request"), lambda: "answer") == "answer"
    resumed = make_run(journal)
    calls = []
    unit = resumed.name("model", "d1", "a model request")
    assert resumed.run(unit, lambda: calls.append(1) or "other") == "answer"
    assert calls == [] and resumed.counts.replayed == 1


def test_a_changed_request_stops_a_strict_run_and_runs_live_in_a_lenient_one(
    journal: Journal,
) -> None:
    first = make_run(journal)
    first.run(first.name("model", "d1", "a model request"), lambda: "old")
    strict = make_run(journal)
    with pytest.raises(Divergence, match="differs from the unit"):
        strict.run(strict.name("model", "d2", "a model request"), lambda: "new")
    lenient = make_run(journal, divergence="lenient")
    assert lenient.run(lenient.name("model", "d2", "a model request"), lambda: "new") == "new"
    assert journal.units("r")["model:s#0"].digest == "d2"


def test_an_interrupted_tool_reruns_with_a_warning(
    journal: Journal, capsys: pytest.CaptureFixture[str]
) -> None:
    journal.put_unit(
        "r", "tool:s:c1", RecordedUnit("tool", "started", "d", None, "tool t()")
    ).result()
    run = make_run(journal)
    assert run.run(run.name("tool", "d", "tool t()", call_id="c1"), lambda: "ok") == "ok"
    assert "tool t() started in an earlier attempt and never finished" in capsys.readouterr().err
    assert run.counts.rerun_interrupted == 1


def test_a_record_tells_where_its_unit_began(journal: Journal) -> None:
    """In the last attempt that ran it. A request has no record of its start."""

    def attempt(cut: bool) -> dict[str, RecordedUnit]:
        run = make_run(journal)

        def asks() -> str:
            run.run(run.name("model", "d", "a model request"), lambda: "answer")
            if cut:
                raise KeyboardInterrupt
            return "ok"

        with contextlib.suppress(KeyboardInterrupt):
            run.run(run.name("tool", "d", "tool t()", call_id="c1", reentrant=True), asks)
        return {key.partition(":")[0]: unit for key, unit in journal.units("r").items()}

    units = attempt(cut=True)
    assert units["tool"].status == "started" and units["tool"].seq < units["model"].seq
    units = attempt(cut=False)
    assert units["model"].began is None and units["tool"].began is not None
    assert units["model"].seq < units["tool"].began < units["tool"].seq


def test_ask_stops_an_interrupted_tool_unless_confirmed(journal: Journal) -> None:
    journal.put_unit(
        "r", "tool:s:c1", RecordedUnit("tool", "started", "d", None, "tool t()")
    ).result()
    refused = make_run(journal, interrupted_tools="ask", confirm=lambda question: False)
    with pytest.raises(UnknownOutcome, match="its outcome is unknown"):
        refused.run(refused.name("tool", "d", "tool t()", call_id="c1"), lambda: "ok")
    no_terminal = make_run(journal, interrupted_tools="ask")  # pytest's stdin is not a TTY
    with pytest.raises(UnknownOutcome):
        no_terminal.run(no_terminal.name("tool", "d", "tool t()", call_id="c1"), lambda: "ok")
    confirmed = make_run(journal, interrupted_tools="ask", confirm=lambda question: True)
    assert (
        confirmed.run(confirmed.name("tool", "d", "tool t()", call_id="c1"), lambda: "ok") == "ok"
    )


@pytest.mark.parametrize(
    ("typed", "goes_on"), [("y\n", True), (" YES \n", True), ("\n", False), ("", False)]
)
def test_ask_asks_on_a_terminal(
    journal: Journal,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    typed: str,
    goes_on: bool,
) -> None:
    terminal = io.StringIO(typed)
    monkeypatch.setattr(terminal, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdin", terminal)
    started = RecordedUnit("tool", "started", "d", None, "tool t()")
    journal.put_unit("r", "tool:s:c1", started).result()
    run = make_run(journal, interrupted_tools="ask")
    unit = run.name("tool", "d", "tool t()", call_id="c1")
    if goes_on:
        assert run.run(unit, lambda: "ok") == "ok"
    else:
        with pytest.raises(UnknownOutcome, match="its outcome is unknown"):
            run.run(unit, lambda: "ok")
    out, err = capsys.readouterr()
    assert not out and err.startswith("kedi-durable: tool t() started in an earlier attempt")
    assert "; run it again? [y/N] " in err


@pytest.mark.parametrize(
    ("settings", "what"),
    [
        ({"interrupted_tools": "again"}, "interrupted_tools must be 'rerun' or 'ask'"),
        ({"divergence": "loose"}, "divergence must be 'strict' or 'lenient'"),
        ({"artifact_expiry": "0s"}, "artifact_expiry must be greater than zero"),
        ({"artifact_expiry": "soon"}, "artifact_expiry must be seconds or a value such as"),
        ({"artifact_expiry": "1h", "keep_artifacts": True}, "not both"),
    ],
)
def test_a_wrong_setting_is_told_before_anything_is_recorded(
    tmp_path: Path, settings: dict[str, Any], what: str
) -> None:
    program = tmp_path / "p.kedi"
    program.write_text("= done\n")
    with pytest.raises(ValueError, match=what):
        kedi_durable.run(program, run_id="r", journal=tmp_path / "j.sqlite", **settings)
    assert [*tmp_path.iterdir()] == [program]


def test_a_tool_that_raises_forgets_its_start(journal: Journal) -> None:
    run = make_run(journal)

    def fail() -> str:
        raise ValueError("bad input")

    unit = run.name("tool", "d", "tool t()", call_id="c1")
    with pytest.raises(ValueError):
        run.run(unit, lambda: run.whole(unit, fail))
    assert journal.units("r") == {}


def test_a_tool_that_raises_forgets_the_approval_it_ran_on(journal: Journal) -> None:
    """The run may come back to the call (a caught error, a resume): it is asked about again."""
    run = make_run(journal)
    approval = run.name("approval", "d", "approval of t", site="s:c1", about="tool:s:c1")
    other = run.name("approval", "d", "approval of u", site="s:c10", about="tool:s:c10")
    for unit in (approval, other):
        run.run(unit, lambda: b"allowed")

    def fail() -> str:
        raise ValueError("bad input")

    unit = run.name("tool", "d", "tool t()", call_id="c1")
    with pytest.raises(ValueError):
        run.run(unit, lambda: run.whole(unit, fail))
    assert journal.units("r").keys() == {"approval:s:c10#0"}


class NeedsApproval(Exception):
    """How a call says, before its body runs, that it needs an approval."""


async def needs_approval() -> str:
    raise NeedsApproval


def test_a_call_that_waits_for_an_approval_is_not_started(
    journal: Journal, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its trial start is no run of it: a resume does not warn about it, and lets it ask again
    before it looks the approved call up."""
    for _ in range(2):
        run = make_run(journal, interrupted_tools="ask")
        unit = run.name("tool", "d1", "tool t()", call_id="c1")
        with pytest.raises(NeedsApproval):
            asyncio.run(run.arun(unit, needs_approval, waits=(NeedsApproval,)))
        approved = run.name("tool", "d2", "tool t()", call_id="c1")  # its approval edited it
        assert run.run(approved, lambda: "ok") == "ok"
        assert {k: r.status for k, r in journal.units("r").items()} == {
            "wait:s:c1": "done",
            "tool:s:c1": "done",
        }
    assert run.counts.replayed == 1 and run.counts.live == 0
    assert capsys.readouterr().err == ""


def test_a_call_that_no_longer_asks_stops_a_strict_run_and_goes_on_in_a_lenient_one(
    journal: Journal,
) -> None:
    first = make_run(journal)
    unit = first.name("tool", "d", "tool t()", call_id="c1")
    with pytest.raises(NeedsApproval):
        asyncio.run(first.arun(unit, needs_approval, waits=(NeedsApproval,)))
    first.run(first.name("model", "d", "a model request"), lambda: "built from it")

    async def ran() -> str:
        return "ok"

    strict = make_run(journal)
    with pytest.raises(Divergence, match="ran without one now"):
        unit = strict.name("tool", "d", "tool t()", call_id="c1")
        asyncio.run(strict.arun(unit, ran, waits=(NeedsApproval,)))
    with pytest.raises(Divergence):
        strict.run(strict.name("model", "d", "a model request"), lambda: "not sent")
    lenient = make_run(journal, divergence="lenient")
    unit = lenient.name("tool", "d", "tool t()", call_id="c1")
    assert asyncio.run(lenient.arun(unit, ran, waits=(NeedsApproval,))) == "ok"
    assert lenient.run(lenient.name("model", "d", "a model request"), lambda: "new") == "new"
    assert journal.units("r")["tool:s:c1"].status == "done"


@pytest.mark.parametrize("stop", [KeyboardInterrupt, asyncio.CancelledError])
def test_a_tool_stopped_by_ctrl_c_or_cancellation_keeps_its_start(
    journal: Journal, stop: type[BaseException]
) -> None:
    run = make_run(journal)

    async def interrupted() -> str:
        raise stop()

    with pytest.raises(stop):
        asyncio.run(run.arun(run.name("tool", "d", "tool t()", call_id="c1"), interrupted))
    assert journal.units("r")["tool:s:c1"].status == "started"


def test_sequential_requests_from_one_site_are_numbered(journal: Journal) -> None:
    run = make_run(journal)
    for i in range(3):
        run.run(run.name("model", f"d{i}", "a model request"), lambda i=i: str(i))
    assert sorted(journal.units("r")) == ["model:s#0", "model:s#1", "model:s#2"]


def test_concurrent_requests_from_one_site_are_refused(journal: Journal) -> None:
    run = make_run(journal)
    inside, release = threading.Event(), threading.Event()

    def slow() -> str:
        inside.set()
        release.wait(5)
        return "slow"

    first = threading.Thread(
        target=lambda: run.run(run.name("model", "d0", "a model request"), slow)
    )
    first.start()
    inside.wait(5)
    with pytest.raises(ConcurrentRepeat, match="same Kedi statement"):
        run.name("model", "d1", "a model request")
    release.set()
    first.join()
    # Tool calls with ids from one response may run together.
    a = run.name("tool", "d", "tool t()", call_id="c1")
    b = run.name("tool", "d", "tool t()", call_id="c2")
    assert a.key != b.key


def test_a_call_id_reused_in_one_attempt_is_refused(journal: Journal) -> None:
    from kedi_durable.engine import DuplicateUnit

    run = make_run(journal)
    run.run(run.name("tool", "d", "tool t()", call_id="c1"), lambda: "first")
    with pytest.raises(DuplicateUnit, match="reuses the call id 'c1'"):
        run.name("tool", "d2", "tool t()", call_id="c1")


def test_a_failed_request_gives_its_number_back(journal: Journal) -> None:
    run = make_run(journal)

    def fail() -> str:
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        run.run(run.name("model", "d0", "a model request"), fail)
    run.run(run.name("model", "d0", "a model request"), lambda: "ok")
    assert list(journal.units("r")) == ["model:s#0"]


def test_a_lenient_run_does_not_replay_what_was_recorded_after_a_changed_unit(
    journal: Journal,
) -> None:
    """A unit recorded after the changed one may have been built from it, so it runs live too.
    A unit recorded before it replays."""
    first = make_run(journal)
    for site, digest in (("a", "da"), ("b", "db"), ("c", "dc")):
        first.run(
            first.name("model", digest, f"request {site}", site=site),
            lambda site=site: f"old {site}",
        )
    resumed = make_run(journal, divergence="lenient")
    answers = [
        resumed.run(
            resumed.name("model", digest, f"request {site}", site=site),
            lambda site=site: f"new {site}",
        )
        for site, digest in (("a", "da"), ("b", "changed"), ("c", "dc"))
    ]
    assert answers == ["old a", "new b", "new c"]
    assert (resumed.counts.replayed, resumed.counts.live) == (1, 2)


def three_steps(journal: Journal, kind: str = "tool") -> None:
    """A request, a call and a request; and a call that never ended, which began beside the first."""
    run = make_run(journal)
    run.run(run.name("model", "d1", "the first request", site="a"), lambda: "one")
    run._starts(run.name("tool", "d2", "tool cut()", call_id="cut"))
    run.run(run.name(kind, "d3", "tool pay()", call_id="pay"), lambda: b"paid")
    run.run(run.name("model", "d4", "the last request", site="b"), lambda: "two")
    run.ended()


def does_not_fit(run: DurableRun, key: str) -> None:
    with pytest.raises(Divergence, match="a value would have it twice"):
        run._conflict("a value would have it twice", run.recorded[key].seq)


@pytest.mark.parametrize("says", [{"go_back": True}, {"confirm": lambda question: True}])
def test_a_run_goes_back_to_before_what_does_not_fit(
    journal: Journal, capsys: pytest.CaptureFixture[str], says: dict[str, Any]
) -> None:
    three_steps(journal)
    run = make_run(journal, divergence="lenient", **says)
    does_not_fit(run, "tool:s:pay")
    assert run.goes_back()
    said = capsys.readouterr().err
    assert "before that does again: tool pay(); 1 model request" in said, said
    # A call that was cut stays: nobody knows what it did.
    assert {key: unit.status for key, unit in journal.units("r").items()} == {
        "model:a#0": "done",
        "tool:s:cut": "started",
    }


@pytest.mark.parametrize("divergence", ["strict", "lenient"])
@pytest.mark.parametrize("says", [{}, {"confirm": lambda question: False}])
def test_a_run_that_nobody_lets_repeat_a_call_stops(
    journal: Journal, says: dict[str, Any], divergence: Any
) -> None:
    three_steps(journal)
    run = make_run(journal, divergence=divergence, **says)
    does_not_fit(run, "tool:s:pay")
    assert not run.goes_back()
    assert "had finished since: tool pay(); 1 model request. Look at" in str(run.stopped)
    assert "--go-back" in str(run.stopped)
    assert len(journal.units("r")) == 4


def test_what_does_no_harm_runs_again_without_a_question(journal: Journal) -> None:
    run = make_run(journal)
    run.run(run.name("model", "d1", "a request", site="a"), lambda: "one")
    reads = run.name("tool", "d2", "tool look()", call_id="look", risk="read_only")
    run.run(reads, lambda: b"seen")
    run.ended()
    resumed = make_run(journal, confirm=lambda question: pytest.fail(question))
    does_not_fit(resumed, "model:a#0")
    assert resumed.goes_back()
    assert journal.units("r") == {}


def test_a_call_that_runs_again_is_approved_again(journal: Journal) -> None:
    """Its approval came before what does not fit."""
    run = make_run(journal)
    call = run.name("tool", "d1", "tool pay()", call_id="pay")
    asked = run.name("approval", "d1", "approval of tool pay()", site="s:pay", about=call.key)
    run.run(asked, lambda: b"yes")
    run.run(run.name("python", "d2", "a line", site="b"), lambda: b"")
    run.run(call, lambda: b"paid")
    assert list(journal.units("r")) == ["approval:s:pay#0", "python:b#0", "tool:s:pay"]
    resumed = make_run(journal, go_back=True)
    does_not_fit(resumed, "python:b#0")
    assert resumed.goes_back()
    assert journal.units("r") == {}


def test_a_run_does_not_go_back_where_that_would_not_help(
    journal: Journal, monkeypatch: pytest.MonkeyPatch
) -> None:
    three_steps(journal)
    # A line that never ends would do its work beside its next run.
    monkeypatch.setattr(engine, "LAST_LINES", 0.01)
    run = make_run(journal, go_back=True)
    run._starts(run.name("tool", "d2", "tool cut()", call_id="cut"))
    does_not_fit(run, "tool:s:pay")
    assert not run.goes_back()
    # What this attempt recorded is in nothing's way.
    run = make_run(journal, go_back=True)
    run.run(run.name("model", "d9", "a request", site="z"), lambda: "new")
    does_not_fit(run, "model:z#0")
    assert not run.goes_back()
    assert len(journal.units("r")) == 5


def test_a_run_does_not_go_back_past_a_harness_turn(journal: Journal) -> None:
    """The harness keeps what its turn did, whatever the records say."""
    run = make_run(journal)
    run.run(run.name("model", "d1", "a request"), lambda: "one")
    run.run(run.name("turn", "d2", "a turn", effectful=True), lambda: b"over")
    run.ended()
    resumed = make_run(journal, divergence="lenient")
    does_not_fit(resumed, "model:s#0")
    assert "No run goes back past a harness's turn" in str(resumed.stopped)
    assert not resumed.goes_back()
    assert [unit.status for unit in journal.units("r").values()] == ["done", "done"]


def test_what_a_lenient_run_did_not_come_to_again_is_no_part_of_the_run(journal: Journal) -> None:
    """It was cut after the changed unit. The next attempt does not find the old answer of the
    one that follows."""

    def ask(run: DurableRun, site: str, digest: str, answer: str) -> str:
        unit = run.name("model", digest, f"request {site}", site=site)
        return run.run(unit, lambda: answer)

    first = make_run(journal)
    assert [ask(first, site, "d", f"old {site}") for site in "abc"] == ["old a", "old b", "old c"]
    cut = make_run(journal, divergence="lenient")
    assert [ask(cut, "a", "d", "?"), ask(cut, "b", "changed", "new b")] == ["old a", "new b"]
    assert list(journal.units("r")) == ["model:a#0", "model:b#0"]
    last = make_run(journal)
    assert [ask(last, "a", "d", "?"), ask(last, "b", "changed", "?")] == ["old a", "new b"]
    assert ask(last, "c", "d", "new c") == "new c"


def test_a_strict_divergence_stops_every_later_unit(journal: Journal) -> None:
    first = make_run(journal)
    first.run(first.name("model", "d1", "request a", site="a"), lambda: "a")
    first.run(first.name("model", "d2", "request b", site="b"), lambda: "b")
    resumed = make_run(journal)
    with pytest.raises(Divergence):
        resumed.run(resumed.name("model", "changed", "request a", site="a"), lambda: "x")
    # b's record matches, but the run has stopped: it neither replays nor runs.
    with pytest.raises(Divergence, match="request a"):
        resumed.run(resumed.name("model", "d2", "request b", site="b"), lambda: "x")


def test_a_unit_the_run_stopped_in_is_not_recorded_however_its_code_goes_on(
    journal: Journal,
) -> None:
    """The program's Python can catch the error that stops the run, and go on: what it returns or
    raises then is made of that error, and a later start would replay it. A unit that ran beside
    did its work, and is recorded."""
    run = make_run(journal)

    def swallows() -> str:
        with contextlib.suppress(DurableError):
            raise run.stop(DurableError("cannot be recorded"))
        return "unknown"

    def wraps() -> str:
        with pytest.raises(DurableError, match="cannot be recorded"):
            Context().run(run.run, line, swallows)  # in another thread, say
        inner = run.name("model", "d", "a request")
        try:
            return run.run(inner, lambda: "never asked")
        except DurableError as error:
            raise ValueError("no answer") from error

    def beside() -> str:
        with pytest.raises(DurableError, match="cannot be recorded"):
            Context().run(run.run, outer, wraps)
        return "its work"

    line, outer, other = (run.name("python", "d", site, site=site) for site in ("a", "b", "c"))
    assert run.run(other, beside) == "its work"
    assert list(journal.units("r")) == [other.key]


def test_an_error_as_a_unit_is_done_again_stops_the_run(journal: Journal) -> None:
    """A ``LookupError`` of a tool's code is for its model to read. One of what gives the program
    its values back (a class's own code, say) would pass for that."""
    first = make_run(journal)
    first.run(first.name("python", "d", "Python at line 1"), lambda: "value")
    resumed = make_run(journal)
    line = resumed.name("python", "d", "Python at line 1")
    line.again = lambda: {}["gone"]
    with pytest.raises(DurableError, match="done again from its record: KeyError") as stopped:
        resumed.run(line, lambda: "other")
    assert resumed.stopped is stopped.value and type(stopped.value.__cause__) is KeyError


def test_a_line_waits_until_its_record_is_there(
    journal: Journal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What ended does not run again, however soon the process dies after it."""
    run = make_run(journal)
    left: list[int] = []
    _write = journal._commit

    def slow(db: Any, batch: Any) -> None:
        time.sleep(0.02)
        _write(db, batch)

    monkeypatch.setattr(journal, "_commit", slow)
    for number in range(3):
        line = run.name(
            "python", "d", f"line {number}", site=str(number), effectful=True, light=True
        )
        run.run(line, lambda: b"value")
        left.append(journal._queue.qsize())
        assert run.recorded[line.key] in journal.units("r").values()
    assert left == [0, 0, 0]


@pytest.mark.parametrize(
    ("kind", "light", "policy", "flushed"),
    [
        ("python", True, "rerun", [False, False]),
        ("python", True, "ask", [True, False]),
        ("tool", False, "rerun", [True, True]),
    ],
)
def test_what_a_power_cut_must_not_take_is_flushed(
    journal: Journal,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    light: bool,
    policy: Any,
    flushed: list[bool],
) -> None:
    run = make_run(journal, interrupted_tools=policy, confirm=lambda question: True)
    asked: list[bool] = []
    put_unit = journal.put_unit

    def put(*args: Any, flush: bool) -> Future[None]:
        asked.append(flush)
        return put_unit(*args, flush=flush)

    monkeypatch.setattr(journal, "put_unit", put)
    run.run(run.name(kind, "d", "it", site="s", effectful=True, light=light), lambda: b"value")
    assert asked == flushed


def test_a_python_start_is_on_disk_before_it_runs_under_ask(journal: Journal) -> None:
    run = make_run(journal, interrupted_tools="ask", confirm=lambda question: True)
    seen: list[str] = []

    def body() -> bytes:
        seen.append(journal.units("r")["python:p#0"].status)
        return b"value"

    run.run(
        run.name("python", "dp", "Python at line 1", site="p", effectful=True, light=True), body
    )
    assert seen == ["started"]


def cannot_write(journal: Journal, monkeypatch: pytest.MonkeyPatch, nth: int = 1) -> None:
    """The journal's ``nth`` record from here on does not reach the disk; the others do."""
    written = itertools.count(1)

    def put_unit(*args: Any, **how: Any) -> Future[None]:
        if next(written) != nth:
            return Journal.put_unit(journal, *args, **how)
        lost: Future[None] = Future()
        lost.set_exception(OSError("disk full"))
        return lost

    monkeypatch.setattr(journal, "put_unit", put_unit)


@pytest.mark.parametrize("nth", [1, 2])
def test_a_record_that_failed_stops_the_run(
    journal: Journal, monkeypatch: pytest.MonkeyPatch, nth: int
) -> None:
    """The record of its start (the first one) or of its end."""
    run = make_run(journal)
    cannot_write(journal, monkeypatch, nth)
    line = run.name("python", "dp", "Python", site="p", effectful=True, light=True)
    with pytest.raises(DurableError, match="disk full"):
        run.run(line, lambda: b"v")
    with pytest.raises(DurableError, match="disk full"):
        run.run(run.name("model", "dm", "a request", site="m"), lambda: "answer")
    with pytest.raises(DurableError, match="disk full"):
        run.ended()


def test_a_record_that_failed_stops_the_run_though_the_program_goes_on(
    journal: Journal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The disk was full for a moment: the error of the request reached the program's ``try``, and
    the line around it was recorded with what that made of it."""
    run = make_run(journal)
    cannot_write(journal, monkeypatch)
    inner, line = run.name("model", "dm", "a request", site="m"), run.name("python", "dp", "Python")

    def swallows() -> str:
        with contextlib.suppress(Exception):
            return run.run(inner, lambda: "answer")
        return "unknown"

    with pytest.raises(DurableError, match="disk full"):
        run.run(line, swallows)
    assert journal.units("r") == {}
    with pytest.raises(DurableError, match="disk full"):
        run.ended()


def test_a_call_cancelled_while_it_is_recorded_is_recorded(journal: Journal) -> None:
    """The call did its work, and what later records hold of the preludes' values has it. Its
    record was dropped when the task that waited for it was cancelled, so a resume did it again."""
    run = make_run(journal)
    unit = run.name("tool", "d", "t()", call_id="c")
    busy, free = threading.Event(), threading.Event()

    async def call() -> str:
        journal.submit(lambda db: (busy.set(), free.wait(10)))
        await asyncio.to_thread(busy.wait, 10)  # the journal is busy when the call ends
        return "done"

    async def cancelled() -> None:
        task = asyncio.create_task(run.arun(unit, call))
        while (record := run.recorded.get(unit.key)) is None or record.status != "done":
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        free.set()

    asyncio.run(cancelled())
    assert journal.units("r")[unit.key].status == "done"


def test_a_unit_inside_another_is_named_under_it(journal: Journal) -> None:
    run = make_run(journal)
    inner: list[str] = []

    def tool() -> bytes:
        inner.append(
            run.name("python", "dp", "Python at line 3", site="p", effectful=True, light=True).key
        )
        return b"done"

    run.run(run.name("tool", "dt", "tool t()", call_id="c1", site="s", reentrant=True), tool)
    assert inner == ["python:tool:s:c1>>p#0"]


def test_a_finished_tool_with_units_inside_runs_again_and_they_replay(journal: Journal) -> None:
    first = make_run(journal)

    def tool() -> bytes:
        inner = first.name("python", "dp", "Python at line 3", site="p", effectful=True, light=True)
        first.run(inner, lambda: b"inner")
        return b"done"

    first.run(first.name("tool", "dt", "tool t()", call_id="c1", site="s", reentrant=True), tool)
    first.ended()
    resumed = make_run(journal)
    ran: list[bytes] = []

    def again() -> bytes:
        inner = resumed.name(
            "python", "dp", "Python at line 3", site="p", effectful=True, light=True
        )
        ran.append(resumed.run(inner, lambda: b"live"))
        return b"done"

    assert (
        resumed.run(
            resumed.name("tool", "dt", "tool t()", call_id="c1", site="s", reentrant=True), again
        )
        == b"done"
    )
    assert ran == [b"inner"]  # the tool ran again; the Python inside it replayed
    assert resumed.counts.replayed == 2 and resumed.counts.live == 0


def test_kedi_inside_a_tool_that_is_not_a_procedure_stops_the_first_attempt(
    journal: Journal,
) -> None:
    from kedi_durable.engine import DurableError

    run = make_run(journal)

    def tool() -> bytes:
        run.name("python", "dp", "Python at line 3", site="p", effectful=True, light=True)
        return b"done"  # pragma: no cover - refused before

    with pytest.raises(DurableError, match="is not a Kedi procedure"):
        run.run(run.name("tool", "dt", "tool t()", call_id="c1", site="s"), tool)


def test_a_replayed_tool_call_charges_the_attempts_it_made(tmp_path: Path) -> None:
    """A tool call that made two attempts (a body retry) records them; its replay charges two
    against the run's `tool_attempt_limit`, as running it did."""
    from types import SimpleNamespace

    from kedi.errors import KediTraceFrame
    from kedi.run_budget import RunBudget, RunBudgetExceeded, admit_run_operation, run_budget_scope

    from kedi_durable.hooks import DurableHook

    call = SimpleNamespace(
        mode="agent",
        name="lookup",
        adapter="pydantic",
        args={"city": "Ankara"},
        frames=(KediTraceFrame(kind="template", label="raw invoke w"),),
        call_id="c1",
        risk="read_only",
        procedure=False,
        fn=None,
    )

    def twice() -> str:
        admit_run_operation("tool_attempt")
        admit_run_operation("tool_attempt")
        return "sunny"

    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        _, recorded = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        first = DurableRun(journal, "r", recorded, lambda: "site")
        with run_budget_scope(RunBudget(tool_attempt_limit=5)) as ledger:
            assert DurableHook(lambda: first).tool_call_sync(call, twice) == "sunny"
            assert ledger.spent("tool_attempt") == 2
        _, recorded = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        again = DurableRun(journal, "r", recorded, lambda: "site")
        with run_budget_scope(RunBudget(tool_attempt_limit=5)) as ledger:
            assert DurableHook(lambda: again).tool_call_sync(call, lambda: "not run") == "sunny"
            assert ledger.spent("tool_attempt") == 2
        _, recorded = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        tight = DurableRun(journal, "r", recorded, lambda: "site")
        with run_budget_scope(RunBudget(tool_attempt_limit=1)), pytest.raises(RunBudgetExceeded):
            DurableHook(lambda: tight).tool_call_sync(call, lambda: "not run")


def test_a_turn_a_harness_cannot_record_whole_is_refused(tmp_path: Path) -> None:
    """A Codex turn with code mode keeps its submissions outside its answer: refused."""
    from types import SimpleNamespace

    from kedi.errors import KediTraceFrame

    from kedi_durable.hooks import DurableHook

    turn = SimpleNamespace(
        frames=(KediTraceFrame(kind="template", label="raw invoke w"),),
        adapter="codex",
        subject={},
        unrecorded="code mode",
    )

    async def never() -> None:
        raise AssertionError("the turn ran")

    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        _, recorded = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        run = DurableRun(journal, "r", recorded, lambda: "site")
        with pytest.raises(DurableError, match="codex turn with code mode is not durable yet"):
            asyncio.run(DurableHook(lambda: run).harness_turn(turn, never))


def test_started_before_tells_a_started_unfinished_unit_as_it_is_now(tmp_path: Path) -> None:
    """What a harness turn is told on resume: a started record of this unit, with this digest,
    that never finished. A finished record, or one for another request, is not that."""
    with Journal(tmp_path / "j.sqlite", fullfsync=False) as journal:
        _, recorded = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        first = DurableRun(journal, "r", recorded, lambda: "site")
        started = first.name("turn", "digest-a", "codex turn", site="s1", effectful=True)
        done = first.name("turn", "digest-b", "codex turn", site="s2", effectful=True)
        assert not first.started_before(started)
        first.run(done, lambda: b"answer")
        with pytest.raises(KeyboardInterrupt):
            first.run(started, lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
        _, recorded = journal.claim_run("r", program="p", files="{}", identity="{}", policy="rerun")
        again = DurableRun(journal, "r", recorded, lambda: "site")
        assert (
            again.started_before(
                again.name("turn", "digest-b", "codex turn", site="s2", effectful=True)
            )
            is False
        )
        assert again.started_before(
            again.name("turn", "digest-a", "codex turn", site="s1", effectful=True)
        )
        changed = DurableRun(journal, "r", recorded, lambda: "site")
        assert not changed.started_before(
            changed.name("turn", "digest-other", "codex turn", site="s1", effectful=True)
        )
