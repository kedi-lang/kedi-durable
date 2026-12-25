"""Units that replay do so in the order that the journal has them, whatever flow they are in."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from kedi_durable import order as module
from kedi_durable.order import Order
from kedi_durable.store import RecordedUnit


def recorded(*units: str, **status: str) -> dict[str, RecordedUnit]:
    """The units in the order they ended in. ``status``: of those that did not finish, by the last
    letter of their keys."""
    return {
        key: RecordedUnit(key.partition(":")[0], status.get(key[-1], "done"), "", None, key, seq)
        for seq, key in enumerate(units, 1)
    }


def journal(*records: str) -> dict[str, RecordedUnit]:
    """The units by their records, in the order of these: of a start (``+python:a``) and an end."""
    units: dict[str, RecordedUnit] = {}
    for seq, record in enumerate(records, 1):
        key = record.removeprefix("+")
        status, began = ("started", seq) if key != record else ("done", None)
        if key in units:
            began = units.pop(key).began
        units[key] = RecordedUnit(key.partition(":")[0], status, "", None, key, seq, began=began)
    return units


def order_of(units: dict[str, RecordedUnit], edited: int = 0) -> Order:
    ended = {key: unit.seq for key, unit in units.items() if unit.status != "started"}
    return Order(units, ended.get, edited)


def unit(key: str, *, procedure: bool = False, about: str | None = None) -> Any:
    kind = key.partition(":")[0]
    return SimpleNamespace(
        key=key, kind=kind, label=f"unit {key}", reentrant=procedure, about=about
    )


class Flow:
    """A thread that comes to a unit."""

    def __init__(self, order: Order, key: str, *, starts: bool = False, **told: Any) -> None:
        come = order.begins if starts else order.comes
        self._thread = threading.Thread(target=come, args=(unit(key, **told),), daemon=True)
        self._thread.start()

    def came(self) -> bool:
        self._thread.join(0.05)
        return not self._thread.is_alive()


def test_a_unit_that_ended_waits_for_the_lines_that_ended_before_it() -> None:
    order = order_of(recorded("python:a", "python:b", "tool:c"))
    third, second = Flow(order, "tool:c"), Flow(order, "python:b")
    assert not third.came() and not second.came()
    assert not order.comes(unit("python:a"))  # it had not to wait
    assert not second.came()
    order.ended("python:a")
    assert second.came() and not third.came()
    order.ended("python:b")
    assert third.came()


def test_one_that_never_ended_waits_for_all_lines_that_did() -> None:
    order = order_of(recorded("python:a", "python:x", "python:b", x="started"))
    cut, new = Flow(order, "python:x"), Flow(order, "python:new")
    order.ended("python:a")
    assert not cut.came() and not new.came()
    order.ended("python:b")
    assert cut.came() and new.came()


def test_one_that_failed_has_its_old_place() -> None:
    order = order_of(recorded("python:a", "python:f", "python:b", f="failed"))
    order.ended("python:a")
    assert not order.comes(unit("python:f"))
    later = Flow(order, "python:b")
    assert not later.came()  # its record holds what the one that failed did
    order.ended("python:f")
    assert later.came()


def test_a_line_that_others_ended_beside_comes_to_its_start_first() -> None:
    order = order_of(journal("python:z", "+python:a", "+tool:b", "tool:b", "python:c", "python:a"))
    start, beside = Flow(order, "python:a", starts=True), Flow(order, "tool:b")
    assert not start.came() and not beside.came()
    order.ended("python:z")
    assert start.came() and not beside.came()  # its record can hold what the line was given
    order.has_begun("python:a")
    assert beside.came()
    end = Flow(order, "python:a")
    assert not end.came()
    order.ended("python:c")
    assert end.came()


@pytest.mark.parametrize(
    "beside",
    [
        [],
        ["+python:python:a>>b", "python:python:a>>b"],
        ["+tool:python:a>>b", "tool:python:a>>b"],
        ["+model:m", "model:m", "+wait:w", "wait:w"],
    ],
    ids=["alone", "a line inside it", "a tool inside it", "requests"],
)
def test_a_line_that_no_unit_ended_beside_comes_once(beside: list[str]) -> None:
    order = order_of(journal("+python:a", *beside, "python:a", "python:c"))
    assert not order.begins(unit("python:a")) and not order.comes(unit("python:a"))


def test_a_line_with_an_old_place_has_no_start_there() -> None:
    """It ended first, and ran again after the others, when its flow was cut and started again."""
    units = journal("python:a", "python:b", "+python:a", "python:c", "python:a")
    units["python:a"] = replace(units["python:a"], began=3)
    order = Order(units, {**{key: unit.seq for key, unit in units.items()}, "python:a": 1}.get)
    assert not order.begins(unit("python:a")) and not order.comes(unit("python:a"))


def test_two_lines_that_overlap_come_to_their_starts_in_turn() -> None:
    order = order_of(journal("+python:a", "+python:b", "tool:c", "python:a", "python:b"))
    second = Flow(order, "python:b", starts=True)
    assert not second.came() and order.begins(unit("python:a"))
    order.has_begun("python:a")
    assert second.came()
    first = Flow(order, "python:a")
    assert not first.came()  # the other one had begun by then
    order.has_begun("python:b")
    assert first.came()


def test_the_calls_of_a_turn_that_was_cut_wait_for_starts_beside_them() -> None:
    x, y, z = (f"tool:turn:t>>{call}" for call in "xyz")
    a, b, c = f"python:{x}>>a", f"python:{y}>>b", f"python:{z}>>c"
    records = ["+turn:t", f"+{x}", f"+{y}", f"+{a}", f"+{b}", b, y, a, x, f"+{z}", f"+{c}", c]
    order = order_of(journal(*records))
    assert not order.comes(unit(c))
    beside = Flow(order, b)
    assert not beside.came()
    order.begins(unit(a))
    order.has_begun(a)
    assert beside.came()


@pytest.mark.waits_in_vain
def test_a_unit_goes_on_without_a_start_that_stays_away(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(module, "LIMIT", 0.02)
    order = order_of(journal("+python:a", "+tool:b", "tool:b", "python:a"))
    assert order.comes(unit("tool:b"))
    assert "waited for python:a, which came before it" in capsys.readouterr().err
    assert not order.begins(unit("python:a")) and not order.comes(unit("python:a"))


def test_what_replays_from_its_record_alone_holds_nothing_up() -> None:
    units = recorded("model:m", "hook:h", "approval:q#0", "tool:t", "turn:u", "python:a")
    assert not order_of(units).comes(unit("python:a"))


def test_a_request_and_a_harness_turn_wait_for_nothing() -> None:
    order = order_of(recorded("python:a", "model:m", "turn:t"))
    assert not order.comes(unit("model:m")) and not order.comes(unit("turn:t"))


def test_the_lines_of_a_turns_calls_take_turns() -> None:
    """A finished turn makes its calls again, those that ran at the same time so."""
    x, y = (f"tool:turn:t>>{call}" for call in "xy")
    order = order_of(recorded(f"python:{x}>>a", f"python:{y}>>b", f"python:{x}>>c", y, x, "turn:t"))
    assert order.began(x) == order.began("turn:t") == 1 and order.began(y) == 2
    third, second = Flow(order, f"python:{x}>>c"), Flow(order, f"python:{y}>>b")
    assert not third.came() and not second.came()
    assert not order.comes(unit(f"python:{x}>>a"))
    order.ended(f"python:{x}>>a")
    assert second.came() and not third.came()
    order.ended(f"python:{y}>>b")
    assert third.came()


def test_a_turn_that_was_cut_makes_its_calls_in_an_order_of_its_own() -> None:
    """The model answers again: a call waits only for the lines of one that ran beside it."""
    x, y, z = (f"tool:turn:t>>{call}" for call in "xyz")
    units = recorded(
        f"python:{x}>>a", x, f"python:{y}>>b", f"python:{z}>>c", y, z, "turn:t", t="started"
    )
    order = order_of(units)
    assert not order.comes(unit(f"python:{y}>>b"))  # and not for the first call's
    beside = Flow(order, f"python:{z}>>c")
    assert not beside.came()
    order.ended(f"python:{y}>>b")
    assert beside.came()
    after = Flow(order, "python:last")
    assert not after.came()
    order.ended(f"python:{z}>>c")
    order.ended(f"python:{x}>>a")
    assert after.came()


def test_nothing_waits_for_a_line_that_replays_with_another_unit() -> None:
    units = recorded(
        "python:python:line>>b",  # a line of a procedure that the finished line called
        "python:line",
        "python:hook:tool:call>>c>>e",  # what let the finished call run
        "hook:tool:call>>c",
        "python:tool:call>>d",
        "tool:call",
        "python:hook:tool:turn:t>>e>>f>>g",
        "hook:tool:turn:t>>e>>f",
        "tool:turn:t>>e",
        "turn:t",
        "python:last",
    )
    order = order_of(units)
    last = Flow(order, "python:last")
    for key in ("python:line", "python:tool:call>>d"):
        assert not last.came()
        assert not order.comes(unit(key))
        order.ended(key)
    assert last.came()


@pytest.mark.parametrize("status", ["started", "failed", "no record"])
def test_what_ran_inside_a_line_that_runs_again_comes_with_it(status: str) -> None:
    """A line that failed and had changed nothing has no record."""
    units = recorded(
        "python:python:line>>a", "python:python:line>>b", "python:other", "python:line", e=status
    )
    del units["python:line" if status == "no record" else "python:other"]
    # The other flow does not wait for them. The line waits for the other flow, not for them.
    order = order_of(units)
    line = Flow(order, "python:line")
    if status == "no record":
        assert not line.came() and not order.comes(unit("python:other"))
        order.ended("python:other")
    assert line.came()
    second = Flow(order, "python:python:line>>b")
    assert not second.came()
    order.ended("python:python:line>>a")
    assert second.came()


def test_a_call_does_not_wait_for_what_its_own_hook_did() -> None:
    """On Pydantic AI the hooks of a call run inside it. Here a line of the hook ended, the hook
    did not, and the other call of the same answer went on."""
    units = recorded("tool:call", "python:hook:tool:call>>before>>a", "python:b", l="started")
    order = order_of(units)
    call = Flow(order, "tool:call")
    assert not call.came() and not order.comes(unit("python:b"))
    order.ended("python:b")
    assert call.came()
    assert not order.comes(unit("hook:tool:call>>before"))
    assert not order.comes(unit("python:hook:tool:call>>before>>a"))


def test_an_approval_that_was_asked_again_comes_before_its_call() -> None:
    """The call was cut after its first line. The next attempt asked again, went on after that
    line, and was cut too."""
    units = recorded("python:tool:call>>a", "python:b", "approval:call#0", "tool:call", l="started")
    order = order_of(units)
    assert not order.comes(unit("approval:call#0", about="tool:call"))
    order.ended("approval:call#0")
    other = Flow(order, "python:b")
    assert not order.comes(unit("tool:call", procedure=True))
    assert not other.came() and not order.comes(unit("python:tool:call>>a"))
    order.ended("python:tool:call>>a")
    assert other.came()


def test_a_new_unit_inside_one_with_an_old_place_belongs_there() -> None:
    order = order_of(recorded("python:f", "python:later", f="failed"))
    assert not order.comes(unit("python:f"))
    assert not order.comes(unit("python:python:f>>new"))


def test_a_unit_that_ends_takes_what_it_did_not_come_to_with_it() -> None:
    order = order_of(recorded("python:tool:f>>a", "tool:f", "python:b"))
    assert not order.comes(unit("tool:f", procedure=True))
    later = Flow(order, "python:b")
    assert not later.came()
    order.ended("tool:f")
    assert later.came()


@pytest.mark.parametrize("leave", [lambda o: o.drop(["python:a"]), Order.stop])
def test_units_that_are_no_part_of_the_run_any_more_hold_nothing_up(leave: Any) -> None:
    order = order_of(recorded("python:a", "python:b"))
    later = Flow(order, "python:b")
    assert not later.came()
    leave(order)
    assert later.came()


def test_what_ended_before_an_edit_of_the_program_is_not_waited_for() -> None:
    order = order_of(recorded("python:a", "python:b", "python:c", "python:d"), edited=2)
    assert not order.comes(unit("python:b"))  # it may have its old place in the program, or none
    assert not order.comes(unit("python:c"))
    last = Flow(order, "python:d")
    assert not last.came()
    order.ended("python:c")
    assert last.came()


@pytest.mark.waits_in_vain
def test_a_unit_goes_on_without_a_line_that_stays_away(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(module, "LIMIT", 0.02)
    order = order_of(recorded("python:a", "python:b", "python:c", "python:d"))
    last, third, second = (Flow(order, f"python:{key}") for key in "dcb")
    assert second.came() and not third.came() and not last.came()  # one after the other still
    said = capsys.readouterr().err
    assert said.count("waited for python:a, which came before it") == 1, said
    order.ended("python:b")
    assert third.came() and not last.came()
    order.ended("python:c")
    assert last.came()
    assert capsys.readouterr().err == ""
    order.ended("python:d")
    assert not order.comes(unit("python:a"))  # it may still come
    assert order.is_late("python:a") and not order.is_late("python:b")


def test_a_unit_waits_as_long_as_there_is_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """A person can take their time to answer an approval, and the call it is about comes then."""
    monkeypatch.setattr(module, "LIMIT", 0.02)
    order = order_of(recorded("approval:call#0", "python:tool:call>>a", "python:b"))
    assert not order.comes(unit("approval:call#0", about="tool:call"))
    other = Flow(order, "python:b")
    assert not other.came() and not other.came()
    assert not order.comes(unit("tool:call", procedure=True))
    order.ended("approval:call#0")
    assert not other.came()
    assert not order.comes(unit("python:tool:call>>a"))
    order.ended("python:tool:call>>a")
    assert other.came()


@pytest.mark.waits_in_vain
def test_units_around_one_that_waits_are_no_work(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "LIMIT", 0.02)
    order = order_of(recorded("python:a", "python:b"))
    assert not order.comes(unit("turn:t")) and not order.comes(
        unit("tool:turn:t>>x", procedure=True)
    )
    inside, beside = Flow(order, "python:tool:turn:t>>x>>new"), Flow(order, "python:b")
    assert beside.came() and not inside.came()
    order.ended("python:b")
    assert inside.came()


def test_code_on_an_event_loop_does_not_block_it() -> None:
    order = order_of(recorded("python:a", "python:b"))

    async def line() -> None:
        order.comes(unit("python:b"))

    asyncio.run(asyncio.wait_for(line(), 1))


def test_a_coroutine_lets_the_others_run_while_it_waits() -> None:
    order = order_of(recorded("python:a", "python:b", "tool:c"))
    came: list[str] = []

    async def call(key: str) -> None:
        await order.acomes(unit(key))
        came.append(key)
        await asyncio.sleep(0)
        order.ended(key)

    async def calls() -> None:
        cancelled = asyncio.create_task(order.acomes(unit("tool:c")))
        await asyncio.sleep(0)
        cancelled.cancel()
        await asyncio.gather(call("tool:c"), call("python:b"), call("python:a"))

    asyncio.run(asyncio.wait_for(calls(), 1))
    assert came == ["python:a", "python:b", "tool:c"]
