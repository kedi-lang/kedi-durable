"""The states of a prelude's values, unit by unit: orders of events that a program would have to be
lucky to meet, and what each of them must stop."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from kedi_durable import codec
from kedi_durable.errors import Divergence
from kedi_durable.known import Answer
from kedi_durable.prelude import Preludes
from kedi_durable.store import RecordedUnit

PRELUDE = """
import itertools, sys, types
LOG = []
NUMBERS = itertools.count()  # it cannot get another state in place
HOLDS = {"numbers": NUMBERS}
def add(x):
    LOG.append(x)
def start(x):
    global LOG
    LOG = [x]
def count(x):
    next(NUMBERS)
def nothing(x):
    pass
box = types.SimpleNamespace(log=LOG)
def hidden(x):
    sys.modules["box"].log.append(x)
sys.modules["box"] = box
"""
"""``hidden`` changes LOG by a way that no name in its code shows."""


class Attempt:
    """One attempt of a run over ``journal``: units that a test begins, ends and replays."""

    def __init__(self, journal: dict[str, RecordedUnit], *, lenient: bool = False) -> None:
        self.journal = journal
        self.space: dict[str, Any] = {}
        exec(PRELUDE, self.space)
        self.lenient = lenient
        self.warnings: list[str] = []
        self.preludes = Preludes(journal, asked_again=lambda _: False, conflict=self._conflict)
        self.runtime = SimpleNamespace(
            module_name="main",
            _prelude_env=self.space,
            _import_env={},
            _module_runtimes={},
            _type_env_stack=[],
        )
        self.preludes.started(self.runtime)
        self.seq = max((unit.seq for unit in journal.values()), default=0)

    def _conflict(self, message: str) -> None:
        if not self.lenient:
            raise Divergence(message)
        self.warnings.append(message)

    def begins(self, key: str, code: str) -> None:
        self.preludes.begins(key, self.space[code])

    def answer(self, value: Any) -> Answer | None:
        return None if value is None else Answer(value, self.runtime, "an answer")

    def ends(self, key: str, *, status: str = "done", answer: Any = None) -> None:
        unit = SimpleNamespace(key=key, kind="tool", label=key, windows=[])
        self.seq += 1
        left, said, _ = self.preludes.leaves(
            unit, self.answer(answer), record=self.seq, done=status == "done"
        )
        self.journal[key] = RecordedUnit("tool", status, "d", said, key, self.seq, left)
        self.preludes.recorded(key, self.seq)

    @contextmanager
    def unit(self, key: str, code: str, x: Any) -> Iterator[None]:
        """A unit that calls ``code``; what the test does in the block happens before it ends."""
        self.begins(key, code)
        self.space[code](x)
        yield
        self.ends(key)

    def runs(self, key: str, code: str, x: Any) -> None:
        with self.unit(key, code, x):
            pass

    def replays(self, *keys: str) -> None:
        for key in keys:
            self.preludes.restore(key)

    @property
    def log(self) -> list[Any]:
        return self.space["LOG"]


@pytest.fixture
def journal() -> dict[str, RecordedUnit]:
    return {}


@pytest.mark.parametrize("order", ["abc", "cba", "bca"])
def test_units_replay_in_any_order(journal: dict[str, RecordedUnit], order: str) -> None:
    first = Attempt(journal)
    for key in "abc":
        first.runs(key, "add", key)
    again = Attempt(journal)
    again.replays(*order)
    assert again.log == ["a", "b", "c"]
    again.runs("d", "add", "d")
    assert again.log == ["a", "b", "c", "d"]


def test_code_that_runs_on_every_attempt_changes_a_value(journal: dict[str, RecordedUnit]) -> None:
    """A default's expression is no unit: the record of the next unit holds what it did, and a
    resume does it again before that one replays."""
    first = Attempt(journal)
    first.space["add"]("default")
    first.runs("a", "add", "a")
    again = Attempt(journal)
    again.space["add"]("default")
    again.replays("a")
    assert again.log == ["default", "a"]


def test_a_unit_finds_the_work_of_those_that_ended_beside_it(
    journal: dict[str, RecordedUnit],
) -> None:
    """``b`` was cut, after ``a`` had ended, and runs again before ``a`` replays."""
    first = Attempt(journal)
    with first.unit("b", "nothing", ""):
        first.runs("a", "add", "a")
    del journal["b"]
    again = Attempt(journal)
    with again.unit("b", "add", "b"):
        again.replays("a")
    assert again.log == ["a", "b"]


def test_a_change_that_no_code_shows_beside_one_that_is_not_back_yet(
    journal: dict[str, RecordedUnit],
) -> None:
    Attempt(journal).runs("a", "add", "a")
    again = Attempt(journal)
    again.begins("b", "hidden")
    again.space["hidden"]("b")
    with pytest.raises(Divergence, match="what a did to it .* is not back yet"):
        again.ends("b")
    lenient = Attempt(dict(journal), lenient=True)
    lenient.runs("b", "hidden", "b")
    lenient.replays("a")
    assert lenient.log == ["b"] and len(lenient.warnings) == 2, lenient.warnings


def test_a_replay_does_not_undo_what_a_unit_is_doing(journal: dict[str, RecordedUnit]) -> None:
    """``b`` had failed before ``a`` began. A resume runs it again, and ``a``, which another
    request made, replays while it runs."""
    first = Attempt(journal)
    first.begins("b", "add")
    first.space["add"]("b")
    first.ends("b", status="failed")
    first.runs("a", "add", "a")
    assert first.log == ["b", "a"]
    again = Attempt(journal)
    again.begins("b", "add")
    again.space["add"]("b")
    with pytest.raises(Divergence, match="b is changing it now: that change would be lost"):
        again.replays("a")
    in_turn = Attempt(journal)
    in_turn.begins("b", "add")
    in_turn.space["add"]("b")
    in_turn.ends("b")
    in_turn.replays("a")
    assert in_turn.log == ["b", "a"]


def failed_before_another(journal: dict[str, RecordedUnit]) -> None:
    """``b`` put a list into the log and failed, and ``a``'s record holds that."""
    first = Attempt(journal)
    first.begins("b", "add")
    first.space["add"](["b"])
    first.ends("b", status="failed")
    first.runs("a", "add", "a")


@pytest.mark.parametrize("again", [[["b"], "more"], [["c"]], []])
def test_a_failed_unit_that_does_something_else_is_not_undone(
    journal: dict[str, RecordedUnit], again: list[Any]
) -> None:
    """The state ``a`` left, which comes after it, holds what it did the first time."""
    failed_before_another(journal)
    now = Attempt(journal)
    now.begins("b", "add")
    for item in again:
        now.space["add"](item)
    with pytest.raises(Divergence, match="b changed .* what a did to it .* is not back yet"):
        now.ends("b")


def test_a_failed_unit_that_does_the_same_again(journal: dict[str, RecordedUnit]) -> None:
    failed_before_another(journal)
    for ended in ("failed", "done"):  # once more, then without the error
        now = Attempt(journal)
        now.begins("b", "add")
        now.space["add"](["b"])
        now.ends("b", status=ended)
        now.replays("a")
        assert now.log == [["b"], "a"]
    after = Attempt(journal)
    after.replays("b", "a")
    assert after.log == [["b"], "a"]


def test_what_a_failed_unit_made_again_and_a_binding_holds(
    journal: dict[str, RecordedUnit],
) -> None:
    """``a``'s state has the list that ``b`` made the first time: a change of the one that the
    binding holds would not show there."""
    failed_before_another(journal)
    now = Attempt(journal)
    now.begins("b", "add")
    row = ["b"]
    now.space["add"](row)
    now.ends("b", answer=row)
    apart = "b ran again, and what it put into the prelude's 'LOG' is held by something else too"
    with pytest.raises(Divergence, match=apart):
        now.replays("a")
    after = Attempt(journal)
    after.replays("b")
    answer = codec.loads(journal["b"].payload, after.runtime, after.preludes.find)
    assert answer == row and answer is after.log[0]
    with pytest.raises(Divergence, match=apart):
        after.replays("a")


def test_a_recorded_value_finds_the_object_it_held(journal: dict[str, RecordedUnit]) -> None:
    """An answer recorded after ``a`` holds the list ``a`` made, which ``b`` replaced since."""
    first = Attempt(journal)
    first.runs("a", "start", "a")
    mine = codec.dumps([first.log], first.runtime, what="an answer", own=first.preludes.own())
    first.runs("b", "start", "b")
    again = Attempt(journal)
    again.begins("c", "add")  # beside both, so it gets the last state first
    assert again.log == ["b"]
    assert codec.loads(mine, again.runtime, again.preludes.find) == [["a"]]
    lost = Attempt({})
    with pytest.raises(Divergence, match="holds an object of a unit that is not in the run's rec"):
        codec.loads(mine, lost.runtime, lost.preludes.find)


def test_an_object_that_cannot_change_in_place_and_that_another_value_holds(
    journal: dict[str, RecordedUnit],
) -> None:
    Attempt(journal).runs("a", "count", 1)
    again = Attempt(journal)
    with pytest.raises(Divergence, match=r"in place \(count\), and something else holds it"):
        again.replays("a")


def test_a_lenient_run_goes_on_from_the_units_before_the_one_that_differs(
    journal: dict[str, RecordedUnit],
) -> None:
    first = Attempt(journal)
    for key in "abc":
        first.runs(key, "add", key)
    again = Attempt(journal, lenient=True)
    again.replays("a")
    again.preludes.void_from(journal["b"].seq)
    again.runs("b", "add", "B")
    assert again.log == ["a", "B"] and not again.warnings
