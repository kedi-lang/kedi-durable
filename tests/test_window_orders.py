"""Lines and windows in random orders, judged by who really made each change to the values."""

from __future__ import annotations

import random
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from math import inf
from typing import Any

import pytest

from kedi_durable import contents
from kedi_durable.window import Window
from kedi_durable.writes import Writes


def reached(values: list[Any]) -> dict[int, Any]:
    found, todo = {}, [*values]
    while todo:
        value = todo.pop()
        if id(value) not in found:
            found[id(value)] = value
            todo += value if isinstance(value, list) else []
    return found


@dataclass(eq=False)
class Line:
    values: list[Any]
    inside: tuple[Window, ...]
    began: int
    ended: float = inf
    had: set[int] = field(default_factory=set)
    context: AbstractContextManager[None] | None = None

    def found(self) -> dict[int, contents.Look]:
        return {id(value): contents.look(value, None) for value in self.values}

    left = found

    def has(self) -> set[int]:
        return self.had | (reached(self.values).keys() if self.ended == inf else set())


class Order:
    """``tools``: the windows' own code changes values too, and lines run in it."""

    def __init__(self, seed: int, tools: bool) -> None:
        self.pick = random.Random(seed)
        self.tools = tools
        self.writes = Writes()
        rows: list[Any] = [{"n": 0}, {"n": 1}]
        self.scope = {"rows": rows, "other": [rows[0]]}
        self.windows: list[tuple[Window, int]] = []
        self.lines: list[Line] = []
        self.all_lines: list[Line] = []
        self.made: list[tuple[int, Any, Line | None]] = []  # when, of what, and by which line
        self.told: list[tuple[list[str], list[Any]]] = []  # what each window said, and lost
        steps = ["begin", "end", "open", "close", "line"] + ["tool"] * tools
        weights = [4, 4, 2, 1.5, 6] + [1] * tools
        for self.now in range(self.pick.randint(8, 26)):
            getattr(self, self.pick.choices(steps, weights)[0])()
        while self.windows:
            self.close()

    def values(self) -> list[Any]:
        return [*reached([*self.scope.values()]).values()]

    def begin(self) -> None:
        if len(self.lines) < 3:
            values = self.values()
            inside = (self.pick.choice(self.windows)[0],) if self.windows else ()
            line = Line(
                self.pick.sample(values, self.pick.choice([1, 1, 2])),
                inside if self.tools and self.pick.random() < 0.15 else (),
                self.now,
            )
            line.had = {*reached(line.values)}
            line.context = self.writes.line(line.inside, line)
            line.context.__enter__()
            self.lines.append(line)
            self.all_lines.append(line)

    def end(self) -> None:
        if self.lines:
            line = self.lines.pop(self.pick.randrange(len(self.lines)))
            line.had |= reached(line.values).keys()
            line.context.__exit__(None, None, None)
            line.ended = self.now

    def open(self) -> None:
        if len(self.windows) < 3:
            self.windows.append((Window(self.writes, [(None, self.scope)]), self.now))

    def close(self) -> None:
        if not self.windows:
            return
        window, opened = self.windows.pop(self.pick.randrange(len(self.windows)))
        here = reached([*self.scope.values()])
        lost = [
            value
            for at, value, by in self.made
            if at > opened and id(value) in here and (by is None or window in by.inside)
            if not any(
                line.began < at < line.ended
                and window not in line.inside
                and id(value) in line.has()
                for line in self.all_lines
            )
        ]
        self.told.append((window.changed(), lost))
        window.close()

    def line(self) -> None:
        if self.lines:
            line = self.pick.choice(self.lines)
            self._change(self.pick.choice(line.values), reached(line.values), line)

    def tool(self) -> None:
        self._change(self.pick.choice(self.values()), reached([*self.scope.values()]), None)

    def _change(self, value: Any, given: dict[int, Any], by: Line | None) -> None:
        if isinstance(value, dict):
            value["n"] = 100 + self.now
        elif len(value) > 1 and self.pick.random() < 0.3:
            value.pop(self.pick.randrange(len(value)))
        else:
            rows = [each for each in given.values() if isinstance(each, dict)]
            value.append(self.pick.choice([{"n": 100 + self.now}, *rows[:1]]))
        self.made.append((self.now, value, by))


@pytest.mark.parametrize("first", range(0, 4000, 1000))
def test_a_window_whose_code_changes_nothing_says_nothing(first: int) -> None:
    for seed in range(first, first + 1000):
        assert [said for said, _ in Order(seed, tools=False).told if said] == [], seed


@pytest.mark.parametrize("first", range(0, 4000, 1000))
def test_a_window_tells_of_a_change_that_no_lines_record_has(first: int) -> None:
    """(A list can be as it was again, where the tool took back what it had done itself.)"""
    for seed in range(first, first + 1000):
        for said, lost in Order(seed, tools=True).told:
            assert said or not [value for value in lost if isinstance(value, dict)], seed
