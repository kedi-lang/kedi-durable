"""A map whose bodies were not all done: what is missing runs after what the others recorded."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from starts import SEND, Folder


@pytest.fixture
def folder(tmp_path: Path) -> Callable[..., Folder]:
    def made(body: str, block: str = "") -> Folder:
        source = f"```{SEND}from typing import Any\n{block}\n```\n{body.strip()}\n"
        return Folder(tmp_path / "first", source, {})

    return made


PLAIN = """
[log: list[Any]] = `[]`
[last: str] = none
> loop [i]: `[1, 2, 3, 4, 5]`:
  [x] << hello <i>
> map:
  `log.append(-i)`
  [y] << mail <i> <x>
  `(str(y), send(i), log.append(i))`
  [last] := <y>
[z] << after <last>
= `f"{z} {log}"`
"""
NESTED = """
[log: list[Any]] = `[]`
> loop [i]: `[1, 2, 3]`:
  [x] << hello <i>
> map:
  > loop [j]: `[1, 2, 3]`:
    [y] << mail <`f"{i}{j}"`> <x>
  > map:
    `(str(y), send(f"{i}{j}"), log.append((i, j)))`
  `log.append(i)`
= `log`
"""


def finishes(made: Folder, fails: tuple[str, ...], **options: object) -> None:
    """A request failed. Then the run goes on, wherever it is cut again, and ends the same way."""
    first = made.start(fails=fails, **options)
    assert "ModelHTTPError" in (first.error or ""), first.error
    missing = sorted(prompt for prompt in first.asked if any(f in prompt for f in fails))
    whole = made.copy("whole")
    done = whole.start(**options)
    assert done.error is None, done.error
    assert "going on without it" not in done.stderr
    assert sorted(p for p in done.asked if "after" not in p) == missing
    assert len(done.sent) == len({*done.sent})
    replayed = whole.start(**options)
    assert (replayed.result, replayed.asked, replayed.sent) == (done.result, [], done.sent)
    for steps in range(1, done.records - first.records + 1):
        cut = made.copy(f"cut_{steps}")
        cut.start(dies_at=first.records + steps, **options)
        again = cut.start(**options)
        assert again.error is None, (steps, again.error)
        assert "going on without it" not in again.stderr, steps
        assert sorted(again.sent) == sorted(done.sent), steps
        assert cut.start(**options).result == again.result


@pytest.mark.parametrize("fails", [("mail 1",), ("mail 3",), ("mail 2", "mail 4")], ids=str)
def test_what_is_missing_runs_last(folder: Callable[..., Folder], fails: tuple[str, ...]) -> None:
    """Also what a body does that is no step: it assigns a binding of the program."""
    finishes(folder(PLAIN), fails)


@pytest.mark.parametrize("fails", [("mail 12",), ("mail 11", "mail 23"), ("mail 31",)], ids=str)
def test_a_map_in_a_map(folder: Callable[..., Folder], fails: tuple[str, ...]) -> None:
    finishes(folder(NESTED), fails)


def test_one_thing_at_a_time(folder: Callable[..., Folder]) -> None:
    """``KEDI_PARALLEL=0``: a job runs where it is made."""
    finishes(folder(PLAIN), ("mail 3",), env={"KEDI_PARALLEL": "0"})


@pytest.mark.parametrize("gap", [1, 2, 4])
@pytest.mark.parametrize(
    "reads",
    ["`(str(x), send(i), log.append(i))`", "[last] := <x>\n  `(send(i), log.append(i))`"],
    ids=["in a line", "in no step"],
)
def test_a_tool_of_a_request_waits_for_the_bodies(
    gap: int, reads: str, folder: Callable[..., Folder]
) -> None:
    """A request of the loop failed. It calls a tool now that changes what the bodies did, also the
    one that this request is for: it did something before it came to the answer. (The bodies begin
    once the other tools are done: no one can tell what a line that fails while they are at work on
    the list did to it, and the run would stop.)"""
    block = """
import json, threading
NOTED = threading.Semaphore(0)
def begin(i):
    for _ in range(3 if i == 1 else 0):
        assert NOTED.acquire(timeout=20)
"""
    body = f"""
[log: list[Any]] = `[]`
[last: str] = none
@note(n: int) -> str:
  > tool:
      risk: read_only
  `log.append(n)`
  `NOTED.release()`
  = noted <n>
> approval: allow
> use: note
> loop [i]: `[1, 2, 3, 4]`:
  [x] << item <i> CALL note <`json.dumps({{"n": i * 10}})`>
> map:
  `begin(i)`
  `log.append(-i)`
  {reads}
= `(last, log)[1]`
"""
    made = folder(body, block)
    first = made.start(fails=(f"item {gap}",), mode="agent")
    assert "ModelHTTPError" in (first.error or ""), first.error
    done = made.start(mode="agent")
    assert "going on without it" not in done.stderr
    assert done.error is None, done.error
    log = json.loads(done.result or "")
    assert sorted(log) == [-4, -3, -2, -1, 1, 2, 3, 4, 10, 20, 30, 40]
    assert log.index(gap * 10) > max(log.index(n) for n in range(-4, 5) if n not in (0, gap))
    assert sorted(done.sent) == ["1", "2", "3", "4"]
    again = made.start(mode="agent")
    assert (again.result, again.asked, again.sent) == (done.result, [], done.sent)


def test_only_one_body_goes_on(folder: Callable[..., Folder]) -> None:
    """The two that are missing something do not do it at the same time."""
    block = """
import time
IN = []
def alone(i):
    IN.append(i)
    time.sleep(0.05)
    assert IN == [i], IN
    IN.clear()
"""
    body = """
> loop [i]: `range(1, 7)`:
  [x] << hello <i>
> map:
  `alone(i)`
  [y] << mail <i> <x>
  `(str(y), alone(i), send(i))`
= done
"""
    finishes(folder(body, block), ("mail 2", "mail 3", "mail 5"))
