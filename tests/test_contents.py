"""What tells one state of a value from another, in this process and in the next one."""

from __future__ import annotations

import functools
import json
import os
import random
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pytest
from kedi.promise import KediPromise

from kedi_durable import codec
from kedi_durable.contents import BUSY, OPAQUE, SKIP, look, look_aside, mark, snapshot, state
from kedi_durable.objects import fill, is_definition


def contents(value: Any, runtime: Any, own: codec.Own = codec.NOTHING) -> Any:
    return look(value, runtime, own).mark


def runtime(**names: Any) -> SimpleNamespace:
    return SimpleNamespace(_prelude_env=names, _import_env={}, _type_env_stack=[])


class Node:
    def __init__(self, name: str, *holds: Any) -> None:
        self.name, self.holds = name, list(holds)


class Attributes(dict):  # type: ignore[type-arg]
    def __init__(self, **items: Any) -> None:
        super().__init__(**items)
        self.__dict__ = self


def alike(one: Any, other: Any) -> bool:
    found = contents(one, runtime())
    assert isinstance(found, bytes)
    return found == contents(other, runtime())


def test_an_object_held_twice_is_not_two_that_are_alike() -> None:
    """The next change shows which it was."""
    shared: list[int] = []
    assert alike([shared, shared], [other := [], other]) and not alike([shared, shared], [[], []])
    assert not alike({"a": shared, "b": shared}, {"a": shared, "b": []})
    assert not alike([(shared, 1), shared], [(shared, 1), []])  # also behind a tuple
    assert not alike([shared.append, shared], [shared.append, []])
    assert not alike([MappingProxyType(d := {}), d], [MappingProxyType(d), {}])


def test_a_value_that_holds_itself() -> None:
    def ring(name: str) -> Node:
        first = Node("first")
        first.holds.append(Node(name, first))
        return first

    assert alike(ring("a"), ring("a")) and not alike(ring("a"), ring("b"))
    settings, other = Attributes(n=1), Attributes(n=1)
    assert alike(settings, other)  # pickle without a memo never comes to an end
    other.n = 2
    assert not alike(settings, other)
    members, deep = {Node("a")}, frozenset({(1, frozenset({"a", "b"}))})
    next(iter(members)).holds.append(members)
    assert isinstance(contents(members, runtime()), bytes) and alike(deep, frozenset(deep))


def test_what_a_value_shows_of_its_type() -> None:
    assert not alike([1], [True]) and not alike([0.0], [-0.0]) and not alike([1], (1,))
    assert mark(0.0, runtime()) != mark(-0.0, runtime()) and mark(1, runtime()) != mark(1.0, None)
    assert snapshot("text", runtime()) is SKIP and mark("text", None) == mark("text", None)
    assert state("text", runtime()) == state("text", runtime()) != state("other", runtime())


def test_an_answer_that_has_not_come_is_not_waited_for() -> None:
    future: Future[Any] = Future()
    promise = KediPromise(future, "a")
    assert contents([promise], runtime()) is OPAQUE and state([promise], runtime()) is None
    assert not future.done()
    future.set_result({"a": [1]})
    before = contents([promise], runtime())
    codec.settled(promise).append(2)  # the answer is changed where it is
    assert isinstance(before, bytes) and contents([promise], runtime()) != before


def test_what_pickle_cannot_write_has_no_contents() -> None:
    stray = eval("lambda: 1", {"__builtins__": {}})
    for value in (threading.Lock(), (i for i in ()), [stray], {"a": sys.stdout}):
        assert contents(value, runtime()) is OPAQUE and mark(value, runtime()) is OPAQUE
    assert contents([json, print, Node, len], runtime()) != contents([os, print, Node, len], None)


class Guarded:
    def __init__(self) -> None:
        self.lock, self.items = threading.Lock(), [1]

    def __getstate__(self) -> dict[str, Any]:
        with self.lock:
            return {"items": self.items}


def test_a_value_whose_lock_is_held_is_being_changed() -> None:
    held = Guarded()
    own = codec.Own({id(held): ((0, ("main", "STORE"), 0), held)})
    with held.lock:
        assert contents([held], runtime()) is BUSY
        assert mark(held, runtime()) is OPAQUE and state(held, runtime()) is None
        assert isinstance(contents([held], runtime(), own), bytes)  # it goes by its name there
    assert isinstance(contents([held], runtime()), bytes)


class Index:
    """It leaves out what it works out from its rows, and its client."""

    def __init__(self, *rows: Any, client: Any = None) -> None:
        self.rows, self.client = list(rows), client
        self.by_name = {str(row): row for row in rows}

    def __getstate__(self) -> dict[str, Any]:
        return {"rows": self.rows}


def aside(value: Any) -> Any:
    return look_aside(look(value, runtime()), runtime(), codec.NOTHING)


def test_a_second_look_finds_what_a_class_leaves_out() -> None:
    inner = Index([1])
    index = Index([2], inner)
    before = aside([index])
    assert {id(index.by_name), id(inner.by_name)} <= before.aside.met.keys()
    assert not {id(index.by_name), id(inner.by_name)} & before.met.keys()
    assert [row[0] for row in before.rows.values()] == [index, inner]
    # What it tells is no part of the state of the value.
    inner.by_name["other"] = inner.rows[0]
    after = aside([index])
    assert after.mark == before.mark and after.aside.mark != before.aside.mark
    inner.by_name["other"] = [1]  # an object like the one in the rows
    assert aside([index]).aside.mark != after.aside.mark
    assert aside([[1]]).aside is None


def test_a_client_and_an_answer_that_has_not_come_stay_out() -> None:
    answer: Future[Any] = Future()
    index = Index(client=iter(()))
    index.by_name["later"] = KediPromise(answer, "later")
    found = aside([index])
    [(_, _, stays, made)] = found.rows.values()
    assert stays == ("by_name", "client") and made and found.renewed
    answer.set_result({"later": "fig"})
    [(_, _, stays, made)] = aside([index]).rows.values()
    assert stays == ("client",) and made


def test_a_value_is_being_changed_while_what_it_leaves_out_is() -> None:
    guarded = Guarded()
    index = Index()
    index.by_name["guarded"] = guarded
    assert isinstance(aside([index]).mark, bytes)
    with guarded.lock:
        assert aside([index]).mark is BUSY and isinstance(contents([index], runtime()), bytes)


def test_a_preludes_object_and_function_go_by_their_names() -> None:
    log: list[str] = []
    first, second = (eval(f"lambda: {n}", {"__builtins__": {}}) for n in (1, 2))
    functions = (first, "first"), (second, "second")
    own = codec.Own(
        {id(log): ((0, ("main", "LOG"), 0), log)},
        {id(f): ((0, ("main", name), 0), f) for f, name in functions},
    )
    # A name can stand for the other one by now.
    program = runtime(LOG=log, first=second, second=second)
    before = contents([log, first], program, own)
    log.append("a")
    assert contents([log, first], program, own) == before != contents([log, second], program, own)
    found = look([log], program, own)
    assert found.stops == {id(log)} and found.parts[1] is None
    inside = look(log, program, own, into={id(log)})
    assert inside.mark != contents(log, program, own) and inside.parts == [["a"]]
    data = codec.dumps([first, second], program, what="x", own=own)
    named = {reference: value for reference, value in own.defined.values()}
    assert codec.loads(data, program, named.__getitem__) == [first, second]


def test_what_a_library_keeps_to_itself_is_not_the_values() -> None:
    """``random.choice`` is a method of an object that only the module ``random`` has. A method of
    an object of the program holds that object."""
    value = {"pick": random.choice, "draw": random.random}
    before = contents(value, runtime())
    random.random()
    assert contents(value, runtime()) == before != contents({"pick": random.choice}, runtime())
    assert codec.loads(codec.dumps(value, runtime(), what="x"), runtime()) == value
    own = random.Random(1)
    before = contents([own.choice, own.random], runtime())
    own.random()
    assert contents([own.choice, own.random], runtime()) != before


def test_a_change_shows_beside_a_function_of_a_librarys_own_kind() -> None:
    """numpy's functions are objects of classes that no module has by their names."""
    numpy = pytest.importorskip("numpy")
    value: dict[str, Any] = {"total": numpy.sum, "add": numpy.add, "split": urlsplit, "runs": []}
    before = contents(value, runtime())
    assert isinstance(before, bytes)
    value["runs"].append(1)
    after = contents(value, runtime())
    assert after != before
    value["total"] = numpy.mean
    assert contents(value, runtime()) not in (before, after)
    assert codec.loads(codec.dumps(value, runtime(), what="x"), runtime()) == value
    assert all(map(is_definition, (numpy.sum, numpy.add, numpy.random.default_rng, urlsplit)))
    partial = functools.partial(numpy.sum, axis=0)
    assert not any(map(is_definition, (partial, functools.cache(lambda: 1), [].append)))


STATES = """
import sys, json
sys.path.insert(0, sys.argv[1])
from pydantic import BaseModel
from types import SimpleNamespace
from kedi_durable.contents import state
class Report(BaseModel):
    title: str
    rows: list[int]
class Tags(set):
    pass
class Node:
    def __init__(self, *holds):
        self.holds = holds
words = ["alpha", "beta", "gamma", "delta"]
nested = frozenset({frozenset({"x", "y", "z"}), frozenset({"x", "w"}), ("a", 1), "text", 2.5})
values = [
    set(words), Report(title="t", rows=[1, 2]), {"nested": [nested], "plain": list(range(500))},
    [Tags(words)], {(word, n) for n, word in enumerate(words)}, {1, "a", None, (2, "b"), b"c"},
    {Node(word, {word, "x"}) for word in words}, {word: {word} for word in words},
]
runtime = SimpleNamespace(_prelude_env={}, _import_env={}, _type_env_stack=[])
print(json.dumps([state(value, runtime) for value in values]))
"""


def test_a_state_is_told_the_same_in_every_process() -> None:
    """A set iterates in an order that depends on the process's hash seed, or on the addresses of
    its items, and a typed value holds one (the fields it was given)."""
    src = str(Path(codec.__file__).resolve().parents[1])
    seen = {
        subprocess.run(
            [sys.executable, "-c", STATES, src],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2", "3", "4")
    }
    assert len(seen) == 1 and None not in json.loads(seen.pop())


CHANGES: dict[str, tuple[Callable[[], Any], Callable[[Any], object]]] = {
    "an item of a list in a tuple": (lambda: ([1],), lambda v: v[0].append(2)),
    "the object of a method": (lambda: [].append, lambda v: v(1)),
    "a mapping behind a view": (lambda: MappingProxyType({}), lambda v: gc_dict(v).update(a=1)),
    "an attribute of a text": (lambda: type("T", (str,), {})("a"), lambda v: vars(v).update(b=1)),
    "an object that is a key": (lambda: {Node("a"): 1}, lambda v: next(iter(v)).holds.append(1)),
    "a member of a set": (lambda: {Node("a")}, lambda v: next(iter(v)).holds.append(1)),
}


def gc_dict(view: Any) -> dict[str, Any]:
    import gc

    return gc.get_referents(view)[0]


@pytest.mark.parametrize("case", CHANGES)
def test_a_change_shows_wherever_it_is_made(case: str) -> None:
    make, change = CHANGES[case]
    value = make()
    known = runtime(T=type(value))
    before = contents(value, known)
    change(value)
    assert isinstance(before, bytes) and contents(value, known) != before


def test_a_filled_object_shows_what_it_was_filled_with() -> None:
    value, other = Node("a", [1], {"b": 2}), Node("c", [3])
    assert fill(value, codec.loads(codec.dumps(other, runtime(), what="x"), runtime()))
    assert alike(value, other)
