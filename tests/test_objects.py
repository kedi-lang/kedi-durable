"""Objects of every kind, given other contents where they are, and made again from a record."""

from __future__ import annotations

import io
import random
import threading
import uuid
from array import array
from collections import Counter, OrderedDict, defaultdict, deque, namedtuple
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime
from enum import Enum
from functools import cached_property, partial
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from kedi_durable import codec
from kedi_durable.contents import look, look_aside, taken_apart
from kedi_durable.objects import (
    Waits,
    comes_in_parts,
    fill,
    give,
    has_a_say,
    holds_the_same,
    is_changeable,
    is_plain,
    left_out,
    made_empty,
    taker,
)
from kedi_durable.tables import Assembly, table


def runtime(**names: Any) -> SimpleNamespace:
    return SimpleNamespace(_prelude_env=names, _import_env={}, _type_env_stack=[])


class Model(BaseModel):
    n: int
    items: list[int] = []


class Plain:
    def __init__(self, n: int = 0) -> None:
        self.n = n


class Slotted:
    __slots__ = ("n", "other")


class Words(list):  # type: ignore[type-arg]
    name = ""


class Text(str):
    pass


class Named:
    """Told by its name, as a key too."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Named) and self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)


class Row(namedtuple("Row", "log seen")):
    pass


class Bounded(OrderedDict):  # type: ignore[type-arg]
    """It drops its oldest item, and is made with an argument that pickle does not know."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.size = size

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        if len(self) > self.size:
            self.popitem(last=False)


class Attributes(dict):  # type: ignore[type-arg]
    def __init__(self, **items: Any) -> None:
        super().__init__(**items)
        self.__dict__ = self


class Missing(Exception):
    def __init__(self, name: str, code: int) -> None:
        super().__init__(f"{name} is missing")
        self.name, self.code = name, code


class Refused(OSError):
    def __init__(self, path: str) -> None:
        super().__init__(13, "refused", path)


def copied(value: Any) -> Any:
    """What a resume loads from the record of ``value``."""
    return codec.loads(codec.dumps(value, runtime(), what="x"), runtime())


def resumed(target: Any, make: Callable[[], Any], change: Callable[[Any], object]) -> Any:
    """What stands in the place of ``target``, made by ``make`` as a prelude would, after a resume
    of a run that made one too and changed it."""
    first = make()
    made = look(first, runtime()).met.items()
    names = {ident: ((0, "v", number), item) for ident, (number, item) in made}
    was = {ident: left_out(item) for ident, (_, item) in made}
    change(first)
    apart = look_aside(taken_apart(first, runtime()), runtime(), codec.NOTHING, was)
    here = [item for _, item in look(target, runtime()).met.values()]

    def there(name: codec.Reference) -> Any:
        return here[name[2]]

    assembly = Assembly(there, there, {})
    assembly.add(table(apart, runtime(), {}, names), runtime())
    ((value, _),) = assembly.put_together()
    return value


CHANGES: dict[str, tuple[Callable[[], Any], Callable[[Any], object], Callable[[Any], object]]] = {
    # An object, what code does to it, and what it shows.
    "list": (lambda: [1], lambda o: o.append(2), list),
    "dict": (lambda: {"a": 1}, lambda o: (o.pop("a"), o.update(b=2)), lambda o: [*o.items()]),
    "set": (lambda: {1}, lambda o: o.add(2), sorted),
    "bytearray": (lambda: bytearray(b"a"), lambda o: o.extend(b"b"), bytes),
    "deque": (lambda: deque([1], maxlen=2), lambda o: o.extend((2, 3)), list),
    "defaultdict": (lambda: defaultdict(list), lambda o: o["a"].append(1), dict),
    "counter": (Counter, lambda o: o.update("aab"), dict),
    "ordered": (lambda: OrderedDict(a=1, b=2), lambda o: o.move_to_end("a"), list),
    "bounded": (lambda: Bounded(2), lambda o: o.update(a=1, b=2, c=3), lambda o: [*o, o.size]),
    "list with attributes": (
        lambda: Words([1]),
        lambda o: (o.append(2), setattr(o, "name", "w")),
        lambda o: (list(o), o.name),
    ),
    "its own attributes": (
        lambda: Attributes(n=1),
        lambda o: setattr(o, "n", 2),
        lambda o: (o["n"], o.n, vars(o) is o),
    ),
    "instance": (Plain, lambda o: setattr(o, "n", 5), lambda o: o.n),
    "slots": (Slotted, lambda o: setattr(o, "other", 5), lambda o: getattr(o, "other", None)),
    "model": (lambda: Model(n=1), lambda o: o.items.append(3), lambda o: o.model_dump()),
    "namespace": (lambda: SimpleNamespace(n=1), lambda o: vars(o).update(m=2), vars),
    "text with attributes": (lambda: Text("a"), lambda o: setattr(o, "seen", 1), vars),
    "deque of another size": (
        lambda: deque([1]),
        lambda o: deque.__init__(o, [1, 2], 5),
        lambda o: (list(o), o.maxlen),
    ),
    "keys told by what they hold": (
        lambda: {Named("a"): 1},
        lambda o: o.update({Named("b"): o.pop(Named("a")), (Named("c"),): 2}),
        lambda o: [Named("b") in o, o.get((Named("c"),)), len(o)],
    ),
    "tuple": (lambda: ([], {}), lambda o: o[0].append(1), list),
    "named tuple": (
        lambda: Row([], {}),
        lambda o: (o.log.append(1), setattr(o, "note", "n")),
        lambda o: (o.log, vars(o)),
    ),
    "method": (lambda: [].append, lambda o: o(1), lambda o: o.__self__),
    "method of an instance": (
        lambda: SimpleNamespace(m=[1].count).__dict__["m"],
        lambda o: o.__self__.append(1),
        lambda o: o(1),
    ),
    "partial": (lambda: partial(print, []), lambda o: o.args[0].append(1), lambda o: o.args),
    "mapping": (lambda: {"a": 1}, lambda o: o.update(b=1), dict),
    "random": (lambda: random.Random(7), lambda o: o.random(), lambda o: o.getstate()),
    "stream": (lambda: io.BytesIO(b"a"), lambda o: o.write(b"xyz"), lambda o: o.getvalue()),
    "array": (lambda: array("i", [1]), lambda o: o.append(2), list),
    "exception": (lambda: Missing("a", 1), lambda o: setattr(o, "code", 2), lambda o: o.code),
}


@pytest.mark.parametrize("case", CHANGES)
def test_an_object_gets_other_contents_and_stays_the_object(case: str) -> None:
    make, change, shows = CHANGES[case]
    target, changed = make(), make()
    held = codec.held_by([target])
    change(changed)
    value = resumed(target, make, change)
    assert value is target or type(target) in (tuple, type([].append)), case
    assert shows(value) == shows(changed) and shows(value) != shows(make())
    same = {id(item) for item in held if is_changeable(type(item))}
    assert same <= set(map(id, codec.held_by([value]))) or case in ("dict", "namespace"), case


@pytest.mark.parametrize("case", [c for c in CHANGES if comes_in_parts(type(CHANGES[c][0]()))])
def test_an_object_that_comes_in_parts_gets_those_of_another(case: str) -> None:
    """Also one that was made without contents: a record holds what is in an object that this
    attempt does not have."""
    make, change, shows = CHANGES[case]
    changed = make()
    change(changed)
    parts = taker(type(changed))(changed)
    for target in (make(), made_empty(type(changed))):
        give(target, parts)
        assert shows(target) == shows(changed)


def test_what_else_holds_a_part_of_an_object_sees_its_new_contents() -> None:
    """The view and the array that others are made of were replaced, and the others kept the old
    one."""
    numpy = pytest.importorskip("numpy")
    settings = {"n": 0}
    shown = MappingProxyType(settings)
    again = resumed(shown, lambda: MappingProxyType({"n": 0}), lambda o: change_in(o, n=1))
    assert again == shown == settings == {"n": 1}
    grid = numpy.zeros((2, 2), int)
    row = grid[0]
    assert fill(row, copied(numpy.array([1, 2]))) and grid.tolist() == [[1, 2], [0, 0]]


def change_in(shown: Any, **items: Any) -> None:
    (mapping,) = codec.held_by([shown])
    mapping.update(items)


def test_an_object_that_cannot_get_the_contents_is_told() -> None:
    numpy = pytest.importorskip("numpy")
    for target, value in (
        *((frozenset({1}), frozenset({2})), (ValueError("a"), ValueError()), (Plain(), Client())),
        *((array("i", [1]), array("d", [1])), (numpy.zeros(2), numpy.zeros(3))),
        *((Text("a"), Text("b")), ([].append, [].append)),
    ):
        assert not fill(target, value), (target, value)
    shared: list[int] = []
    assert fill(partial(print, shared), partial(print, shared))


def test_which_object_a_value_is_matters_when_code_can_change_it() -> None:
    class Colour(Enum):
        RED = 1

    changeable = ([], {}, set(), deque(), Plain, object(), Colour.RED)
    assert all(is_changeable(type(value)) for value in changeable if value is not Plain)
    fixed = [(1,), frozenset({1}), uuid.uuid4(), datetime.now(), Path("a")]
    assert not any(is_changeable(type(value)) for value in fixed)


def test_a_change_is_told_by_the_objects_and_by_the_atoms() -> None:
    inner: list[int] = []

    def same(was: Any, now: Any) -> bool:
        take = taker(type(was))
        return holds_the_same(type(was), take(was), take(now))

    nan = float("nan")
    for value in ([1, "a", inner], {"k": inner}, {3, 1, "a"}, deque([1]), (1, (inner, 2.5)), [nan]):
        assert same(value, value), value
    assert same([10**20, (1, "ab")], [10**20, (1, "".join("ab"))])
    assert same({1, 2, 9}, {9, 2, 1}) and same(frozenset("ab"), frozenset("ba"))
    assert same({"a": 1, "b": 2}, {"a": 1, "b": 2})
    for was, now in (
        ([inner], [[]]),  # equal, but another object
        ([1], [True]),
        ([0.0], [-0.0]),
        ([1], [1, 1]),
        ([(1, inner)], [(1, [])]),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),  # a program can tell the order
        ({"a": 1}, {"a": 2}),
        ({1}, {1, 2}),
        ({1, "a"}, {1, "b"}),
        (deque([1], 2), deque([1], 3)),
    ):
        assert not same(was, now), (was, now)


def test_pickle_writes_all_that_a_plain_class_holds() -> None:
    assert all(map(is_plain, (list, dict, set, tuple, Plain, Words)))
    assert not any(map(is_plain, (Client, SlottedClient, Packed)))


# What a class leaves out of what it writes --------------------------------------------------------


class Client:
    """It leaves out its connection, and a number it works out from what it asked."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.connection: Any = threading.Lock()

    @cached_property
    def count(self) -> int:
        return len(self.asked)

    def __getstate__(self) -> dict[str, Any]:
        return {"asked": self.asked}


class SlottedClient:
    __slots__ = ("asked", "connection")

    def __getstate__(self) -> tuple[None, dict[str, Any]]:
        return None, {"asked": self.asked}


class Packed:
    """Its state is no attributes: only the class can read it."""

    def __init__(self, *rows: int) -> None:
        self.rows, self.lock = list(rows), threading.Lock()

    def __getstate__(self) -> str:
        return ",".join(map(str, self.rows))

    def __setstate__(self, state: str) -> None:
        self.__init__(*map(int, state.split(",")))  # type: ignore[misc]


def test_what_a_class_leaves_out_is_given_back_but_not_its_clients() -> None:
    here = Client()
    connection = here.connection
    assert set(left_out(here)) == {"connection"} and left_out(Plain()) == {}
    assert not has_a_say(Model)

    def ask(client: Any, *, count: bool) -> None:
        client.asked.append("a")
        client.last = client.asked if count else None
        assert not count or client.count == 1

    assert resumed(here, Client, lambda client: ask(client, count=True)) is here
    assert here.asked == ["a"] and here.last is here.asked and vars(here)["count"] == 1
    assert here.connection is connection
    assert resumed(here, Client, lambda client: ask(client, count=False)) is here
    assert "count" not in vars(here) and here.last is None
    assert [*vars(here)] == ["asked", "connection", "last"]  # in the order that they came in


def test_what_tells_of_a_client_is_not_given_back_without_it() -> None:
    def connect(client: Any) -> None:
        client.asked.append("a")
        client.connection, client.count = iter(()), 7

    here = Client()
    connection = here.connection
    resumed(here, Client, connect)
    assert here.asked == ["a"] and here.connection is connection and here.count == 1

    slotted, lock = SlottedClient(), threading.Lock()
    slotted.asked, slotted.connection = 1, lock
    first = SlottedClient()
    first.asked, first.connection = 1, threading.Lock()
    resumed(slotted, lambda: first, lambda client: setattr(client, "asked", 2))
    assert (slotted.asked, slotted.connection) == (2, lock)


def test_a_class_that_reads_its_state_itself_does_so_when_its_client_is_another_one() -> None:
    packed = Packed(1)
    lock = packed.lock
    assert resumed(packed, lambda: Packed(1), lambda p: p.rows.append(2)) is packed
    assert packed.rows == [1, 2] and packed.lock is lock
    resumed(packed, lambda: Packed(1), lambda p: setattr(p, "feed", iter(())))
    assert packed.rows == [1] and packed.lock is not lock
    new = resumed([], list, lambda items: items.append(Packed(3)))[0]
    assert new.rows == [3] and not new.lock.locked()


# Records that load -------------------------------------------------------------------------------


def test_a_class_that_pickle_would_call_with_other_arguments_is_made_again() -> None:
    cache = Bounded(2)
    cache.update(a=1, b=2)
    cache.note = "n"  # type: ignore[attr-defined]
    again = copied([cache])[0]
    assert (type(again), list(again), again.size, again.note) == (Bounded, ["a", "b"], 2, "n")
    settings = copied({"at": Attributes(n=1)})["at"]
    settings.n = 2
    assert settings["n"] == 2  # still its own attributes: pickle makes two of it
    for error in (Missing("a.txt", 404), Refused("a.txt"), ValueError("a", 1)):
        error.__notes__ = ["seen"]  # type: ignore[attr-defined]
        found = copied(error)
        assert (type(found), found.args, vars(found)) == (type(error), error.args, vars(error))
    assert copied(Refused("a.txt")).filename == "a.txt"


class Amount(str):
    """Pickle hands ``__new__`` the text only."""

    def __new__(cls, text: str, unit: str) -> Amount:
        made = super().__new__(cls, text)
        made.unit = unit  # type: ignore[attr-defined]
        return made


def test_a_class_that_cannot_load_what_it_wrote_is_told_when_it_is_recorded() -> None:
    """A resume is too late: that run could never go on."""
    with pytest.raises(codec.Unrecordable, match=r"pickle writes Amount, and cannot load it"):
        codec.dumps([Amount("1", "kg")], runtime(), what="a tool")
    log: list[int] = []
    own = codec.Own({id(log): ((0, ("main", "LOG"), 0), log)})
    kept = Client()
    kept.asked = log  # type: ignore[assignment]
    assert codec.dumps(kept, runtime(), what="a tool", own=own)  # tried with the prelude's own


# A lock that writing the object would wait for ---------------------------------------------------

GUARD = threading.Lock()


class Guarded:
    lock: Any = threading.Lock()

    def __init__(self) -> None:
        self.items = [1]

    def __getstate__(self) -> dict[str, Any]:
        with self.lock:
            return {"items": self.items}


class GuardedByAnother(Guarded):
    """Another method takes the lock, and a function the module's."""

    def __getstate__(self) -> dict[str, Any]:
        return self._state()

    def _state(self) -> dict[str, Any]:
        guard()
        self.lock.acquire()
        self.lock.release()
        return {"items": self.items}


def guard() -> None:
    with GUARD:
        pass


class Reads(Guarded):
    def __getstate__(self) -> dict[str, Any]:
        return {"items": self.items, "held": self.lock.locked()}


@pytest.mark.parametrize("make", [threading.Lock, threading.RLock, threading.Condition])
@pytest.mark.parametrize("kind", [Guarded, GuardedByAnother])
def test_an_object_is_not_written_while_its_lock_is_held(
    kind: type[Guarded], make: Callable[[], Any]
) -> None:
    held = kind()
    held.lock = lock = make()
    free = threading.Event()
    taken = threading.Event()

    def hold() -> None:
        with lock:
            taken.set()
            free.wait()

    holder = threading.Thread(target=hold)
    holder.start()
    taken.wait()
    try:
        with pytest.raises(Waits):
            taker(kind)(held)
        assert taker(Reads)(Reads())  # it takes no lock
    finally:
        free.set()
        holder.join()
    assert taker(kind)(held) == {"items": [1]}
    with lock if isinstance(lock, type(threading.RLock())) else nullcontext():
        assert taker(kind)(held)  # this thread can take it again


def test_a_lock_of_the_class_or_the_module_counts() -> None:
    for lock in (Guarded.lock, GUARD):
        with lock, pytest.raises(Waits):
            taker(GuardedByAnother)(GuardedByAnother())
