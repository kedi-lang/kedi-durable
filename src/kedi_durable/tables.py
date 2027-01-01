"""What a record holds of a value, and how a resume puts that together again.

A record holds what a look at the value wrote (:mod:`~kedi_durable.contents`): a table of the
objects in it, each once, by its class and its own contents, where the others are numbers. Loading
that runs no code of a class. Then each object is found, for this attempt has it, or made; and it
is given its contents, what is inside it first: a class can ask that for something when it makes an
object or takes its state back, and so do the hashes of keys and of a set's items. What holds
itself is, as in pickle, not complete yet for what is inside it.
"""

from __future__ import annotations

import gc
import pickle
import zlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple

from . import codec
from .codec import Named, Reference, Runs
from .contents import MAIN, Look, changeable
from .errors import Unrecordable
from .objects import (
    Held,
    asks_nothing,
    build,
    comes_in_parts,
    fill,
    give,
    made_empty,
    writes_itself,
)
from .reach import GONE

NAMELESS: Reference = (-1, None, 0)
"""For an object that has no name: one that cannot change, or that only the record holds."""

_LARGE = 4096  # bytes, from where it is worth it to make them fewer


class Table(NamedTuple):
    """A look, for a record. ``names``: those of its objects, by their numbers. ``aside``: that
    of the look that goes with it."""

    head: bytes
    body: bytes
    names: Runs
    aside: Table | None


def table(found: Look, runtime: Any, defined: Named, *names: Named) -> Table:
    """``names``: tables of the names that its objects have, and ``defined``: of what a prelude
    defines. An object that a class makes, or loads, is put together once: a resume is too late to
    find that it cannot be."""
    done = _table(found, names)
    looks = [found, *([found.aside] if found.aside else [])]
    kinds = {kind for each in looks for kind in each.kinds if writes_itself(kind)}
    kinds -= {*codec.loads_its_own}
    if kinds:
        items = {name: item for name, item in defined.values()}
        for each in looks:
            for ident in each.stops - (found.met.keys() if each is not found else set()):
                name = next(known[ident][0] for known in names if ident in known)
                items[name] = each.met[ident][1]
        assembly = Assembly(lambda _: GONE, items.__getitem__, {})
        with codec.tried(kinds):
            assembly.add(done, runtime)
            assembly.put_together()
    return done


def _table(found: Look, names: Iterable[Named], main: Look | None = None) -> Table:
    named: list[Any] = []
    for known in names:
        if not named:
            named = list(map(known.get, found.met))
        elif None in named:
            named = [a or known.get(ident) for ident, a in zip(found.met, named)]
    for ident in found.stops:
        number = found.met[ident][0]
        if main is not None and ident in main.met:
            named[number] = (MAIN, None, main.met[ident][0]), None
        elif named[number] is None:
            raise Unrecordable("it holds a value of a program that runs inside this one")
    if found.written is None:
        raise Unrecordable("pickle cannot write what its class leaves out of it")
    head, body = found.written
    if len(body) > _LARGE:
        body = zlib.compress(body, 1)
    runs = codec.in_runs(NAMELESS if each is None else each[0] for each in named)
    aside = None if found.aside is None else _table(found.aside, names, found)
    return Table(head, body, runs, aside)


def _body(data: bytes) -> bytes:
    return data if data.startswith(pickle.PROTO) else zlib.decompress(data)


class _Later:
    """What a table is loaded with in the place of an object that cannot be there before its
    contents, for its class makes it of them. ``_target``: the one this attempt has."""

    __slots__ = ("_made", "_target")

    def __init__(self, target: Any) -> None:
        self._target = target

    def __getattr__(self, name: str) -> Any:
        if name == "_made":
            raise Unrecordable("an object is made of what holds the object itself")
        return _LaterMethod((self, name))


class _LaterMethod(tuple[Any, ...]):
    """A bound method of such an object."""

    __slots__ = ()


class _Load(NamedTuple):
    table: Table
    runtime: Any
    names: list[Reference]
    objects: list[Any]
    only_new: bool
    main: list[Any] | None  # the objects of the table that this one goes with


class _Contents(NamedTuple):
    name: Reference
    obj: Any
    parts: Any


class Assembly:
    """Values that are put together from tables. ``there`` gives the object of a name that this
    attempt has, or :data:`GONE`, and ``find`` that of one whose contents are not in the tables.
    ``named``: where the others are added, by their names."""

    def __init__(
        self,
        there: Callable[[Reference], Any],
        find: Callable[[Reference], Any],
        named: dict[Reference, Any],
    ) -> None:
        self._there = there
        self._find = find
        self._named = named
        self._loads: list[_Load] = []
        self._new: set[int] = set()
        self._contents: dict[int, _Contents] = {}
        self._held: dict[int, Held] = {}  # of those whose classes have a say in what is written
        self._others: dict[int, Any] = {}  # those in the tables that get none
        self._late = False  # whether objects are made of their contents
        self._apart: set[int] = set()  # those in the tables, if so
        self._later: dict[Reference, _Later] = {}
        self.names: Named = {}
        """The names of the objects that got contents, by their ids."""
        self.replaced: list[tuple[Any, Any]] = []
        """The objects of this attempt that could not get their contents, each with the one that
        takes its place."""

    def add(
        self,
        table: Table,
        runtime: Any,
        *,
        only_new: bool = False,
        main: list[Any] | None = None,
    ) -> None:
        """The objects of the table get their contents from it, and not from one that was added
        before. ``only_new``: only those that this attempt does not have."""
        with codec.loading(runtime, self._find):
            kinds, which, _ = pickle.loads(table.head)
        kinds = [kinds[number] for number in which]
        names = codec.from_runs(table.names)
        objects = [
            GONE if kind is None else self._object(name, kind) for name, kind in zip(names, kinds)
        ]
        self._loads.append(_Load(table, runtime, names, objects, only_new, main))
        if table.aside is not None:
            self.add(table.aside, runtime, only_new=only_new, main=objects)

    def _object(self, name: Reference, kind: type) -> Any:
        there = GONE if name == NAMELESS else self._there(name)
        if not comes_in_parts(kind):
            if name not in self._later:
                later = _Later(there)
                self._new.add(id(later))
                if name == NAMELESS:
                    return later
                self._later[name] = later
            return self._later[name]
        if type(there) is kind:
            return there
        made = made_empty(kind)
        self._new.add(id(made))
        if there is not GONE:
            self.replaced.append((there, made))
        if name != NAMELESS:
            self._named[name] = made
        return made

    def put_together(self) -> list[tuple[Any, list[Any]]]:
        """Gives all objects their contents. Returns the value of each table, with its objects by
        their numbers."""
        values = []
        for table, runtime, names, objects, only_new, main in self._loads:
            for number, obj in enumerate(objects):
                if obj is GONE:
                    objects[number] = self._stop(names[number], main)
            with codec.loading(runtime, self._find):
                parts, value = codec.load(_body(table.body), objects)
            for number, own in enumerate(parts):
                obj = objects[number]
                if own is not None and (not only_new or id(obj) in self._new):
                    self._contents[id(obj)] = _Contents(names[number], obj, own)
            if main is None:
                values.append((value, objects))
                continue
            for obj, *held in value:
                if not only_new or id(obj) in self._new:
                    self._held[id(obj)] = Held(*held)
        self._give_all()
        self._named.update((name, later._made) for name, later in self._later.items())
        given = ((name, self._made(obj)) for name, obj, *_ in self._contents.values())
        self.names = {id(obj): (name, obj) for name, obj in given if name != NAMELESS}
        return [
            (self._with_made(value), [self._made(obj) for obj in objects])
            for value, objects in values
        ]

    def _stop(self, name: Reference, main: list[Any] | None) -> Any:
        """An object that the table does not look into."""
        if name[0] == MAIN and main is not None:
            return main[name[2]]
        found = self._later.get(name) or self._find(name)
        self._others[id(found)] = found
        return found

    def _give_all(self) -> None:
        late = any(type(obj) is _Later for _, obj, _ in self._contents.values())
        self._late = late or bool(self._later)
        if self._late:
            self._apart = {id(obj) for _, _, _, objects, *_ in self._loads for obj in objects}
        waiting: dict[int, None] = {}
        for ident, (_, obj, parts) in self._contents.items():
            own, is_new = self._held.get(ident), ident in self._new
            asks = type(obj) is _Later or not asks_nothing(type(obj), parts, own, is_new)
            if asks or (self._late and (self._is_late(parts) or (own and self._is_late(own)))):
                waiting[ident] = None
            else:
                give(obj, parts, own, is_new)
        begun: set[int] = set()
        steps: list[Iterator[int]] = [iter(waiting)]
        while steps:
            ident = next(steps[-1], None)
            if ident is None:
                steps.pop()
            elif ident not in begun:
                begun.add(ident)
                steps.append(self._completes(self._contents[ident], ident in waiting))

    def _completes(self, contents: _Contents, waits: bool) -> Iterator[int]:
        """Gives an object its contents. First, and one after another, the objects that have to be
        complete by then (by their ids)."""
        _, obj, parts = contents
        if type(obj) is _Later:
            yield from self._makes(obj, *parts)
            return
        own = self._held.get(id(obj))
        yield from self._inside(parts, own)
        if waits:
            with _told(type(obj)):
                own = own and self._with_made(own)
                give(obj, self._with_made(parts), own, id(obj) in self._new)

    def _makes(
        self, later: _Later, make: Any, args: Any, state: Any, items: Any, pairs: Any, gives: Any
    ) -> Iterator[int]:
        """The same, for an object that its class makes."""
        yield from self._inside((make, args))
        with _told(make):
            made = self._with_made(make)(*self._with_made(args))
        target = later._target if type(later._target) is type(made) else made
        later._made = target
        rest = state, items, pairs, gives
        yield from self._inside(rest)
        with _told(type(made)):
            build(made, *map(self._with_made, rest))
            if target is not made and (self._holds(made, made) or not fill(target, made)):
                if self._holds(rest, target):
                    raise Unrecordable("it cannot change in place, and holds itself")
                target = made
        if later._target is not GONE and target is made:
            self.replaced.append((later._target, made))
        later._made = target

    def _holds(self, holder: Any, obj: Any) -> bool:
        """Whether ``obj`` is in what the holder has of its own."""
        inside = codec.held_by([holder])
        return id(obj) in codec.held_in(inside, {id(obj): obj}, self._contents, self._others)

    def _inside(self, *parts: Any) -> list[int]:
        """The objects directly inside these parts that get contents here."""
        found = map(id, changeable(gc.get_referents(*parts)))
        return [ident for ident in found if ident in self._contents]

    def _made(self, obj: Any) -> Any:
        return obj._made if type(obj) is _Later else obj

    def _is_late(self, parts: Any) -> bool:
        """Whether an object that was not there when the parts were loaded is in them. What another
        object in them holds is not theirs."""
        kind = type(parts)
        if kind is dict:
            parts = (*parts, *parts.values())
        elif kind is not list and not isinstance(parts, tuple):
            return kind is _Later
        return kind is _LaterMethod or any(
            type(part) is _Later or (id(part) not in self._apart and self._is_late(part))
            for part in parts
        )

    def _with_made(self, parts: Any) -> Any:
        """These parts, with the objects in them that were made since."""
        kind = type(parts)
        if kind is _Later:
            return parts._made
        if not self._late or id(parts) in self._apart or not self._is_late(parts):
            return parts
        if kind is _LaterMethod:
            return getattr(parts[0]._made, parts[1])
        if kind is dict:
            return dict(map(self._with_made, parts.items()))
        now = [*map(self._with_made, parts)]
        return now if kind is list else tuple.__new__(kind, now)


@contextmanager
def _told(what: Any) -> Iterator[None]:
    """Code of a class makes an object, or gives it its state."""
    try:
        yield
    except Unrecordable:
        raise
    except Exception as error:
        name = getattr(what, "__qualname__", what)
        raise Unrecordable(f"{name} does not take its recorded state: {error!r}") from error
