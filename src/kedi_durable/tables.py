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
from typing import Any, NamedTuple, cast

from . import codec
from .codec import Named, Reference, Runs
from .contents import Look, changeable
from .errors import Unrecordable
from .objects import asks_nothing, build, comes_in_parts, fill, give, made_empty
from .reach import GONE

NAMELESS: Reference = (-1, None, 0)
"""For an object that has no name: one that cannot change, or that only the record holds."""

_LARGE = 4096  # bytes, from where it is worth it to make them fewer


class Table(NamedTuple):
    """A look, for a record. ``names``: those of its objects, by their numbers. ``left``: the plain
    data that the classes of some leave out of what they write."""

    head: bytes
    body: bytes
    names: Runs
    left: dict[int, dict[str, Any]]


def table(
    look: Look, names: Iterable[Reference], left: dict[int, dict[str, Any]] | None = None
) -> Table:
    head, body = cast("tuple[bytes, bytes]", look.written)
    if len(body) > _LARGE:
        body = zlib.compress(body, 1)
    return Table(head, body, codec.in_runs(names), left or {})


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


class _Contents(NamedTuple):
    name: Reference
    obj: Any
    parts: Any
    left: dict[str, Any] | None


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
        self._loads: list[tuple[Table, Any, list[Any], list[Any], bool]] = []
        self._new: set[int] = set()
        self._contents: dict[int, _Contents] = {}
        self._others: dict[int, Any] = {}  # those in the tables that get none
        self._late = False  # whether objects are made of their contents
        self._later: dict[Reference, _Later] = {}
        self.names: Named = {}
        """The names of the objects that got contents, by their ids."""
        self.replaced: list[tuple[Any, Any]] = []
        """The objects of this attempt that could not get their contents, each with the one that
        takes its place."""

    def add(self, table: Table, runtime: Any, *, only_new: bool = False) -> None:
        """The objects of the table get their contents from it, and not from one that was added
        before. ``only_new``: only those that this attempt does not have."""
        with codec.loading(runtime, self._find):
            kinds, which, _ = pickle.loads(table.head)
        kinds = [kinds[number] for number in which]
        names = codec.from_runs(table.names)
        objects = [
            GONE if kind is None else self._object(name, kind) for name, kind in zip(names, kinds)
        ]
        self._loads.append((table, runtime, names, objects, only_new))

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
        for table, runtime, names, objects, only_new in self._loads:
            for number, obj in enumerate(objects):
                if obj is GONE:
                    obj = self._later.get(names[number]) or self._find(names[number])
                    objects[number] = self._others[id(obj)] = obj
            with codec.loading(runtime, self._find):
                parts, value = codec.load(_body(table.body), objects)
            for number, own in enumerate(parts):
                obj = objects[number]
                if own is not None and (not only_new or id(obj) in self._new):
                    left = table.left.get(number)
                    self._contents[id(obj)] = _Contents(names[number], obj, own, left)
            values.append((value, objects))
        self._give_all()
        self._named.update((name, later._made) for name, later in self._later.items())
        given = ((name, self._made(obj)) for name, obj, *_ in self._contents.values())
        self.names = {id(obj): (name, obj) for name, obj in given if name != NAMELESS}
        return [
            (self._with_made(value), [self._made(obj) for obj in objects])
            for value, objects in values
        ]

    def _give_all(self) -> None:
        late = any(type(obj) is _Later for _, obj, *_ in self._contents.values())
        self._late = late or bool(self._later)
        waiting: dict[int, None] = {}
        for ident, (_, obj, parts, left) in self._contents.items():
            asks = type(obj) is _Later or not asks_nothing(type(obj), parts)
            if asks or (self._late and _is_late(parts)):
                waiting[ident] = None
            else:
                give(obj, parts, left)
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
        _, obj, parts, left = contents
        if type(obj) is _Later:
            yield from self._makes(obj, *parts)
            return
        yield from self._inside(parts)
        if waits:
            with _told(type(obj)):
                give(obj, self._with_made(parts), left)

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

    def _inside(self, parts: Any) -> list[int]:
        """The objects directly inside these parts that get contents here."""
        found = map(id, changeable(gc.get_referents(parts)))
        return [ident for ident in found if ident in self._contents]

    def _made(self, obj: Any) -> Any:
        return obj._made if type(obj) is _Later else obj

    def _with_made(self, parts: Any) -> Any:
        """These parts, with the objects in them that were made since."""
        if not self._late or not _is_late(parts):
            return parts
        kind = type(parts)
        if kind is _Later:
            return parts._made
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


def _is_late(parts: Any) -> bool:
    """Whether an object that was not there when the parts were loaded is in them."""
    kind = type(parts)
    if kind is dict:
        return any(map(_is_late, (*parts, *parts.values())))
    if kind is list or isinstance(parts, tuple):
        return kind is _LaterMethod or any(map(_is_late, parts))
    return kind is _Later
