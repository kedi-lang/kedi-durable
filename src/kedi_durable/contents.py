"""What tells one state of a value from another: what it holds, as bytes.

A value is taken apart into the objects it is made of, each once: the object's own contents
(:mod:`~kedi_durable.objects`), with the numbers of the objects in them. So the bytes also tell an
object that is held twice from two that are alike, and a value that holds itself has an end.

The same state gives the same bytes in every process: the objects are numbered as they are met,
the items of a set are put in an order that is not the hash seed's, and what the program defines
goes by its name. So the number of an object in one attempt finds it in another too, where the value
is in the same state.

A record keeps these bytes, and a resume puts the value together again (:mod:`~kedi_durable.tables`).

A class can leave something out of what it writes of an object. That is no part of the value's
state, so nothing depends on it; but a resume must not go on with an index that was made before the
rows in it. A second look finds it (:func:`look_aside`).
"""

from __future__ import annotations

import gc
import hashlib
import io
import operator
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache, partial
from itertools import compress
from types import MappingProxyType
from typing import Any

from kedi.artifacts.models import ArtifactHandle
from kedi.promise import KediPromise

from .codec import NOTHING, Naming, Own, Reference, held_by, in_runs
from .objects import (
    ATOMS,
    Waits,
    can_be_function,
    comes_in_parts,
    container,
    container_parts,
    has_a_say,
    held,
    is_definition,
    is_leaf,
    is_view,
    take_all,
)

SKIP = object()
"""The mark of a value whose identity tells whether it changed (an immutable value)."""

OPAQUE = object()
"""What stands for the contents of a value that pickle cannot write, or that holds a pending
promise."""

BUSY = object()
"""What stands for the contents of a value that is being changed: its class takes a lock to write
it, and that is held now."""


@dataclass(frozen=True)
class Look:
    """One look at a value. ``mark`` tells its state from any other (a digest), or is :data:`SKIP`,
    :data:`OPAQUE` or :data:`BUSY`. ``met``: the objects that can change by their ids, each with its
    number, ``parts``: the own contents of each, by the numbers, and ``stops``: those among them
    that have a name (``own``), which were not looked into. ``written``: all of it, as bytes.
    ``aside``: a look at what the objects hold whose classes have a say in what is written
    (:func:`look_aside`), which are the ``rows``, by the objects' ids. ``renewed``: such a class
    leaves out a client that the prelude did not make, and what it writes can tell of that."""

    mark: Any
    met: Mapping[int, tuple[int, Any]] = field(default_factory=dict)
    parts: Sequence[Any] = ()
    stops: frozenset[int] = frozenset()
    written: tuple[bytes, bytes] | None = None
    kinds: Set[type] = frozenset()
    aside: Look | None = None
    rows: Mapping[int, tuple[Any, ...]] = field(default_factory=dict)
    renewed: bool = False

    @property
    def ids(self) -> Set[int]:
        """All objects in it."""
        return self.met.keys() if self.aside is None else self.met.keys() | self.aside.met.keys()

    def inside(self, ident: int) -> Any:
        """The own contents of the object of that id. None: it is not in it, or the look stopped
        there."""
        at = self.met.get(ident)
        return None if at is None or ident in self.stops else self.parts[at[0]]

    @cached_property
    def objects(self) -> int:
        """Tells one look from another in this process that found the same contents in other
        objects (an empty list in place of another one)."""
        return hash(tuple(self.met))


MAIN = -2
"""In the place of a record in the name of an object: it is in the look that this one goes with, by
the number that it has there."""


def look(
    value: Any,
    runtime: Any,
    own: Own = NOTHING,
    *,
    into: Set[int] = frozenset(),
    main: Mapping[int, tuple[int, Any]] | None = None,
    seen: Mapping[int, Any] | None = None,
) -> Look:
    """Take a value apart. Never resolves a promise. ``into``: look into these objects though they
    have a name (by their ids). ``main``: the objects of the look that this one goes with.
    ``seen``: see :func:`look_again`."""
    if type(value) in ATOMS:
        return Look(SKIP)
    walk = _Walk(runtime, own, into, main, seen)
    written = None
    try:
        written = walk.written(value)
        mark: Any = hashlib.sha256(b"".join(written)).digest()
    except Waits:
        mark = BUSY
    except Exception:  # noqa: BLE001 - not picklable, or a pending promise
        mark = OPAQUE
    return walk.look(mark, written)


def taken_apart(value: Any, runtime: Any, own: Own = NOTHING) -> Look:
    """The same for a record, which must have it: it raises what goes wrong."""
    walk = _Walk(runtime, own)
    return walk.look(None, walk.written(value))


def look_aside(
    found: Look,
    runtime: Any,
    own: Own,
    was: Mapping[int, Mapping[str, Any]] = MappingProxyType({}),
    into: Set[int] = frozenset(),
) -> Look:
    """The look, with another one at what the objects hold whose classes have a say in what is
    written of them: a row for each (:func:`~kedi_durable.objects.held`). ``was``: what such a
    class left out of the objects that the prelude made, by their ids."""

    def can_be_written(value: Any) -> bool:
        ident = id(value)
        if type(value) in ATOMS or ident in found.met or ident in own.names:
            return True
        if _clients.get(ident) is value:
            return False
        mark = look(value, runtime, own).mark
        if mark is BUSY:
            raise Waits
        if mark is OPAQUE and type(value).__weakrefoffset__ and type(value) is not KediPromise:
            _clients[ident] = value
        return mark is not OPAQUE

    def row(item: Any) -> tuple[Any, ...]:
        return item, *held(item, was.get(id(item), {}), can_be_written)

    return _with_rows(found, row, partial(look, runtime=runtime, own=own, into=into))


def look_again(value: Any, runtime: Any, own: Own, looks: Iterable[Look]) -> Look:
    """The look at a value as it was when these ``looks`` were made, which met all that is in it,
    with other names."""
    seen: dict[int, Any] = {}
    rows: dict[int, tuple[Any, ...]] = {}
    for found in looks:
        rows |= found.rows
        for each in (found, *([found.aside] if found.aside else [])):
            into = each.met.keys() - each.stops
            seen |= {ident: each.parts[each.met[ident][0]] for ident in into}
    look_at = partial(look, runtime=runtime, own=own, seen=seen)
    return _with_rows(look_at(value), lambda item: rows[id(item)], look_at)


def _with_rows(
    found: Look, row: Callable[[Any], tuple[Any, ...]], look_at: Callable[..., Look]
) -> Look:
    rows: dict[int, tuple[Any, ...]] = {}
    aside, here = None, found
    try:
        while new := [item for item in _with_a_say(here) if id(item) not in rows]:
            rows |= {id(item): row(item) for item in new}
            here = aside = look_at((*rows.values(),), main=found.met)
    except Waits:
        return replace(found, mark=BUSY)
    if aside is None:
        return found
    if aside.mark is BUSY:
        return replace(found, mark=BUSY)
    return replace(found, aside=aside, rows=rows, renewed=any(row[-1] for row in rows.values()))


_clients: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()
"""Objects that pickle could not write."""


def _with_a_say(found: Look) -> list[Any]:
    kinds = {kind for kind in found.kinds if has_a_say(kind) and comes_in_parts(kind)}
    if not kinds:
        return []
    items = (item for ident, (_, item) in found.met.items() if ident not in found.stops)
    return [item for item in items if type(item) in kinds]


def snapshot(value: Any, runtime: Any, own: Own = NOTHING) -> Any:
    """What a binding holds, to tell later whether code changed it in place. An object that has a
    name in it counts by that (``own``)."""
    found = look(value, runtime, own).mark
    return OPAQUE if found is BUSY else found


def atom(value: Any) -> tuple[type, Any]:
    """A mark for a value that cannot change (0.0 and -0.0 are equal, and not the same)."""
    return type(value), repr(value) if isinstance(value, (float, complex)) else value


def lasting(mark: Any) -> bytes | None:
    """A mark that tells the state in another process too. None: there is none (a function)."""
    if type(mark) is tuple and mark[0] in ATOMS:
        return hashlib.sha256(repr(mark).encode()).digest()
    return mark if isinstance(mark, bytes) else None


def state(value: Any, runtime: Any, own: Own = NOTHING) -> str | None:
    """The fingerprint of what ``value`` holds now, to tell on replay whether a binding is in the
    state a unit found it in. None when that cannot be told."""
    if type(value) in ATOMS:
        return fingerprint(hashlib.sha256(repr(atom(value)).encode()).digest())
    return fingerprint(snapshot(value, runtime, own))


def fingerprint(snap: Any) -> str | None:
    return snap.hex()[:24] if isinstance(snap, bytes) else None


class _Walk:
    """``into``: the objects that are looked into though they have a name. ``main``: see
    :func:`look`. ``seen``: the own contents of the objects by their ids, where they are to be as
    they were. ``sorting``: the sets whose items are being put in order, by their ids."""

    def __init__(
        self,
        runtime: Any,
        own: Own,
        into: Set[int] = frozenset(),
        main: Mapping[int, tuple[int, Any]] | None = None,
        seen: Mapping[int, Any] | None = None,
        sorting: frozenset[int] = frozenset(),
    ) -> None:
        self._runtime = runtime
        self._own = own
        self._into = into
        self._main = main or {}
        self._seen = seen
        self._sorting = sorting
        self.met: dict[int, tuple[int, Any]] = {}
        self.parts: list[Any] = []
        self.stops: set[int] = set()
        self.kinds: Set[type] = frozenset()

    def look(self, mark: Any, written: tuple[bytes, bytes] | None) -> Look:
        return Look(mark, self.met, self.parts, frozenset(self.stops), written, self.kinds)

    def written(self, value: Any) -> tuple[bytes, bytes]:
        """The classes of the objects by their numbers, with the names of those that were not
        looked into (their class is None there), and then the parts of each, and the value."""
        met, parts = self.met, self.parts
        kinds: list[Any] = []
        level = changeable([value])
        while level:
            fresh = dict(zip(map(id, level), level))
            for known in fresh.keys() & met.keys():
                del fresh[known]
            if not fresh:
                break
            stops = (fresh.keys() & self._own.names.keys()) - self._into
            stops |= fresh.keys() & self._main.keys()
            if stops:
                self.stops |= stops
                kinds += [None if i in stops else type(item) for i, item in fresh.items()]
            else:
                kinds += map(type, fresh.values())
            taken = self._taken(fresh, stops)
            met.update(zip(fresh, enumerate(fresh.values(), len(met))))
            parts += taken
            level = changeable(gc.get_referents(*taken))
        numbers = {kind: number for number, kind in enumerate(dict.fromkeys(kinds))}
        self.kinds = numbers.keys() - {None}
        which = list(map(numbers.__getitem__, kinds))
        stops = self.stops and [ident for ident in met if ident in self.stops]
        names = in_runs(map(self._name, stops))
        head = list(numbers), bytes(which) if len(numbers) < 256 else which, names
        return self._pickled(head, {}), self._pickled((parts, value), met)

    def _name(self, ident: int) -> Reference:
        if ident in self._main:
            return MAIN, None, self._main[ident][0]
        return self._own.names[ident][0]

    def _pickled(self, value: Any, numbers: dict[int, tuple[int, Any]]) -> bytes:
        buffer = io.BytesIO()
        pickler = Naming(buffer, self._runtime, self._own)
        pickler.fast = True  # an object is written where it is met, or as its number
        pickler.memo = numbers
        pickler.dump(value)
        return buffer.getvalue()

    def _taken(self, objects: dict[int, Any], stops: Set[int]) -> list[Any]:
        """The own contents of each object, and None for those not to look into."""
        if self._seen is not None:
            return [None if ident in stops else self._seen[ident] for ident in objects]
        kinds = set(map(type, objects.values()))
        if len(kinds) == 1 and not stops:
            return self._take_all(kinds.pop(), [*objects.values()])
        of_kind: dict[type, list[int]] = {kind: [] for kind in kinds}
        for ident, item in objects.items():
            of_kind[type(item)].append(ident)
        taken = dict.fromkeys(objects)
        for kind, idents in of_kind.items():
            idents = [ident for ident in idents if ident not in stops] if stops else idents
            mine = self._take_all(kind, list(map(objects.__getitem__, idents)))
            taken.update(zip(idents, mine))
        return [*taken.values()]

    def _take_all(self, kind: type, objects: list[Any]) -> list[Any]:
        if container(kind) in (set, frozenset):
            return [container_parts(item, self._in_order(item)) for item in objects]
        return take_all(kind, objects)

    def _in_order(self, owner: Any) -> list[Any]:
        """The items of a set, in an order that every process puts them in."""
        items = list(container(type(owner)).__iter__(owner))
        if len(items) < 2:
            return items
        if id(owner) in self._sorting:  # one of its items holds the set
            return [len(items)]
        if not changeable(items):
            try:
                return sorted(items)
            except TypeError:  # of several types
                pass
        walk = partial(_Walk, self._runtime, self._own, self._into, self._main)
        sorting = self._sorting | {id(owner)}
        return sorted(items, key=lambda item: walk(sorting=sorting).written(item))


def changeable(items: list[Any]) -> list[Any]:
    """The objects among ``items`` that can change, which are taken apart. What cannot is written
    where it is met, and looked into (a tuple)."""
    found: list[Any] = []
    while items:
        kinds = set(map(type, items))
        leaves = {kind for kind in kinds if _is_leaf(kind)}
        if leaves == kinds:
            break
        if leaves:
            items = list(compress(items, map(operator.not_, _are_of(items, leaves))))
        if any(map(can_be_function, kinds - leaves)):
            items = [item for item in items if not is_definition(item)]
        views = {kind for kind in kinds - leaves if is_view(kind) or kind is KediPromise}
        if not views:
            return found + items
        found += compress(items, map(operator.not_, _are_of(items, views)))
        items = held_by(list(compress(items, _are_of(items, views))))
    return found


def _are_of(items: list[Any], kinds: set[type]) -> map[bool]:
    return map(kinds.__contains__, map(type, items))


@lru_cache(maxsize=2048)
def _is_leaf(kind: type) -> bool:
    return is_leaf(kind) or issubclass(kind, ArtifactHandle)
