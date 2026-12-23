"""What tells one state of a value from another: what it holds, as bytes.

A value is taken apart into the objects it is made of, each once: the object's own contents
(:mod:`~kedi_durable.objects`), with the numbers of the objects in them. So the bytes also tell an
object that is held twice from two that are alike, and a value that holds itself has an end.

The same state gives the same bytes in every process: the objects are numbered as they are met,
the items of a set are put in an order that is not the hash seed's, and what the program defines
goes by its name. So the number of an object in one attempt finds it in another too, where the value
is in the same state.

A record keeps these bytes, and a resume puts the value together again (:mod:`~kedi_durable.tables`).
"""

from __future__ import annotations

import gc
import hashlib
import io
import operator
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from itertools import compress
from typing import Any

from kedi.artifacts.models import ArtifactHandle
from kedi.promise import KediPromise

from .codec import NOTHING, Naming, Own, held_by, in_runs
from .objects import (
    ATOMS,
    Waits,
    can_be_function,
    container,
    container_parts,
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
    that have a name (``own``), which were not looked into. ``written``: all of it, as bytes."""

    mark: Any
    met: Mapping[int, tuple[int, Any]] = field(default_factory=dict)
    parts: Sequence[Any] = ()
    stops: frozenset[int] = frozenset()
    written: tuple[bytes, bytes] | None = None

    @cached_property
    def objects(self) -> int:
        """Tells one look from another in this process that found the same contents in other
        objects (an empty list in place of another one)."""
        return hash(tuple(self.met))


def look(value: Any, runtime: Any, own: Own = NOTHING, *, into: bool = False) -> Look:
    """Take a value apart. Never resolves a promise. ``into``: look into the value though it has a
    name itself."""
    if type(value) in ATOMS:
        return Look(SKIP)
    walk = _Walk(runtime, own, id(value) if into else None)
    written = None
    try:
        written = walk.written(value)
        mark: Any = hashlib.sha256(b"".join(written)).digest()
    except Waits:
        mark = BUSY
    except Exception:  # noqa: BLE001 - not picklable, or a pending promise
        mark = OPAQUE
    return Look(mark, walk.met, walk.parts, frozenset(walk.stops), written)


def taken_apart(value: Any, runtime: Any, own: Own = NOTHING) -> Look:
    """The same for a record, which must have it: it raises what goes wrong."""
    walk = _Walk(runtime, own, None)
    written = walk.written(value)
    return Look(None, walk.met, walk.parts, frozenset(walk.stops), written)


def snapshot(value: Any, runtime: Any, own: Own = NOTHING) -> Any:
    """What a binding holds, to tell later whether code changed it in place. An object that has a
    name in it counts by that (``own``)."""
    found = look(value, runtime, own).mark
    return OPAQUE if found is BUSY else found


def mark(value: Any, runtime: Any, own: Own = NOTHING) -> Any:
    """What tells one state of a value from another in this process: its snapshot, or the value
    itself when it cannot change."""
    return mark_of(value, look(value, runtime, own))


def mark_of(value: Any, found: Look) -> Any:
    """The same, from a look at the value."""
    if found.mark is SKIP:
        return atom(value)
    return OPAQUE if found.mark is BUSY else found.mark


def atom(value: Any) -> tuple[type, Any]:
    """A mark for a value that cannot change (0.0 and -0.0 are equal, and not the same)."""
    return type(value), repr(value) if isinstance(value, (float, complex)) else value


def state(value: Any, runtime: Any, own: Own = NOTHING) -> str | None:
    """The fingerprint of what ``value`` holds now, to tell on replay whether a binding is in the
    state a unit found it in. None when that cannot be told."""
    if type(value) in ATOMS:
        return fingerprint(hashlib.sha256(repr(atom(value)).encode()).digest())
    return fingerprint(snapshot(value, runtime, own))


def fingerprint(snap: Any) -> str | None:
    return snap.hex()[:24] if isinstance(snap, bytes) else None


class _Walk:
    """``into``: the object that is looked into though it has a name. ``sorting``: the sets whose
    items are being put in order, by their ids."""

    def __init__(
        self,
        runtime: Any,
        own: Own,
        into: int | None = None,
        sorting: frozenset[int] = frozenset(),
    ) -> None:
        self._runtime = runtime
        self._own = own
        self._into = into
        self._sorting = sorting
        self.met: dict[int, tuple[int, Any]] = {}
        self.parts: list[Any] = []
        self.stops: set[int] = set()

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
            stops = fresh.keys() & self._own.names.keys() - {self._into}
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
        which = list(map(numbers.__getitem__, kinds))
        stops = self.stops and [ident for ident in met if ident in self.stops]
        names = in_runs(self._own.names[ident][0] for ident in stops)
        head = list(numbers), bytes(which) if len(numbers) < 256 else which, names
        return self._pickled(head, {}), self._pickled((parts, value), met)

    def _pickled(self, value: Any, numbers: dict[int, tuple[int, Any]]) -> bytes:
        buffer = io.BytesIO()
        pickler = Naming(buffer, self._runtime, self._own)
        pickler.fast = True  # an object is written where it is met, or as its number
        pickler.memo = numbers
        pickler.dump(value)
        return buffer.getvalue()

    def _taken(self, objects: dict[int, Any], stops: Set[int]) -> list[Any]:
        """The own contents of each object, and None for those not to look into."""
        kinds = set(map(type, objects.values()))
        if len(kinds) == 1 and not stops:
            return self._take_all(*kinds, [*objects.values()])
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
        sorting = self._sorting | {id(owner)}
        return sorted(
            items, key=lambda item: _Walk(self._runtime, self._own, None, sorting).written(item)
        )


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
