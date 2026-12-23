"""What tells one state of a value from another: what it holds, as bytes.

A value is taken apart into the objects it is made of, each once: the object's own contents
(:mod:`~kedi_durable.objects`), with the numbers of the objects in them. So the bytes also tell an
object that is held twice from two that are alike, and a value that holds itself has an end.

The same state gives the same bytes in every process: the objects are numbered as they are met,
the items of a set are put in an order that is not the hash seed's, and what the program defines
goes by its name.
"""

from __future__ import annotations

import gc
import hashlib
import io
import operator
from collections.abc import Callable
from functools import lru_cache
from itertools import compress
from typing import Any

from kedi.artifacts.models import ArtifactHandle
from kedi.promise import KediPromise

from .codec import NOTHING, Naming, Own, held_by
from .objects import ATOMS, Waits, can_be_function, is_definition, is_leaf, is_view, taker

SKIP = object()
"""A snapshot of a value whose identity tells whether it changed (an immutable value)."""

OPAQUE = object()
"""What stands for the contents of a value that pickle cannot write, or that holds a pending
promise."""

BUSY = object()
"""What stands for the contents of a value that is being changed: its class takes a lock to write
it, and that is held now."""


def snapshot(value: Any, runtime: Any, own: Own = NOTHING) -> Any:
    """What a binding holds, to tell later whether code changed it in place. Never resolves a
    promise. A prelude's object in it counts by its name (``own``)."""
    if type(value) in ATOMS:
        return SKIP
    found = contents(value, runtime, own)
    return OPAQUE if found is BUSY else found


def mark(value: Any, runtime: Any, own: Own = NOTHING) -> Any:
    """What tells one state of a value from another in this process: its snapshot, or the value
    itself when it cannot change."""
    snap = snapshot(value, runtime, own)
    return atom(value) if snap is SKIP else snap


def atom(value: Any) -> tuple[type, Any]:
    """A mark for a value that cannot change (0.0 and -0.0 are equal, and not the same)."""
    return type(value), repr(value) if isinstance(value, (float, complex)) else value


def state(value: Any, runtime: Any, own: Own = NOTHING) -> str | None:
    """The fingerprint of what ``value`` holds now, to tell on replay whether a binding is in the
    state a unit found it in. None when that cannot be told."""
    found = contents(value, runtime, own)
    return fingerprint(found) if isinstance(found, bytes) else None


def fingerprint(snap: bytes) -> str:
    return hashlib.sha256(snap).hexdigest()[:24]


def contents(value: Any, runtime: Any, own: Own = NOTHING) -> Any:
    """Bytes that tell what ``value`` holds from anything else, :data:`BUSY` or :data:`OPAQUE`."""
    try:
        return _Walk(runtime, own).written(value)
    except Waits:
        return BUSY
    except Exception:  # noqa: BLE001 - not picklable, or a pending promise
        return OPAQUE


class _Walk:
    """``sorting``: the sets whose items are being put in order, by their ids."""

    def __init__(self, runtime: Any, own: Own, sorting: frozenset[int] = frozenset()) -> None:
        self._runtime = runtime
        self._own = own
        self._sorting = sorting

    def written(self, value: Any) -> bytes:
        met: dict[int, tuple[int, Any]] = {}  # each object, by its id, with its number
        kinds: list[type] = []
        parts: list[Any] = []
        level = _changeable([value])
        while level:
            fresh = dict(zip(map(id, level), level))
            for known in fresh.keys() & met.keys():
                del fresh[known]
            if not fresh:
                break
            met.update(zip(fresh, enumerate(fresh.values(), len(met))))
            kinds += map(type, fresh.values())
            taken = self._taken(fresh)
            parts += taken
            level = _changeable(gc.get_referents(*taken))
        numbers = {kind: number for number, kind in enumerate(dict.fromkeys(kinds))}
        buffer = io.BytesIO()
        pickler = Naming(buffer, self._runtime, self._own)
        pickler.fast = True  # an object is written where it is met, or as its number
        pickler.memo = met
        pickler.dump((list(numbers), list(map(numbers.__getitem__, kinds)), parts, value))
        return buffer.getvalue()

    def _taken(self, objects: dict[int, Any]) -> list[Any]:
        """The own contents of each object. Of one that has a name, only that."""
        takers = {kind: self._taker(kind) for kind in set(map(type, objects.values()))}
        names = self._own.names
        named = objects.keys() & names.keys() - {id(self._own.whole)}
        if named:
            return [
                ("named", names[ident][0]) if ident in named else takers[type(item)](item)
                for ident, item in objects.items()
            ]
        if len(takers) == 1:
            return list(map(*takers.values(), objects.values()))
        return [takers[type(item)](item) for item in objects.values()]

    def _taker(self, kind: type) -> Callable[[Any], Any]:
        take = taker(kind)
        if not issubclass(kind, (set, frozenset)):
            return take

        def take_in_order(items: Any) -> Any:
            found, *more = take(items)
            return (self._in_order(items, found), *more)

        return take_in_order

    def _in_order(self, owner: Any, items: list[Any]) -> list[Any]:
        """The items of a set, in an order that every process puts them in."""
        if len(items) < 2:
            return items
        if id(owner) in self._sorting:  # one of its items holds the set
            return [len(items)]
        if not _changeable(items):
            try:
                return sorted(items)
            except TypeError:  # of several types
                pass
        alone = _Walk(self._runtime, self._own, self._sorting | {id(owner)})
        return sorted(items, key=alone.written)


def _changeable(items: list[Any]) -> list[Any]:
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
