"""What a Python line of the program does to the program's bindings, and how its record does it
again on a resume, without running the line.

A line is given the objects that the bindings it names hold, with all that is in them. Its record
has the own contents of each object that it changed, and names an object that it was given by the
binding, and its number in what that held as the line started. So on a resume the objects that are
there get the changes, and whatever else holds one of them (an outer list that holds a loop's
value) sees these, as it did the first time.

A binding can hold an answer (``[w: Weather] << ...``): what counts is the answer, once it has
come, and not the promise the program was given for it.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from kedi.promise import KediPromise, force

from . import codec, contents
from .codec import Named, Reference
from .contents import Look, look
from .engine import DurableRun
from .errors import Divergence, Unrecordable
from .known import Answer, Known, can_be_named, give_all
from .objects import ATOMS, comes_in_parts, fits, holds_the_same, is_changeable, taker
from .store import RecordedUnit
from .writes import Target

_running: ContextVar[Watch | None] = ContextVar("kedi_durable_line", default=None)
"""The line that this code runs in. A line inside it (in a procedure that it called) can change what
its bindings hold. When the outer one replays, that one does not run."""


def settled_inputs(python: Any) -> dict[str, Any]:
    """The program's bindings, once the pending answers the code names have come. A crash while
    Python only waits then leaves no started marker, and a resume does not warn about, or ask
    before, running it. A failed answer is left for the code: it raises only if the code reads it.
    A run that stopped (a divergence) stops here too."""
    bindings = python.bindings()
    _wait(bindings[name] for name in python.names() & bindings.keys())
    return bindings


def _wait(values: Iterable[Any]) -> None:
    for value in values:
        if isinstance(value, KediPromise):
            try:
                force(value)
            except Exception:  # noqa: BLE001, S110 - the code meets it again if it reads it
                pass


def assigned(owner: Mapping[str, Any], name: str) -> None:
    """A binding of ``owner`` was assigned a value, by the line that runs here, if one does."""
    line = _running.get()
    if line is not None:
        line.assigns(owner, name)


def _is_given(reference: Reference, record: int) -> bool:
    return reference[0] == record and isinstance(reference[1], tuple) and len(reference[1]) == 1


@dataclass(frozen=True)
class _LineAnswer(Answer):
    """What a line did. ``looks``: what the bindings it was given held, by their names, and
    ``others``: the names of those it was not, by the ids of what they hold. ``changed``: the
    objects among these that hold something else now. ``assigned``: the fingerprint of what each
    binding that it assigned held before, where that can be told."""

    looks: Mapping[str, Look] = field(default_factory=dict)
    others: Mapping[int, str] = field(default_factory=dict)
    changed: tuple[Any, ...] = ()
    whole: tuple[Any, ...] = ()
    assigned: Mapping[str, str] = field(default_factory=dict)

    @property
    def changes(self) -> bool:
        return bool(self.changed or self.whole or self.value["rebound"])

    def named(self, record: int, ident: int) -> Reference | None:
        for met, place in self._places():
            if ident in met:
                return record, place, met[ident][0]
        return (record, (self.others[ident],), 0) if ident in self.others else None

    def _places(self) -> list[tuple[Mapping[int, tuple[int, Any]], tuple[str]]]:
        return [(found.met, (binding,)) for binding, found in self.looks.items()]

    def written(self, known: Known, record: int, before: Named) -> bytes:
        """The fingerprints of what the bindings must hold when this is done again, the objects of
        theirs that the preludes' values have now, and the rest."""
        names, places = known.names, self._places()

        def named(item: Any) -> tuple[Reference, Any]:
            ident = id(item)
            found = names.get(ident) or before.get(ident)
            if found is not None:
                return found
            for met, place in places:
                if ident in met:
                    return (record, place, met[ident][0]), item
            return (record, (self.others[ident],), 0), item

        with codec.unrecordable(self.what):
            mine = [found.met for found in self.looks.values()]
            roots = [self.value, *codec.held_by(self.whole)]
            held = codec.held_in(roots, names, before, self.others, *mine)
            known.takes(held)
            for item in (*self.changed, *self.whole):
                held.pop(id(item), None)
            theirs = [*map(named, self.changed), *map(named, held.values())]
            whole = [*map(named, self.whole)]
            data = codec.write(self.value, self.runtime, known.defined, theirs, whole).data
        kept = [
            (names[ident][0], binding, found.met[ident][0])
            for binding, found in self.looks.items()
            for ident in found.met.keys() & names.keys()
            if ident not in found.stops
        ]
        used = {name[1] for name, _ in (*theirs, *whole) if name[0] == record}
        used = {place[0] for place in used if type(place) is tuple and len(place) == 1}
        used |= {binding for _, binding, _ in kept}
        marks = {
            name: contents.fingerprint(self.looks[name].mark) for name in used & self.looks.keys()
        }
        found = {
            **{name: (mark, "changed") for name, mark in marks.items() if mark is not None},
            **{name: (mark, "assigned") for name, mark in self.assigned.items()},
        }
        return pickle.dumps((found, kept, data))


class Watch:
    """The bindings one Python line can change, as they were before it ran. A binding can be an
    object of a prelude's value, or hold one (``own``): what becomes of that is no change of the
    binding (see :mod:`kedi_durable.prelude`)."""

    def __init__(self, python: Any, own: codec.Own = codec.NOTHING) -> None:
        self._python = python
        self._runtime = python.runtime
        self._own = own
        self._before: dict[str, Any] = python.bindings()
        self._held = {name: codec.settled(value) for name, value in self._before.items()}
        self._others = {
            id(value): name
            for name, value in reversed(self._held.items())
            if id(value) not in own.names and can_be_named(value)
        }
        self._looks: dict[str, Look] = {}
        for name in sorted(python.names() & self._held.keys()):
            self._meet(name)
        self._named = dict(self._looks)
        self._ends: dict[int, Look] = {}
        self._owners: dict[str, list[Mapping[str, Any]]] = {}  # of what the line assigned
        self._outer = _running.get()
        self._tell_outer()

    def _meet(self, name: str) -> None:
        value = self._held[name]
        if type(value) in ATOMS or id(value) in self._own.names or name in self._looks:
            return
        same = (found for other, found in self._looks.items() if self._held[other] is value)
        self._looks[name] = next(same, None) or look(value, self._runtime, self._own)

    def _tell_outer(self) -> None:
        if self._outer is not None:
            self._outer.meets([self._held[name] for name in self._looks])

    def meets(self, values: list[Any]) -> None:
        """A line inside this one starts, and is given the values: those that a binding of this one
        holds are its own too."""
        for value in values:
            if id(value) in self._others:
                self._meet(self._others[id(value)])
        if self._outer is not None:
            self._outer.meets(values)

    def assigns(self, owner: Mapping[str, Any], name: str) -> None:
        self._owners.setdefault(name, []).append(owner)
        if self._outer is not None:
            self._outer.assigns(owner, name)

    def _rebound(self) -> dict[str, Any]:
        """The bindings that the line, or code that it called, assigned another object. (What runs
        beside it can assign some, or declare them.)"""
        if not self._owners:
            return {}
        return {
            name: codec.settled(value)
            for name, value in self._python.bindings().items()
            if any(dict.get(owner, name) is value for owner in self._owners.get(name, ()))
            and (name not in self._before or self._before[name] is not value)
        }

    def found(self) -> dict[Target, tuple[Any, Any]]:
        """The objects the line names, each with its mark, as they were."""
        return {
            ("object", id(self._held[name])): (self._held[name], found.mark)
            for name, found in self._named.items()
            if found.mark is not contents.SKIP
        }

    def left(self) -> dict[Target, Any]:
        """The line is over: the marks of the objects it names, as it left them."""
        return {target: self._end(value).mark for target, (value, _) in self.found().items()}

    def _end(self, value: Any) -> Look:
        if id(value) not in self._ends:
            self._ends[id(value)] = look(value, self._runtime, self._own)
        return self._ends[id(value)]

    @contextmanager
    def running(self) -> Iterator[None]:
        token = _running.set(self)
        try:
            yield
        finally:
            _running.reset(token)

    def record(self, what: str, result: Any, **more: Any) -> Answer:
        """What the line did to the bindings, and what it returned: the bindings it ``rebound`` to
        another object, and the own contents (``parts``) of the objects it changed in place. What
        lines inside it (Python in a procedure it called) did is there too."""
        rebound = self._rebound()
        changed = self._changed()
        in_parts = {ident: item for ident, item in changed.items() if comes_in_parts(type(item[0]))}
        value = {
            "rebound": rebound,
            "parts": [parts for _, parts in in_parts.values()],
            "result": result,
            **more,
        }
        with codec.unrecordable(what):
            codec.settle([value])
        return _LineAnswer(
            value,
            self._runtime,
            what,
            dict(self._looks),
            self._others,
            tuple(item for item, _ in in_parts.values()),
            tuple(item for ident, (item, _) in changed.items() if ident not in in_parts),
            self._assigned(rebound.keys() & self._before.keys()),
        )

    def _assigned(self, names: Iterable[str]) -> dict[str, str]:
        """A value the code changed in place before it assigned over it is told by the look at it.
        One it never named can only be told when it cannot change."""
        marks = {
            name: contents.fingerprint(self._looks[name].mark)
            if name in self._looks
            else contents.state(self._held[name], self._runtime)
            for name in names
            if name in self._looks or type(self._held[name]) in ATOMS
        }
        return {name: mark for name, mark in marks.items() if mark is not None}

    def _changed(self) -> dict[int, tuple[Any, Any]]:
        """The objects the line was given that hold something else now, by their ids, each with its
        own contents: also those that no binding holds any more."""
        changed: dict[int, tuple[Any, Any]] = {}
        for name, was in self._looks.items():
            now = self._end(self._held[name])
            if isinstance(was.mark, bytes) and was.mark == now.mark and [*was.met] == [*now.met]:
                continue
            for ident, (number, item) in was.met.items():
                if ident in was.stops or ident in changed or not is_changeable(type(item)):
                    continue
                here = ident in now.met and ident not in now.stops
                parts = now.parts[now.met[ident][0]] if here else taker(type(item))(item)
                if not holds_the_same(type(item), was.parts[number], parts):
                    changed[ident] = item, parts
        return changed


class Replay:
    """A line's record, done to the program's bindings again. ``own``: see :class:`Watch`.
    ``given``: the objects that the line put into the preludes' values, by their names."""

    def __init__(self, python: Any, record: RecordedUnit, own: codec.Own = codec.NOTHING) -> None:
        self._python = python
        self._runtime = python.runtime
        self._own = own
        self._seq = record.seq
        self._found, kept, self._data = pickle.loads(record.payload)  # type: ignore[arg-type]
        raw = python.bindings()
        _wait(raw[name] for name in self._found.keys() & raw.keys())  # that had come by then
        self._held = {name: codec.settled(value) for name, value in raw.items()}
        self._looks = {
            name: look(self._held[name], self._runtime, own)
            for name in self._found
            if name in self._held and type(self._held[name]) not in ATOMS
        }
        self._inside: dict[str, list[Any]] = {}  # the objects of each, by their numbers
        self._replaced: list[tuple[Any, Any]] = []
        self.given: tuple[tuple[Reference, Any], ...] = ()
        if self._strayed() is None:
            self.given = tuple((name, self._object(*where)) for name, *where in kept)
        outer = _running.get()
        if outer is not None:
            outer.meets([self._held[name] for name in self._looks])

    def _object(self, binding: str, number: int) -> Any:
        """An object the line was given."""
        if binding not in self._looks:
            return self._held[binding]
        if binding not in self._inside:
            self._inside[binding] = [item for _, item in self._looks[binding].met.values()]
        return self._inside[binding][number]

    def _strayed(self) -> str | None:
        """A binding that does not hold what it held when the line ran."""
        for name, (expected, _) in self._found.items():
            if name in self._looks:
                now = contents.fingerprint(self._looks[name].mark)
            else:
                here = name in self._held
                now = contents.state(self._held[name], self._runtime) if here else None
            if now != expected:
                return name
        return None

    def found(self) -> dict[Target, tuple[Any, Any]]:
        return {
            ("object", id(self._held[name])): (self._held[name], found.mark)
            for name, found in self._looks.items()
        }

    def left(self) -> dict[Target, Any]:
        return {
            target: contents.mark(value, self._runtime, self._own)
            for target, (value, _) in self.found().items()
        }

    def check(self, run: DurableRun, label: str) -> None:
        """Before a write, its value must be in the state the write found it in."""
        name = self._strayed()
        if name is not None:
            did = self._found[name][1]
            raise run.stop(
                Divergence(
                    f"{label} {did} {name!r}, and on resume {name!r} is not in the state "
                    f"it {did} it from: units that write one value replayed in another "
                    "order than they ran, or the value comes from something that is not "
                    "recorded (the prelude) and differs now. The run stops rather than "
                    "lose a write."
                )
            )

    def apply(self, run: DurableRun) -> dict[str, Any]:
        """Make the writes. Returns the record: the line's ``result``, or its ``error``."""

        def find(reference: Reference, _: type | None = None) -> Any:
            if _is_given(reference, self._seq):
                return self._object(*reference[1], reference[2])
            return run.preludes.find(reference)

        def like(reference: Reference, copy: Any) -> Any:
            found = find(reference)
            if fits(found, copy):
                return found
            self._replaced.append((found, copy))
            return copy

        record = codec.read(self._data, self._runtime, find, like)
        value = record.value
        changed = [item for _, item in (*record.known[: len(value["parts"])], *record.whole)]
        refused = give_all(
            (item, own, None) for item, own in zip(changed, [*value["parts"], *record.copies])
        )
        self._python.rebind(value["rebound"], self._gives_way(run, refused))
        return value

    def _gives_way(self, run: DurableRun, refused: list[Any]) -> dict[str, Any]:
        """The bindings of what cannot change in place (an iterator), each with the object that
        takes its place."""
        rebound: dict[str, Any] = {}
        for old, copy in self._replaced:
            names = [name for name, value in self._held.items() if value is old]
            others = [value for value in self._held.values() if value is not old]
            if not names or codec.held_in(others, {id(old): old}):
                refused.append(old)
            rebound |= dict.fromkeys(names, copy)
        if refused:
            kinds = ", ".join(sorted({type(item).__name__ for item in refused}))
            raise run.stop(
                Unrecordable(
                    f"a Python line changed an object ({kinds}) that cannot be given its recorded "
                    "state in place, and something else holds it: that one would keep the old state"
                )
            )
        return rebound
