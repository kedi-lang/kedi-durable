"""The objects that the preludes' values are made of, by names that hold on every attempt.

A resume must have the same objects as the run it goes on with, not only equal values: a list and
the index of its items hold one object, and so does a binding that took it from there. The prelude
makes its objects again on every attempt, and a record makes the ones that a unit added. So each
object has a name (:data:`~kedi_durable.codec.Reference`), and a record holds that:

- what the prelude made: the value, and the object's number in it as the prelude left it;
- what a unit added: the record of the unit, and its number there;
- what a Python line was given and put into a value: the line's record, the binding, and its
  number in what that held as the line started.

A record of a value holds the own contents of every object in it that has a name, and in full what
is new. A resume gives these contents to the objects it has.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import FunctionType
from typing import Any, cast

from . import codec
from .codec import Named, Reference
from .contents import Look
from .errors import Unrecordable
from .objects import (
    ATOMS,
    Waits,
    comes_in_parts,
    fill,
    fits,
    give,
    is_changeable,
    is_data,
    is_definition,
    left_out,
    made_empty,
    taker,
)
from .reach import GONE, Name
from .store import RecordedUnit


@dataclass(frozen=True)
class Answer:
    """What a unit gives the program, for its record. ``what`` names the unit in an error."""

    value: Any
    runtime: Any
    what: str

    def named(self, record: int, ident: int) -> Reference | None:
        """The name of an object that the unit was given, in that record."""
        return None

    def written(self, known: Known, record: int, before: Named) -> bytes:
        """``before``: the names there were when the unit ended."""
        with codec.unrecordable(self.what):
            held = codec.held_in([self.value], known.names, before)
            names = [known.names.get(ident) or before[ident] for ident in held]
            return codec.write(self.value, self.runtime, known.defined, names).data


@dataclass(frozen=True)
class States:
    """What a record holds of the values of one module, once it is read. ``given``: the objects
    that get contents, each with these (or with a copy of the object, that has them)."""

    tops: dict[str, Any]  # what each name stands for
    given: list[tuple[Any, Any]]
    data: dict[int, dict[str, Any]]  # what the class of one leaves out (see `Known.data_of`)
    shows: dict[str, Iterable[int]]  # which of the given ones each value shows
    lost: dict[str, Iterable[int]]  # and which it showed before, and no value does now
    names: Named


class Known:
    """``recorded``: the run's units. ``owner`` gives the runtime of a module by its name."""

    def __init__(self, recorded: Mapping[str, RecordedUnit], owner: Callable[[str], Any]) -> None:
        self._recorded = recorded
        self._owner = owner
        self.names: Named = {}  # every object that a value shows now
        self.shown: Mapping[int, tuple[Name, ...]] = {}  # by which values
        self.defined: dict[int, tuple[Reference, Any]] = {}  # the preludes' classes and functions
        self._ids: dict[Name, set[int]] = {}  # what each value shows
        self._left: dict[int, dict[str, Any]] = {}  # see `data_of`
        self._taken: dict[int, Any] = {}  # objects that a binding can hold: see `_lost_by`
        # What a resume finds the objects of records by:
        self._units = {unit.seq: key for key, unit in recorded.items()}
        self._objects: dict[Reference, Any] = {}
        self._made: dict[Name, Any] = {}  # the values as the preludes made them
        self._first: dict[Name, list[tuple[int, Any]]] = {}  # and what was in them
        self._loaded: dict[str, dict[str, States]] = {}
        self._replaced: dict[int, Any] = {}

    def recorded(self, key: str, seq: int) -> None:
        self._units[seq] = key

    def unit(self, seq: int) -> str:
        return self._units.get(seq, "a unit that is not in the run's records")

    # The objects as they are --------------------------------------------------------------------

    def begin(self, values: Mapping[Name, Any]) -> None:
        """The preludes made these values. (What is inside them: see :meth:`made`.)"""
        self._made.update(values)
        for name, value in values.items():
            if is_definition(value):
                self.defined.setdefault(id(value), ((0, name, 0), value))
        self.shows(
            {name: {id(value)} for name, value in values.items() if can_be_named(value)},
            {
                id(value): ((0, name, 0), value)
                for name, value in reversed(values.items())
                if can_be_named(value)
            },
        )

    def made(self, looks: Mapping[Name, Look]) -> None:
        """Looks at them, as the preludes left them. What pickle cannot write has no state, so
        what is inside it has no name."""
        names: dict[int, tuple[Reference, Any]] = {}
        for name, look in looks.items():
            if isinstance(look.mark, bytes):
                self._first[name] = list(look.met.values())
                for ident, (number, item) in _own(look).items():
                    names.setdefault(ident, ((0, name, number), item))
        self.shows({name: _own(looks[name]) for name in looks if name in self._first}, names)

    def shows(self, values: Mapping[Name, Iterable[int]], names: Named) -> None:
        """The values show these objects now, by their ids. ``names``: those of the new ones."""
        known, shown, new = dict(self.names), dict(self.shown), []
        for name, met in values.items():
            now = {ident for ident in met if ident in known or ident in names}
            before = self._ids.get(name, set())
            self._ids[name] = now
            for ident in before - now:
                others = tuple(other for other in shown[ident] if other != name)
                if others:
                    shown[ident] = others
                else:
                    del shown[ident]
            for ident in now - before:
                shown[ident] = (*shown.get(ident, ()), name)
                if ident not in known:
                    known[ident] = names[ident]
                    new.append(names[ident][1])
        for ident in known.keys() - shown.keys():
            del known[ident]
            self._left.pop(ident, None)
        for item in _leaving_out(new):
            self._left[id(item)] = _left_out(item)
        # Others go on with the tables they were given: they compare two looks by them.
        self.names, self.shown = known, shown

    def values_of(self, objects: Iterable[int]) -> set[Name]:
        """The values that show one of the objects inside them, and those that show an object with
        one of these: a resume has all of them from the records, or none."""
        found: set[Name] = set()
        new = {
            name
            for ident in objects
            for name in self.shown.get(ident, ())
            if self.names[ident][1] is not self._made.get(name)
        }
        while new:
            found |= new
            shared = (self.shown[ident] for name in new for ident in self._ids[name])
            new = {name for names in shared if len(names) > 1 for name in names} - found
        return found

    def taken(self, answer: Answer) -> dict[int, Any]:
        """The objects that a unit's answer holds: a binding can hold them from here on."""
        held = codec.held_in([answer.value], self.names)
        self._taken.update(held)
        return held

    def _lost_by(self, name: Name, looks: Mapping[Name, Look]) -> dict[int, Any]:
        """The objects that the value showed, and no value shows now, though a binding can hold
        them: what became of them is in no value's state."""
        gone = self._ids.get(name, set()) - looks[name].met.keys()
        return {
            ident: self._taken[ident]
            for ident in gone & self._taken.keys()
            if all(other in looks and ident not in looks[other].met for other in self.shown[ident])
        }

    def data_of(self, item: Any) -> dict[str, Any] | None:
        """The plain data that the object's class leaves out of what it writes. None when a client
        that it leaves out is another than it was when the object got its name: the data can be
        about that."""
        left, was = left_out(item), self._left.get(id(item), {})
        if any(not is_data(value) and was.get(key) is not value for key, value in left.items()):
            return None
        return {key: value for key, value in left.items() if is_data(value)}

    # Written ------------------------------------------------------------------------------------

    def write(
        self,
        record: int,
        values: Mapping[Name, Any],
        looks: Mapping[Name, Look],
        answer: Answer | None,
    ) -> tuple[dict[str, tuple[bytes, list[int]]], set[Name]]:
        """The states of the values for the record that comes next, those of one module in one
        pickle: an object that two of them hold stays one. Its new objects have their names then.
        Also: which values lost an object (see :meth:`_lost_by`)."""
        dumped, losers = {}, set()
        new: dict[int, tuple[Reference, Any]] = {}

        def named(ident: int) -> Reference | None:
            found = self.names.get(ident) or new.get(ident)
            if found is not None:
                return found[0]
            return None if answer is None else answer.named(record, ident)

        for module in dict.fromkeys(module for module, _ in values):
            mine = {name[1]: name for name in values if name[0] == module}
            table = _Table(named)
            shows = {key: table.add(looks[name]) for key, name in mine.items()}
            lost = {key: table.add_lost(self._lost_by(name, looks)) for key, name in mine.items()}
            losers |= {mine[key] for key, idents in lost.items() if idents}
            given = [item for _, item in (*table.in_parts.values(), *table.whole.values())]
            leaving = {id(item) for item in _leaving_out(given)}
            value = {
                "tops": {key: values[n] for key, n in mine.items() if values[n] is not GONE},
                "parts": table.parts,
                "data": {
                    position: data
                    for position, item in enumerate(given)
                    if id(item) in leaving and (data := self.data_of(item)) is not None
                },
                "shows": {key: table.positions(idents) for key, idents in shows.items()},
                "lost": {key: table.positions(idents) for key, idents in lost.items() if idents},
            }
            written = codec.write(
                value,
                self._owner(module),
                self.defined,
                known=[*table.in_parts.values(), *table.only_mentioned()],
                whole=table.whole.values(),
                kinds=[type(item) for _, item in table.in_parts.values()],
            )
            numbers = written.numbers() if table.new else {}
            added = {i: item for i, item in table.new.items() if i in numbers}
            new |= {i: ((record, module, numbers[i][0]), item) for i, item in added.items()}
            new |= {i: named for i, named in table.named.items() if i not in self.names}
            dumped[module] = written.data, [numbers[ident][0] for ident in added]
        self.shows({name: _own(looks[name]) for name in values}, new)
        return dumped, losers

    # Read -----------------------------------------------------------------------------------------

    def read(self, key: str) -> dict[str, States]:
        """What the unit's record holds of the values. Its new objects are made once."""
        if key not in self._loaded:
            self._loaded[key] = {}
            record = self._recorded[key]
            dumped = pickle.loads(cast("bytes", record.prelude))[2]
            for module, (data, new) in dumped.items():
                self._loaded[key][module] = self._read(record.seq, module, data, new)
        return self._loaded[key]

    def _read(self, record: int, module: str, data: bytes, new: list[int]) -> States:
        was = codec.read(data, self._owner(module), self._known, self._like)
        added = [((record, module, number), was.numbers[number]) for number in new]
        self._objects.update(added)
        parts = was.value["parts"]
        given = [item for _, item in (*was.known[: len(parts)], *was.whole)]
        every = range(len(given))

        def at(positions: dict[str, Sequence[int] | None]) -> dict[str, Iterable[int]]:
            return {key: every if some is None else some for key, some in positions.items()}

        return States(
            was.value["tops"],
            list(zip(given, [*parts, *was.copies])),
            was.value["data"],
            at(was.value["shows"]),
            at(was.value["lost"]),
            {id(item): (name, item) for name, item in (*was.known, *was.whole, *added)},
        )

    def forget(self, key: str) -> None:
        """The run came past the unit, and what its record made has its names."""
        if key in self._loaded:
            self._loaded[key] = {}

    def look_up(self, reference: Reference) -> Any:
        """The object of a name, or GONE."""
        found = self._objects.get(reference, GONE)
        if found is not GONE:
            return found
        record, place, number = reference
        if record == 0:
            inside = self._first.get(place)
            if inside is None:
                found = self._made.get(place, GONE)
            elif number < len(inside):
                found = inside[number][1]
        elif (key := self._units.get(record)) in self._recorded and key not in self._loaded:
            unit = self._recorded[cast("str", key)]
            if unit.seq == record and unit.prelude is not None:
                self.read(cast("str", key))
            found = self._objects.get(reference, GONE)
        if found is not GONE:
            self._objects[reference] = found
        return found

    def find(self, reference: Reference) -> Any:
        """The same, for an answer: a binding holds the object from here on."""
        found = self.look_up(reference)
        if found is not GONE:
            self._taken[id(found)] = found
        return found

    def loaded(self, reference: Reference) -> Any:
        """The object of a name if nothing has to be read or made for it."""
        return self._objects.get(reference)

    def is_given(self, reference: Reference, item: Any) -> bool:
        """A line that replays has the object of the name. False when a state that came before it
        had to make another one."""
        return self._objects.setdefault(reference, item) is item

    def _known(self, reference: Reference, kind: type | None) -> Any:
        """The object of a name in a value's state. ``kind``: its class, where the state holds its
        contents too, so one that this attempt does not have can be made."""
        found = self.look_up(reference)
        if kind is None and found is GONE:
            raise Unrecordable(f"a recorded value holds an object that is not there {reference}")
        if kind is None or type(found) is kind:
            return found
        made = self._objects[reference] = made_empty(kind)
        return made

    def _like(self, reference: Reference, copy: Any) -> Any:
        """The same for an object of a class that makes its objects itself. One that cannot get the
        contents of the ``copy`` gives way to that."""
        found = self.look_up(reference)
        if found is not GONE and fits(found, copy):
            return found
        if found is not GONE:
            self._replaced[id(found)] = found
        self._objects[reference] = copy
        return copy

    def replaced(self) -> dict[int, Any]:
        """The objects of this attempt that copies took the place of, since this was asked."""
        found, self._replaced = self._replaced, {}
        return found

    def is_taken(self, item: Any) -> bool:
        return id(item) in self._taken


@dataclass
class _Table:
    """The objects in a record of values that go by their names (``name_of``: by an id)."""

    name_of: Callable[[int], Reference | None]
    in_parts: dict[int, tuple[Reference, Any]] = field(default_factory=dict)
    whole: dict[int, tuple[Reference, Any]] = field(default_factory=dict)
    mentions: dict[int, tuple[Reference, Any]] = field(default_factory=dict)
    new: dict[int, Any] = field(default_factory=dict)
    parts: list[Any] = field(default_factory=list)

    @property
    def named(self) -> Named:
        return {**self.in_parts, **self.whole}

    def add(self, look: Look) -> list[int]:
        """What a value shows. Returns the objects that get contents, by their ids."""
        given = []
        for ident, (number, item) in look.met.items():
            if not is_changeable(type(item)):
                continue
            name = self.name_of(ident)
            if name is None:
                self.new[ident] = item
            elif ident in look.stops:
                self.mentions[ident] = name, item
            else:
                given.append(ident)
                if ident not in self.in_parts and ident not in self.whole:
                    self._give(name, item, look.parts[number])
        return given

    def add_lost(self, objects: Mapping[int, Any]) -> list[int]:
        for ident, item in objects.items():
            if ident not in self.in_parts and ident not in self.whole:
                self._give(cast("Reference", self.name_of(ident)), item)
        return list(objects)

    def _give(self, name: Reference, item: Any, parts: Any = None) -> None:
        if comes_in_parts(type(item)):
            self.in_parts[id(item)] = name, item
            self.parts.append(taker(type(item))(item) if parts is None else parts)
        else:
            self.whole[id(item)] = name, item

    def only_mentioned(self) -> list[tuple[Reference, Any]]:
        """Values that others hold, and that have no state in the record."""
        named = self.named
        return [mention for ident, mention in self.mentions.items() if ident not in named]

    def positions(self, idents: list[int]) -> Sequence[int] | None:
        """Where these are among the given ones. None for all of them."""
        if len(idents) == len(self.in_parts) + len(self.whole):
            return None
        at = {ident: number for number, ident in enumerate((*self.in_parts, *self.whole))}
        return [at[ident] for ident in idents]


def can_be_named(value: Any) -> bool:
    """Whether it matters which object a value of a prelude is, and it has no name of its own."""
    fixed = type(value) in ATOMS or is_definition(value)
    return not fixed and is_changeable(type(value))


def give_all(given: Iterable[tuple[Any, Any, dict[str, Any] | None]]) -> list[Any]:
    """Give each object its contents (its parts, or a copy that has them), and the plain data that
    its class leaves out. Returns those that cannot get them."""
    first, late = [], []
    for each in given:
        # What finds its items by their hashes comes last: a hash can depend on what these hold.
        (late if isinstance(each[0], (dict, set)) else first).append(each)
    return [item for item, own, data in (*first, *late) if not _gets(item, own, data)]


def _gets(item: Any, own: Any, data: dict[str, Any] | None) -> bool:
    if comes_in_parts(type(item)):
        return give(item, own, data)
    return fill(item, own, data)


def _own(look: Look) -> dict[int, tuple[int, Any]]:
    """The objects of a look that are the value's own, and can change."""
    return {
        ident: (number, item)
        for ident, (number, item) in look.met.items()
        if ident not in look.stops and is_changeable(type(item))
    }


def _leaving_out(items: Iterable[Any]) -> list[Any]:
    """Those whose classes have a say in what is written of them."""
    items = list(items)
    kinds = {kind for kind in set(map(type, items)) if isinstance(kind.__getstate__, FunctionType)}
    return [item for item in items if type(item) in kinds] if kinds else []


def _left_out(item: Any) -> dict[str, Any]:
    try:
        return left_out(item)
    except Waits:
        return {}
