"""The objects that the preludes' values are made of, by names that hold on every attempt.

A resume must have the same objects as the run it goes on with, not only equal values: a list and
the index of its items hold one object, and so does a binding that took it from there. The prelude
makes its objects again on every attempt, and a record makes the ones that a unit added. So each
object has a name (:data:`~kedi_durable.codec.Reference`), and a record holds that:

- what the prelude made: the value, and the object's number in it as the prelude left it;
- what a unit added: the record of the unit, and its number there;
- what a Python line was given and put into a value: the line's record, the binding, and its
  number in what that held as the line started;
- what a unit found in a value, put there by one that still runs around it: the unit's record, the
  value, and the object's number in what that held as the unit began.

A record of a value holds the own contents of every object in it that has a name, and in full what
is new. A resume gives these contents to the objects it has.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from types import FunctionType
from typing import Any, cast

from . import codec
from .codec import Named, Reference
from .contents import Look, look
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
)
from .reach import GONE, Name
from .store import RecordedUnit


@dataclass(frozen=True)
class Answer:
    """What a unit gives the program, for its record. ``what`` names the unit in an error."""

    value: Any
    runtime: Any
    what: str

    @property
    def changes(self) -> bool:
        """Whether the unit changed a binding of the program."""
        return False

    def named(self, record: int, ident: int) -> Reference | None:
        """The name of an object that the unit was given, in that record."""
        return None

    def written(self, known: Known, record: int, before: Named) -> bytes:
        """``before``: the names there were when the unit ended, and those of what the values lost
        since."""
        with codec.unrecordable(self.what):
            held = codec.held_in([self.value], known.names, before)
            known.takes(held)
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
        self._taken: dict[int, Any] = {}  # those that a binding can hold: see `_lost`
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
        looks = {name: found for name, found in looks.items() if isinstance(found.mark, bytes)}
        for name, found in looks.items():
            self._first[name] = list(found.met.values())
            for ident, (number, item) in _own(found).items():
                names.setdefault(ident, ((0, name, number), item))
        self.show(looks, names)

    def shows(self, values: Mapping[Name, Iterable[int]], names: Named) -> None:
        """The values show these objects now, by their ids. ``names``: those of the new ones."""
        changes = {}
        for name, met in values.items():
            met, before = set(met), self._ids.get(name, set())
            now = met & self.names.keys() | met & names.keys()
            if now != before:
                changes[name] = before, now
        if not changes:
            return
        known, shown, new = dict(self.names), dict(self.shown), []
        for name, (before, now) in changes.items():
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
            self._taken.pop(ident, None)
        for item in _leaving_out(new):
            self._left[id(item)] = _left_out(item)
        # Others go on with the tables they were given: they compare two looks by them.
        self.names, self.shown = known, shown

    def show(self, looks: Mapping[Name, Look], names: Named) -> None:
        """The values are as these looks found them."""
        self.shows({name: _own(found) for name, found in looks.items()}, names)

    def fresh(self, found: Look) -> dict[int, tuple[int, Any]]:
        """The objects of a look that have no name yet, each with its number."""
        return {ident: at for ident, at in _own(found).items() if ident not in self.names}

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
        """The objects that a unit's answer holds."""
        held = codec.held_in([answer.value], self.names)
        self.takes(held)
        return held

    def takes(self, held: Mapping[int, Any]) -> None:
        """A binding can hold these objects from here on."""
        self._taken.update((ident, held[ident]) for ident in held.keys() & self.names.keys())

    def _lost(self, looks: Mapping[Name, Look]) -> dict[Name, tuple[list[Any], Look]]:
        """The objects that a value showed, and no value shows now, though a binding can hold them:
        what became of them is in no value's state. By the values, each with a look at them."""

        gone = {
            name: self._ids.get(name, set()) - found.met.keys() & self._taken.keys()
            for name, found in looks.items()
        }
        lost = {
            name: [self._taken[ident] for ident in idents if not self._is_shown(ident, looks)]
            for name, idents in gone.items()
        }
        if not any(lost.values()):
            return {}
        names = {
            ident: named for ident, named in self.names.items() if self._is_shown(ident, looks)
        }
        own = codec.Own(names, self.defined)
        return {
            name: (items, look(items, self._owner(name[0]), own))
            for name, items in lost.items()
            if items
        }

    def _is_shown(self, ident: int, looks: Mapping[Name, Look]) -> bool:
        """Whether a value shows the object, once they are as these looks found them."""
        return any(n not in looks or ident in looks[n].met for n in self.shown[ident])

    def left_out_of(self, looks: Mapping[Name, Look]) -> dict[int, set[Name]]:
        """The values that were given these states show some objects no more, which another value
        does, or a binding can hold: the values, by the records that these are named by."""
        found: dict[int, set[Name]] = {}
        for name, look_at in looks.items():
            for ident in self._ids.get(name, set()) - look_at.met.keys():
                if ident in self._taken or self._is_shown(ident, looks):
                    found.setdefault(self.names[ident][0][0], set()).add(name)
        return found

    def let_go(self, items: Iterable[Any]) -> None:
        """No value shows these objects now, but bindings do: what these hold is held by a binding
        too."""
        self._taken.update(codec.held_in(codec.held_by([*items]), self.names))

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
        fresh: Named,
    ) -> tuple[dict[str, tuple[bytes, list[int]]], Set[Name], Named]:
        """The states of the values for the record that comes next, those of one module in one
        pickle: an object that two of them hold stays one. Its new objects have their names then.
        ``fresh``: those that were there when the unit began, with the names that they get.
        Also: which values lost an object (see :meth:`_lost`), and these names."""
        dumped, lost = {}, self._lost(looks)
        new: dict[int, tuple[Reference, Any]] = {}

        def named(ident: int) -> Reference | None:
            found = self.names.get(ident) or new.get(ident)
            if found is not None:
                return found[0]
            given = None if answer is None else answer.named(record, ident)
            return fresh[ident][0] if given is None and ident in fresh else given

        for module in dict.fromkeys(module for module, _ in values):
            mine = {name[1]: name for name in values if name[0] == module}
            table = _Table(named)
            shows = {key: table.add(looks[name].met, looks[name]) for key, name in mine.items()}
            loses = {}
            for key, name in mine.items():
                if name in lost:
                    items, found = lost[name]
                    inside = {i: at for i, at in found.met.items() if at[1] is not items}
                    loses[key] = table.add(inside, found)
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
                "lost": {key: table.positions(idents) for key, idents in loses.items()},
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
            of_bindings = {i: named for i, named in table.named.items() if i not in self.names}
            self._taken.update((ident, item) for ident, (_, item) in of_bindings.items())
            new |= of_bindings
            dumped[module] = written.data, [numbers[ident][0] for ident in added]
        self.show({name: looks[name] for name in values}, new)
        self.let_go(item for items, _ in lost.values() for item in items)
        return dumped, lost.keys(), new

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
        self._taken[id(item)] = item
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

    def add(self, met: Mapping[int, tuple[int, Any]], look: Look) -> list[int]:
        """These objects of a look. Returns those that get contents, by their ids."""
        given = []
        kinds = {type(item) for _, item in met.values()}
        parted = {kind: comes_in_parts(kind) for kind in kinds if is_changeable(kind)}
        for ident, (number, item) in met.items():
            if type(item) not in parted:
                continue
            name = self.name_of(ident)
            if name is None:
                self.new[ident] = item
            elif ident in look.stops:
                self.mentions[ident] = name, item
            else:
                given.append(ident)
                if ident in self.in_parts or ident in self.whole:
                    continue
                if parted[type(item)]:
                    self.in_parts[ident] = name, item
                    self.parts.append(look.parts[number])
                else:
                    self.whole[ident] = name, item
        return given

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


def _own(look: Look) -> Mapping[int, tuple[int, Any]]:
    """The objects of a look that are the value's own, and can change."""
    kinds = {type(item) for _, item in look.met.values()}
    fixed = {kind for kind in kinds if not is_changeable(kind)}
    if not fixed and not look.stops:
        return look.met
    return {
        ident: at
        for ident, at in look.met.items()
        if ident not in look.stops and type(at[1]) not in fixed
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
