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

- what a value lost: the unit's record, the value, and the object's number in what that lost;
- what a Python line was given by a binding, and another line that ran beside it changed, or was
  given while the first one was at work on it: the record of the line's start, the binding, and
  the number as above (:meth:`Known.adopt`).

A record of a value holds the own contents of every object in it (:mod:`~kedi_durable.tables`). A
resume gives these contents to the objects it has, and makes those that it does not have.
"""

from __future__ import annotations

import copy
import pickle
from collections.abc import Callable, Iterable, Mapping, Set
from dataclasses import dataclass
from typing import Any, cast

from . import codec
from .codec import Named, Reference
from .contents import Look, look, look_aside, taken_apart
from .objects import ATOMS, Waits, has_a_say, is_changeable, is_definition, left_out
from .reach import GONE, Name, is_adopted
from .store import RecordedUnit
from .tables import Assembly, Table, table


@dataclass(frozen=True)
class Answer:
    """What a unit gives the program, for its record. ``what`` names the unit in an error.
    ``changed``: the objects that it had by bindings of the program, and that hold something else
    now."""

    value: Any
    runtime: Any
    what: str
    changed: tuple[Any, ...] = ()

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
            return codec.write(self.value, self.runtime, known.defined, names)


Tables = dict[Name, list["Table | None"]]
"""What a record holds of each value: its state (None: the value is gone), and what it lost."""


@dataclass(eq=False)
class Lost:
    """Objects that a value showed, and no value shows now, though a binding can hold them: what
    becomes of them is in no value's state. ``mark``: of these, as the last record has them. (Code
    that runs around the unit that took them out can go on to change them.)"""

    name: Name
    items: list[Any]
    mark: Any = None


@dataclass(frozen=True)
class Given:
    """What values were given. ``tops``: what each name stands for, ``names``: those of the objects
    that got contents, ``lost``: the ones that no value shows, each time with the unit and the
    value, and ``replaced``: the objects of this attempt that others took the place of."""

    tops: dict[Name, Any]
    names: Named
    lost: list[tuple[str, Name, list[Any]]]
    replaced: list[Any]


class Known:
    """``recorded``: the run's units. ``owner`` gives the runtime of a module by its name."""

    def __init__(self, recorded: Mapping[str, RecordedUnit], owner: Callable[[str], Any]) -> None:
        self._recorded = recorded
        self._owner = owner
        self.names: Named = {}  # every object that a value shows now
        self.shown: Mapping[int, tuple[Name, ...]] = {}  # by which values
        self.defined: dict[int, tuple[Reference, Any]] = {}  # the preludes' classes and functions
        self._ids: dict[Name, set[int]] = {}  # what each value shows
        self._under: dict[Name, Set[int]] = {}  # those that only the look aside finds
        self._left: dict[int, dict[str, Any]] = {}  # what classes left out of the preludes' own
        self._taken: dict[int, Any] = {}  # those that a binding can hold: see `Lost`
        self.lost: dict[int, tuple[Reference, Any]] = {}  # the names of those: see `keep_lost`
        # What a resume finds the objects of records by:
        self._units = {unit.seq: key for key, unit in recorded.items()}
        self._starts = {unit.began: key for key, unit in recorded.items() if unit.began}
        self._objects: dict[Reference, Any] = {}
        self._made: dict[Name, Any] = {}  # the values as the preludes made them
        self._first: dict[Name, list[tuple[int, Any]]] = {}  # and what was in them
        self._looked_into: set[str] = set()  # see `look_up`

    def copy(self) -> Known:
        """The same, which goes on by itself."""
        other = copy.copy(self)
        for name, value in vars(self).items():
            if type(value) in (dict, set):
                setattr(other, name, value.copy())
        return other

    def recorded(self, key: str, seq: int) -> None:
        self._units[seq] = key

    def cut(self, seq: int) -> str | None:
        """The unit that started with that record and never ended."""
        key = self._units.get(seq, "")
        record = self._recorded.get(key)
        return key if record is not None and record.status == "started" else None

    def unit(self, seq: int) -> str:
        return self._units.get(seq, "a unit that is not in the run's records")

    def started(self, seq: int) -> str:
        """The unit that started with that record."""
        return self._starts.get(seq) or self.unit(seq)

    # The objects as they are --------------------------------------------------------------------

    def begin(self, values: dict[Name, Any]) -> None:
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
            for place, each in with_aside(name, found):
                self._first[place] = list(each.met.values())
                for ident, (number, item) in _own(each).items():
                    names.setdefault(ident, ((0, place, number), item))
        self.show(looks, names)

    def aside(self, name: Name, found: Look) -> Look:
        """The look at a value, with one at what its objects hold that their classes do not write."""
        if not any(map(has_a_say, found.kinds)):
            return found
        own = codec.Own(self.names, self.defined)
        under = set().union(*self._under.values())
        # An object that another value shows is that one's.
        into = {
            ident
            for ident in under
            if all(ident in self._under.get(name, ()) for name in self.shown.get(ident, ()))
        }
        return look_aside(found, self._owner(name[0]), own, self._left, into)

    def adopt(self, name: Name, record: int, place: Any, found: Look) -> Named:
        """What a binding holds is one of the values from here on. The look that a line had at it
        as it began, which that ``record`` tells of, gives its objects their names. Returns them."""
        names: dict[int, tuple[Reference, Any]] = {}
        for at, each in with_aside(place, found):
            for ident, (number, item) in _own(each).items():
                names.setdefault(ident, ((record, at, number), item))
        self.show({name: found}, names)
        return {ident: self.names[ident] for ident in names}

    def showing(self, name: Name) -> Set[int]:
        """The objects that the value shows, by their ids."""
        return self._ids.get(name, set())

    def forget(self, name: Name) -> None:
        """The value is none any more, and shows nothing."""
        self._ids.pop(name, None)
        self._under.pop(name, None)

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
                    new.append(names[ident])
        for ident in known.keys() - shown.keys():
            del known[ident]
            self._left.pop(ident, None)
            self._taken.pop(ident, None)
        for (record, *_), item in new:
            if record == 0 and has_a_say(type(item)):
                self._left[id(item)] = _left_out(item)
        # Others go on with the tables they were given: they compare two looks by them.
        self.names, self.shown = known, shown

    def show(self, looks: Mapping[Name, Look], names: Named) -> None:
        """The values are as these looks found them."""
        self._under |= {
            name: _own(found.aside).keys() if found.aside else set()
            for name, found in looks.items()
        }
        self.shows({n: _own(found).keys() | self._under[n] for n, found in looks.items()}, names)

    def fresh(self, found: Look) -> dict[int, tuple[int, Any]]:
        """The objects of a look that have no name yet, each with its number. (Those that only the
        look has which goes with it come after its own.)"""
        first = len(found.met)
        aside = _own(found.aside) if found.aside else {}
        after = {ident: (first + number, item) for ident, (number, item) in aside.items()}
        found_ = {**_own(found), **after}
        return {ident: at for ident, at in found_.items() if ident not in self.names}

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

    def _lost(self, looks: Mapping[Name, Look]) -> list[Lost]:
        """What the values lose, by what these looks found."""
        lost = []
        for name, found in looks.items():
            shown = self._ids.get(name, set())
            gone = (shown if is_adopted(name) else shown & self._taken.keys()) - found.ids
            items = [self.names[ident][1] for ident in gone if not self._is_shown(ident, looks)]
            if items:
                lost.append(Lost(name, items))
        return lost

    def _look_at_lost(
        self, lost: Iterable[Lost], looks: Mapping[Name, Look]
    ) -> dict[Name, tuple[list[Any], Look]]:
        """The objects by the values that lost them, each time with a look at them."""
        items: dict[Name, list[Any]] = {}
        for each in lost:
            items.setdefault(each.name, []).extend(each.items)
        if not items:
            return {}
        shown = {ident: at for ident, at in self.names.items() if self._is_shown(ident, looks)}
        own = codec.Own(shown, self.defined)
        return {
            name: (gone, self.aside(name, look(gone, self._owner(name[0]), own)))
            for name, gone in items.items()
        }

    def _is_shown(self, ident: int, looks: Mapping[Name, Look]) -> bool:
        """Whether a value shows the object, once they are as these looks found them."""
        return any(ident in found.ids for found in looks.values()) or any(
            name not in looks for name in self.shown.get(ident, ())
        )

    def changed_later(self, lost: Iterable[Lost], looks: Mapping[Name, Look]) -> list[Lost]:
        """Those that are not as the last record has them, for the next one. (What a value shows
        again is in its state.)"""
        changed = []
        for each in lost:
            before = each.mark
            items = [item for item in each.items if not self._is_shown(id(item), looks)]
            if len(items) < len(each.items):
                each.items, before = items, None
            if items:
                self._see_lost(each, looks)
                if each.mark != before:
                    changed.append(each)
        return changed

    def _see_lost(self, lost: Lost, looks: Mapping[Name, Look]) -> Look:
        ((_, found),) = self._look_at_lost([lost], looks).values()
        lost.mark = found.mark, found.aside and found.aside.mark
        return found

    def keep_lost(self, lost: Lost, names: Named) -> None:
        """A unit runs around the one that took these out of the value: they keep their names until
        it is over (:meth:`forget_lost`)."""
        for _, each in with_aside(lost.name, self._see_lost(lost, {})):
            self.lost.update((i, names[i]) for i in _own(each).keys() & names.keys())

    def forget_lost(self) -> None:
        self.lost.clear()

    def left_out_of(self, looks: Mapping[Name, Look]) -> dict[int, set[Name]]:
        """The values that were given these states show some objects no more, which another value
        does, or a binding can hold: the values, by the records that these are named by."""
        found: dict[int, set[Name]] = {}
        for name, look_at in looks.items():
            for ident in self._ids.get(name, set()) - look_at.ids:
                if ident in self._taken or self._is_shown(ident, looks):
                    found.setdefault(self.names[ident][0][0], set()).add(name)
        return found

    def let_go(self, items: Iterable[Any]) -> None:
        """No value shows these objects now, but bindings do: what these hold is held by a binding
        too."""
        self._taken.update(codec.held_in(codec.held_by([*items]), self.names))

    # Written ------------------------------------------------------------------------------------

    def write(
        self,
        record: int,
        values: Mapping[Name, Any],
        looks: Mapping[Name, Look],
        answer: Answer | None,
        fresh: Named,
        later: Iterable[Lost],
    ) -> tuple[Tables, list[Lost], Named]:
        """The states of the values for the record that comes next: for each a table, and one of what
        it lost (``later``: before, and it is not as it was then). Their new objects have their
        names then. ``fresh``: those that were there when the unit began, with the names that they
        get. Also: what the values lost now, and the new names."""
        now = self._lost(looks)
        lost = self._look_at_lost([*now, *later], looks)
        apart: list[tuple[Name, Any, Look]] = [
            (name, name, looks[name] if looks[name].written else self._apart(name, value))
            for name, value in values.items()
            if value is not GONE
        ]
        apart += [(name, ("lost", *name), found) for name, (_, found) in lost.items()]
        roots = {id(items) for items, _ in lost.values()}
        new: dict[int, tuple[Reference, Any]] = {}
        for place, found in (each for _, *at in apart for each in with_aside(*at)):
            for ident in found.met.keys() - self.names.keys() - found.stops - new.keys() - roots:
                number, item = found.met[ident]
                if not is_changeable(type(item)):
                    continue
                name = None if answer is None else answer.named(record, ident)
                for known in (self.lost, fresh):
                    name = known[ident][0] if ident in known else name
                if name is not None:
                    self._taken[ident] = item
                new[ident] = name or (record, place, number), item
        tables: Tables = {name: [None, None] for name in values}
        for name, place, found in apart:
            owner = self._owner(name[0])
            tables[name][place is not name] = table(found, owner, self.defined, self.names, new)
        self.show({name: looks[name] for name in values}, new)
        self.let_go(item for items, _ in lost.values() for item in items)
        return tables, now, new

    def _apart(self, name: Name, value: Any) -> Look:
        """A look at a value that is told from another without one."""
        return taken_apart(value, self._owner(name[0]), codec.Own(defined=self.defined))

    # Read -----------------------------------------------------------------------------------------

    def _tables(self, key: str) -> Tables:
        return pickle.loads(cast("bytes", self._recorded[key].prelude))[2]

    def give(self, steps: Iterable[tuple[str, Name, bool]]) -> Given:
        """Give the values what the records of units hold of them, in this order: (the unit, the
        value, whether it gets its state from there, and not only what it lost)."""
        assembly = Assembly(self.there, self.look_up, self._objects)
        read: dict[str, Tables] = {}
        whose: list[tuple[str, Name, bool]] = []
        tops: dict[Name, Any] = {}
        for key, name, is_state in steps:
            if key not in read:
                read[key] = self._tables(key)
            state, lost = read[key][name]
            if is_state:
                tops[name] = GONE
            for found, it_lost in ((lost, True), (state if is_state else None, False)):
                if found is not None:
                    assembly.add(found, self._owner(name[0]))
                    whose.append((key, name, it_lost))
        no_more = []
        for (key, name, it_lost), (value, _) in zip(whose, assembly.put_together()):
            if it_lost:
                no_more.append((key, name, value))
            else:
                tops[name] = value
        return Given(tops, assembly.names, no_more, [old for old, _ in assembly.replaced])

    def look_up(self, reference: Reference) -> Any:
        """The object of a name, or GONE."""
        found = self.there(reference)
        key = self._units.get(reference[0])
        if found is GONE and key in self._recorded and key not in self._looked_into:
            unit = self._recorded[cast("str", key)]
            if unit.seq == reference[0] and unit.prelude is not None:
                self._looked_into.add(cast("str", key))
                self._make(cast("str", key))
                found = self.there(reference)
        return found

    def there(self, reference: Reference) -> Any:
        """The same, of what this attempt has."""
        found = self._objects.get(reference, GONE)
        if found is not GONE or reference[0] != 0:
            return found
        _, place, number = reference
        inside = self._first.get(place)
        if inside is None:
            found = self._made.get(place, GONE)
        elif number < len(inside):
            found = inside[number][1]
        if found is not GONE:
            self._objects[reference] = found
        return found

    def _make(self, key: str) -> None:
        """Make the objects of a record that this attempt does not have, as they were then."""
        assembly = Assembly(self.there, self.look_up, self._objects)
        for name, tables in self._tables(key).items():
            for found in filter(None, tables):
                assembly.add(found, self._owner(name[0]), only_new=True)
        assembly.put_together()

    def find(self, reference: Reference) -> Any:
        """The object of a name, for an answer: a binding holds it from here on."""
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

    def is_taken(self, item: Any) -> bool:
        return id(item) in self._taken


def can_be_named(value: Any) -> bool:
    """Whether it matters which object a value of a prelude is, and it has no name of its own."""
    fixed = type(value) in ATOMS or is_definition(value)
    return not fixed and is_changeable(type(value))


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


def with_aside(place: Any, found: Look) -> list[tuple[Any, Look]]:
    """The look, and the one that goes with it, each with where its new objects are."""
    return [(place, found), *([(("aside", *place), found.aside)] if found.aside else [])]


def _left_out(item: Any) -> dict[str, Any]:
    try:
        return left_out(item)
    except Waits:
        return {}
