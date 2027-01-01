"""What a Python line of the program does to the program's bindings, and how its record does it
again on a resume, without running the line.

A line is given the objects that the bindings it names hold, with all that is in them. Its record
has the own contents of each object that it changed, and names an object that it was given by the
binding, and its number in what that held as the line started. So on a resume the objects that are
there get the changes, and whatever else holds one of them (an outer list that holds a loop's
value) sees these, as it did the first time.

Two lines that run at the same time can be given one object. Once one of them ends that changed it,
the binding's value is recorded as a prelude's is (:mod:`kedi_durable.prelude`), and what the lines
say of it is only which objects they were given. A line that began after another one can have found
a part there of what that one did. No record holds such a state of the binding, so the line's look
stops at the objects that the other one has: it says which ones these are, and not what was in them.
Where the program reads one of them next, the value is recorded as if the line had changed it.

A binding can hold an answer (``[w: Weather] << ...``): what counts is the answer, once it has
come, and not the promise the program was given for it.
"""

from __future__ import annotations

import hashlib
import pickle
from collections.abc import Callable, Iterable, Iterator, Mapping, Set
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, cast

from kedi.promise import KediPromise, force

from . import codec, contents
from .codec import Named, Reference
from .contents import Look, look, look_again, look_aside, taken_apart
from .engine import DurableRun
from .errors import Divergence, Unrecordable
from .known import Answer, Known, can_be_named, with_aside
from .objects import ATOMS, has_a_say, holds_the_same, is_changeable, taker
from .reach import GONE
from .store import RecordedUnit
from .tables import Assembly, table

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


_statement: ContextVar[Statement | None] = ContextVar("kedi_durable_statement", default=None)


class Statement:
    """A statement that runs a line, and gives its value to a binding then: what comes after the
    line finds the value there only once the statement is over."""

    def __init__(self, frames: tuple[Any, ...]) -> None:
        self._frames = frames
        self._waits: Callable[[], None] | None = None

    @contextmanager
    def running(self) -> Iterator[None]:
        _goes_on()
        token = _statement.set(self)
        try:
            yield
        finally:
            _statement.reset(token)
            self._is_told()

    def _is_told(self) -> None:
        if self._waits is not None:
            self._waits()
            self._waits = None

    def ended(self, tell: Callable[[], None]) -> None:
        """Its line ended: ``tell`` those that wait for it, once they can go on."""
        self._waits = tell


def statement_of(python: Any) -> Statement | None:
    """The statement that gives the value of this line to a binding, if one does."""
    _goes_on()
    statement = _statement.get()
    return statement if statement and statement._frames == python.frames[:-1] else None


def _goes_on() -> None:
    """More of the program runs in the statement whose line ended (a type of the program that
    checks the value): that can wait for the line, and must not wait for the statement."""
    statement = _statement.get()
    if statement is not None:
        statement._is_told()


def assigned(owner: dict[str, Any], name: str, previous: Any) -> None:
    """A binding of ``owner`` was assigned a value in place of ``previous``, by the line that runs
    here, if one does."""
    line = _running.get()
    if line is not None:
        line.assigns(owner, name, previous)


def _place(binding: str) -> tuple[str, None]:
    """Where a line was given an object, for its name (:data:`~kedi_durable.codec.Reference`). (A
    place in a prelude's value ends in the name of that.)"""
    return binding, None


EARLIER = -3
"""In the place of a record in the name of an object: it is in a look at another binding, which was
there before this one, by the number that it has there."""


def _with_those_of(own: codec.Own, looks: Iterable[tuple[Any, Look]]) -> codec.Own:
    """``own``, and the objects of these looks, each with the place that it is a look at."""
    names = dict(own.names)
    for place, found in looks:
        for ident, (number, item) in found.met.items():
            if ident not in found.stops:
                names.setdefault(ident, ((EARLIER, place, number), item))
    return replace(own, names=names)


def _is_given(reference: Reference, record: int) -> bool:
    return reference[0] == record and isinstance(reference[1], tuple) and reference[1][-1] is None


def read_by(python: Any, is_secret: Callable[[Any], bool]) -> dict[str, str]:
    """The texts and numbers that the line reads, each by its fingerprint. (What can change, a line
    was given by a unit, whose record has it, or by a prelude.)"""
    held = ((n, codec.settled(v)) for n, v in python.bindings().items() if n in python.names())
    return {
        name: cast("str", contents.state(value, python.runtime))
        for name, value in held
        if type(value) in ATOMS and not is_secret(value)
    }


def assigns(record: RecordedUnit) -> Set[str]:
    """The bindings that a line gave another value, as far as its record tells."""
    found = pickle.loads(cast("bytes", record.payload))[0] if record.payload else {}
    return {name for name, (_, did, *_) in found.items() if did == "assigned"}


@dataclass(frozen=True)
class _LineAnswer(Answer):
    """What a line did. ``looks``: what the bindings it was given held, by their names, and
    ``others``: the names of those it was not, by the ids of what they hold. ``after``: the
    bindings that a look at another one goes by (see :meth:`Watch.meets`). ``assigned``: the
    fingerprint of what each binding that it assigned held before, where that can be told.
    ``moved``: the bindings that something beside the line gave another value while it ran.
    ``called``: the names that units beside the line gave to what it was given, by their ids.
    ``adopted``: see :meth:`adopts`. ``stops``: see :meth:`stops_at`, which looks at what was
    ``held`` again. ``atoms``: see :func:`read_by`."""

    looks: dict[str, Look] = field(default_factory=dict)
    others: Mapping[int, str] = field(default_factory=dict)
    after: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    assigned: Mapping[str, str] = field(default_factory=dict)
    moved: Set[str] = frozenset()
    called: tuple[Named, ...] = ()
    held: Mapping[str, Any] = field(default_factory=dict)
    own: codec.Own = codec.NOTHING
    adopted: Set[int] = frozenset()
    stops: Named = field(default_factory=dict)
    atoms: Mapping[str, str] = field(default_factory=dict)

    @property
    def changes(self) -> bool:
        return bool(self.changed or self.value["rebound"])

    @property
    def read(self) -> list[Any]:
        """What the program reads next. (What the line itself gave a binding, other lines read.)"""
        return [value for what, value in self.value.items() if what != "rebound"]

    def adopts(self, adopted: Set[int]) -> _LineAnswer:
        """The same, when these objects are of values that bindings hold, by their ids: the states
        of these say what is in them."""
        return replace(self, adopted=adopted)

    def stops_at(self, names: Named) -> _LineAnswer:
        """The same, with looks at the bindings that stop at these objects: lines beside this one
        were at work on them as it began."""
        own = replace(self.own, names={**self.own.names, **names})
        looks: dict[str, Look] = {}
        for name, found in self.looks.items():
            after = self.after.get(name, ())
            changed = any(looks[other] is not self.looks[other] for other in after)
            if changed or not (found.ids - found.stops).isdisjoint(names):
                earlier = [each for n in after for each in with_aside(_place(n), looks[n])]
                known = _with_those_of(own, earlier) if after else own
                found = look_again(self.held[name], self.runtime, known, self.looks.values())
            looks[name] = found
        return replace(self, looks=looks, stops=names)

    def named(self, record: int, ident: int) -> Reference | None:
        """The name of an object that the line was given: by its binding, or as the line beside this
        one has it."""
        if ident in self.stops:
            return self.stops[ident][0]
        for met, place in self._places:
            if ident in met:
                return record, place, met[ident][0]
        return (record, _place(self.others[ident]), 0) if ident in self.others else None

    @cached_property
    def _places(self) -> list[tuple[Mapping[int, tuple[int, Any]], Any]]:
        looks = (with_aside(_place(binding), found) for binding, found in self.looks.items())
        return [(found.met, place) for each in looks for place, found in each]

    def written(self, known: Known, record: int, before: Named) -> bytes:
        """The fingerprints of what the bindings must hold when this is done again, the objects of
        theirs that the preludes' values have now or had while the line ran, and a table of what the
        line did: its value, and the objects that it changed (but those of adopted values)."""
        names, places = known.names, self._places

        def named(ident: int, item: Any) -> tuple[Reference, Any]:
            found = names.get(ident) or before.get(ident)
            return found or (cast("Reference", self.named(record, ident)), item)

        with codec.unrecordable(self.what):
            tables = names, before, self.others, *(met for met, _ in places)
            changed = {id(item): item for item in self.changed if id(item) not in self.adopted}
            root = [self.value, *changed.values()]
            held = codec.held_in(codec.held_by(root), *tables)
            theirs = {ident: named(ident, item) for ident, item in held.items()}
            own = {ident: theirs[ident] for ident in theirs.keys() - changed.keys()}
            found = taken_apart(root, self.runtime, codec.Own(own, known.defined))
            if any(map(has_a_say, found.kinds)):  # they can hold what they do not write
                all_named = {i: named(i, None) for i in set().union(*tables) - changed.keys()}
                found = look_aside(found, self.runtime, codec.Own(all_named, known.defined))
                aside = found.aside or found
                more = {i: aside.met[i][1] for i in aside.stops - found.met.keys()}
                held |= more
                theirs |= {ident: named(ident, item) for ident, item in more.items()}
            known.takes(held)
            theirs |= {ident: named(ident, item) for ident, item in changed.items()}
            done = table(found, self.runtime, known.defined, theirs)
        kept = dict.fromkeys(
            each
            for given in (*self.called, names, before)
            for each in _called(given, self.looks, self.stops.keys())
        )
        used = {name[1] for name, _ in theirs.values() if _is_given(name, record)}
        used |= {place for _, place, _ in kept}
        called = codec.in_runs(each[0] for each in kept)
        where = codec.in_runs((0, place, number) for _, place, number in kept)
        return pickle.dumps((self._expected(used), (called, where), done, self.atoms))

    def _expected(self, used: Set[Any]) -> _Expected:
        """What the bindings must hold when this is done again, whose objects are named by these
        places, or that the line assigned."""
        did: dict[str, str | None] = dict.fromkeys((place[-2] for place in used), "changed")
        did |= dict.fromkeys(self.assigned, "assigned")
        for name in reversed(self.looks):
            if name in did:
                did = dict.fromkeys(self.after.get(name, ())) | did
        aside = {place[-2] for place in used if len(place) > 2}
        expected = {
            name: (
                mark := contents.fingerprint(found.mark),
                did[name] if mark else None,
                _shape(found) if name in aside else None,
                self.after.get(name, ()),
                name in self.moved,
                self._stops_in(found),
            )
            for name, found in self.looks.items()
            if name in did
        }
        others = {
            name: (mark, "assigned", None, (), name in self.moved, ())
            for name, mark in self.assigned.items()
            if name not in expected
        }
        return expected | others

    def _stops_in(self, found: Look) -> tuple[tuple[Reference, int | None], ...]:
        """The names at which a look stopped, but for those that the preludes' objects have, each
        with the number of the object in the look (None: in the one that goes with it)."""
        at: dict[int, int | None] = {i: found.met[i][0] for i in found.met if i in found.stops}
        if found.aside is not None:
            at = dict.fromkeys(i for i in found.aside.met if i in found.aside.stops) | at
        return tuple((self.stops[i][0], number) for i, number in at.items() if i in self.stops)


_Stops = tuple[tuple[Reference, int | None], ...]
_Expected = dict[str, tuple[str | None, str | None, str | None, tuple[str, ...], bool, _Stops]]
"""For each binding: the fingerprint of what it held as the line began, what the line did to it
("changed" or "assigned"; None: that cannot be told, and it need not hold the same again), the shape
of what the classes in it leave out, if the line used that, the bindings that the look at it goes
by, whether something beside the line gave it another value before the line ended, and the names of
the objects that the look stopped at, with their numbers in it."""


def _called(
    names: Named, looks: Mapping[str, Look], stops: Set[int]
) -> Iterator[tuple[Reference, Any, int]]:
    """The names of the objects in the looks at some bindings, each with where the object is. (Of
    those that the looks stopped at only these ``stops``: the others are the preludes'.)"""
    for binding, look_at in list(looks.items()):
        for place, each in with_aside(_place(binding), look_at):
            met = (each.met.keys() & names.keys()) - (each.stops - stops)
            for number, ident in sorted((each.met[ident][0], ident) for ident in met):
                yield names[ident][0], place, number


def _shape(found: Look) -> str | None:
    """Tells whether the numbers of what the classes in a value leave out are those of another
    look."""
    if found.aside is None or found.aside.written is None:
        return None
    return contents.fingerprint(hashlib.sha256(found.aside.written[0]).digest())


@dataclass(frozen=True)
class _Given:
    """What a line gave a binding of ``owner`` last, and whether something beside the line had given
    it another value by then."""

    owner: Mapping[str, Any]
    value: Any
    moved: bool

    def holds(self, name: str, value: Any) -> bool:
        return dict.get(cast("dict[str, Any]", self.owner), name) is value


class Watch:
    """The bindings one Python line can change, as they were before it ran. A binding can be an
    object of a prelude's value, or hold one (``own``): what becomes of that is no change of the
    binding (see :mod:`kedi_durable.prelude`)."""

    def __init__(
        self, python: Any, own: codec.Own = codec.NOTHING, *, atoms: Mapping[str, str] = {}
    ) -> None:
        self._python = python
        self._atoms = atoms
        self.runtime = self._runtime = python.runtime
        self._own = own
        self._before: dict[str, Any] = python.bindings()
        self._held = {name: codec.settled(value) for name, value in self._before.items()}
        self._holding = {
            id(value): name
            for name, value in reversed(self._held.items())
            if id(value) not in own.names and type(value) not in ATOMS
        }
        self._others = {
            ident: name for ident, name in self._holding.items() if can_be_named(self._held[name])
        }
        self._looks: dict[str, Look] = {}
        self.ids: Set[int] = frozenset()  # all that the line was given
        self._after: dict[str, tuple[str, ...]] = {}
        for name in sorted(python.names() & self._held.keys()):
            self._meet(name, own)
        self._named = dict(self._looks)
        self._called: list[Named] = []
        self._ends: dict[int, Look] = {}
        self._given: dict[str, dict[int, _Given]] = {}  # what the line assigned, by the owner
        self._outer = _running.get()
        self._tell_outer()

    def _meet(self, name: str, own: codec.Own) -> None:
        value = self._held[name]
        if type(value) in ATOMS or id(value) in own.names or name in self._looks:
            return
        same = (found for other, found in self._looks.items() if self._held[other] is value)
        self._looks[name] = next(same, None) or _look(value, self._runtime, own)
        self.ids = self.ids | self._looks[name].ids

    def _tell_outer(self) -> None:
        if self._outer is not None:
            self._outer.meets([self._held[name] for name in self._looks])

    def meets(self, values: list[Any]) -> None:
        """A line inside this one starts, and is given the values: those that a binding of this one
        holds are its own too. What it was given of them before can have changed, so the look at
        them does not go into that."""
        for name in [self._holding[id(value)] for value in values if id(value) in self._holding]:
            if name not in self._looks:
                before = {name: with_aside(_place(name), at) for name, at in self._looks.items()}
                own = _with_those_of(self._own, (each for at in before.values() for each in at))
                self._meet(name, own)
                stops = self._looks[name].stops if name in self._looks else frozenset()
                self._after[name] = tuple(
                    other
                    for other, at in before.items()
                    if any(stops & (each.met.keys() - each.stops) for _, each in at)
                )
        if self._outer is not None:
            self._outer.meets(values)

    def named(self, names: Named) -> None:
        """A unit that ended while the line runs gave these objects their names."""
        self._called.append({ident: names[ident] for ident in self.ids & names.keys()})

    def work_in(self, gives: list[Any], other: Watch) -> list[Any]:
        """What this line has changed by now, if another one that ended ``gives`` the program some
        of that, or what this one put there."""
        looks = [each for found in list(self._looks.values()) for _, each in with_aside((), found)]
        theirs = [other.ids, *(found.ids for found in other._ends.values())]
        if not (any(map(self.has, theirs)) or codec.held_in(gives, *(at.met for at in looks))):
            return []
        changed: dict[int, Any] = {}
        there: set[int] = set()
        for name, was in list(self._looks.items()):
            now = _look(self._held[name], self._runtime, self._own)
            changed |= _changed(was, now, self._runtime, self._own)
            there |= now.ids
        put_there = dict.fromkeys(there - self.ids) if changed else {}
        return [*changed.values()] if codec.held_in(gives, changed, put_there) else []

    def work_before(self, other: Watch, start: int) -> Named:
        """What another line was given too, if this one was at work on some of it as that one began:
        by the names that the record of this one's ``start`` gives the objects."""
        given = [*self._looks.items()] if self.has(other.ids) else []
        theirs = [each for at in list(other._looks.values()) for _, each in with_aside((), at)]
        names: dict[int, tuple[Reference, Any]] = {}
        was_at_work = False
        for name, found in given:
            for place, mine in with_aside(_place(name), found):
                for each in theirs:
                    both = (mine.met.keys() - mine.stops) & (each.met.keys() - each.stops)
                    for ident in both:
                        number, item = mine.met[ident]
                        names.setdefault(ident, ((start, place, number), item))
                    was_at_work = was_at_work or not _hold_the_same(mine, each, both)
        return names if was_at_work else {}

    def bindings(self) -> Iterator[tuple[Set[int], list[tuple[str, Any, Look]]]]:
        """The objects (their ids) that each binding gave the line, with what that held, and the
        look at it as the line began; before it, those that the look goes by."""
        for name, found in list(self._looks.items()):
            looks = (each for _, each in with_aside((), found))
            given = set().union(*(each.met.keys() - each.stops for each in looks))
            names = (*self._after.get(name, ()), name)
            yield given, [(each, self._held[each], self._looks[each]) for each in names]

    def has(self, objects: Set[int]) -> bool:
        """Whether the line was given one of these objects (by their ids)."""
        return not self.ids.isdisjoint(objects)

    def assigns(self, owner: dict[str, Any], name: str, previous: Any) -> None:
        """The line, or code that it called, gave a binding of ``owner`` another value."""
        given = self._given.setdefault(name, {})
        before = given.get(id(owner)) or _Given(owner, self._before.get(name), False)
        moved = before.moved or previous is not before.value
        given[id(owner)] = _Given(owner, dict.get(owner, name), moved)
        if self._outer is not None:
            self._outer.assigns(owner, name, previous)

    def _assignments(self) -> tuple[dict[str, Any], Set[str]]:
        """The bindings that hold what the line, or code that it called, assigned them, and those
        that something beside it gave another value since it began."""
        rebound, moved = {}, set()
        for name, value in self._python.bindings().items():
            here = [each for each in self._given.get(name, {}).values() if each.holds(name, value)]
            mine = any(each.value is value for each in here)
            beside = any(each.moved for each in here)
            stays = name in self._before and self._before[name] is value
            if mine and (beside or not stays):
                rebound[name] = codec.settled(value)
            if name in self._before and (beside or not (mine or stays)):
                moved.add(name)
        return rebound, moved

    def found(self) -> dict[int, Look]:
        """Looks at the objects the line names, by their ids, as they were."""
        return {id(self._held[name]): found for name, found in self._named.items()}

    def left(self) -> dict[int, Look]:
        """The line is over: the same, as it left them."""
        return {id(self._held[name]): self._end(self._held[name]) for name in self._named}

    def _end(self, value: Any) -> Look:
        if id(value) not in self._ends:
            self._ends[id(value)] = _look(value, self._runtime, self._own)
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
        another object, and the objects it changed in place. What lines inside it (Python in a
        procedure it called) did is there too."""
        with codec.unrecordable(what):
            (rebound, moved), changed = self._assignments(), self._changed()
            value = {"rebound": rebound, "result": result, **more}
            codec.settle([value, *changed])
        return _LineAnswer(
            value,
            self._runtime,
            what,
            tuple(changed),
            dict(self._looks),
            self._others,
            dict(self._after),
            self._assigned(rebound.keys() & self._before.keys()),
            moved,
            tuple(self._called),
            self._held,
            self._own,
            atoms=self._atoms,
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

    def _changed(self) -> list[Any]:
        """The objects the line was given that hold something else now: also those that no binding
        holds any more."""
        changed: dict[int, Any] = {}
        for name, was in self._looks.items():
            changed |= _changed(was, self._end(self._held[name]), self._runtime, self._own)
        return [*changed.values()]


def _look(value: Any, runtime: Any, own: codec.Own) -> Look:
    return look_aside(look(value, runtime, own), runtime, own)


def _changed(was: Look, now: Look, runtime: Any, own: codec.Own) -> dict[int, Any]:
    """The objects of one look that hold something else in another one, by their ids."""
    changed: dict[int, Any] = {}
    _add_changed(changed, was, now)
    if was.aside is not None:
        _add_changed(changed, was.aside, now.aside or Look(None))
        gone = [row[0] for ident, row in was.rows.items() if ident not in now.rows]
        rows = {**now.rows, **(_look(gone, runtime, own).rows if gone else {})}
        for ident, row in was.rows.items():
            if ident not in rows or not holds_the_same(tuple, row, rows[ident]):
                changed[ident] = row[0]
    return changed


def _hold_the_same(one: Look, other: Look, objects: Set[int]) -> bool:
    """Whether two looks found the same in these objects, which both of them have."""
    if isinstance(one.mark, bytes) and one.mark == other.mark and [*one.met] == [*other.met]:
        return True
    return all(
        holds_the_same(type(item), one.parts[number], other.parts[other.met[ident][0]])
        for ident in objects
        for number, item in [one.met[ident]]
    )


def _add_changed(changed: dict[int, Any], was: Look, now: Look) -> None:
    if isinstance(was.mark, bytes) and was.mark == now.mark and [*was.met] == [*now.met]:
        return
    for ident, (number, item) in was.met.items():
        if ident in was.stops or ident in changed or not is_changeable(type(item)):
            continue
        here = ident in now.met and ident not in now.stops
        parts = now.parts[now.met[ident][0]] if here else taker(type(item))(item)
        if not holds_the_same(type(item), was.parts[number], parts):
            changed[ident] = item


class Replay:
    """A line's record, done to the program's bindings again. ``own``: see :class:`Watch`.
    ``given``: the objects that the line put into the preludes' values, by their names (or
    :data:`~kedi_durable.reach.GONE`, where it cannot be told which object it is). ``began``: the
    same, where the line began, if other units ended before it did. What it was given is told
    there, and here only that nobody but the preludes' values changed that. A binding that held
    something else by the end of the line in the first attempt too counts as what it was there.
    ``atoms``: see :func:`read_by`.
    ``late``: units that come after the line went on without it, and what they did to the bindings
    is there now. ``find`` gives the object of a name, or GONE, and ``cut`` tells of a unit that
    started with a record and never ended."""

    def __init__(
        self,
        python: Any,
        record: RecordedUnit,
        own: codec.Own = codec.NOTHING,
        began: Replay | None = None,
        *,
        late: bool = False,
        find: Callable[[Reference], Any] = lambda reference: GONE,
        cut: Callable[[int], str | None] = lambda record: None,
    ) -> None:
        self._python = python
        self._runtime = python.runtime
        self._own = own
        self._seq = record.seq
        # (The line can have found a part there of what one beside it did, which has ended here.)
        self._began = began if began is not None and began._strayed is None else None
        self._found: _Expected
        self._found, kept, self._done, self.atoms = pickle.loads(record.payload)  # type: ignore[arg-type]
        raw = python.bindings()
        _wait(raw[name] for name in self._found.keys() & raw.keys())  # that had come by then
        self._now = {name: codec.settled(value) for name, value in raw.items()}
        self._held = dict(self._now)
        if self._began is not None and not late:
            moved = {name for name, (*_, moves, _) in self._found.items() if moves}
            self._held |= {n: self._began._held[n] for n in moved & self._began._held.keys()}
        self._looks: dict[str, Look] = {}
        self._owns: dict[str, codec.Own] = {}  # the names that each of them goes by
        self._gone: dict[str, Reference] = {}  # and one of them that nothing here has
        for name, (*_, after, _, stops) in self._found.items():
            if name in self._held and type(self._held[name]) not in ATOMS:
                known = own
                for at, number in stops:
                    item = find(at)
                    if item is GONE and number is not None and cut(at[0]) is None:
                        item = self._numbered(name, number, known)
                    if item is GONE:
                        self._gone[name] = at
                    else:
                        known = replace(known, names={**known.names, id(item): (at, item)})
                if after:
                    looks = [(n, self._looks[n]) for n in after if n in self._looks]
                    earlier = [each for n, found in looks for each in with_aside(_place(n), found)]
                    known = _with_those_of(known, earlier)
                self._owns[name] = known
                self._looks[name] = _look(self._held[name], self._runtime, known)
        self._inside: dict[str, dict[Any, list[Any]]] = {}  # the objects of each, by numbers
        self.given: tuple[tuple[Reference, Any], ...] = ()
        # A binding that does not hold what it held when the line ran:
        self._strayed = self._changed_since(self._began) if self._began else self._differs()
        if self._strayed is None:
            names, places = map(codec.from_runs, kept)
            self.given = tuple((n, self._object(*at)) for n, (_, *at) in zip(names, places))
        outer = _running.get()
        if outer is not None:
            outer.meets([self._held[name] for name in self._looks])

    def _numbered(self, name: str, number: int, own: codec.Own) -> Any:
        """The object of that number in a look at a binding. (The look goes into it here; what comes
        before it has the numbers that it had when the look stopped there.)"""
        met = _look(self._held[name], self._runtime, own).met.values()
        return next((item for at, item in met if at == number), GONE)

    def _object(self, place: Any, number: int) -> Any:
        """An object the line was given. (Or :data:`~kedi_durable.reach.GONE`: see ``given``.)"""
        binding = place[-2]
        if self._began is not None:
            return self._began._object(place, number)
        if binding not in self._looks:
            return self._held.get(binding, GONE)
        if binding not in self._inside:
            looks = with_aside(_place(binding), self._looks[binding])
            self._inside[binding] = {at: [i for _, i in found.met.values()] for at, found in looks}
        items = self._inside[binding].get(place, [])
        return items[number] if number < len(items) else GONE

    def _differs(self) -> str | None:
        """A binding that is not as the record says."""
        return next((n for n, at in self._found.items() if at[1] and not self._is_as(n)), None)

    def _is_as(self, name: str) -> bool:
        """Whether the binding is as the record says. (It says nothing of one with something in it
        that pickle cannot write.)"""
        expected, _, aside, *_ = self._found[name]
        if name in self._looks:
            now = contents.fingerprint(self._looks[name].mark)
        else:
            here = name in self._held
            now = contents.state(self._held[name], self._runtime) if here else None
        as_it_was = expected is not None and now == expected
        return as_it_was and (aside is None or _shape(self._looks[name]) == aside)

    def _changed_since(self, began: Replay) -> str | None:
        """A binding that was as the record says where the line began, and changed since. (An object
        that a prelude's value shows by now, or an adopted one, has the state that the records give
        it there.)"""
        for name in (name for name, at in self._found.items() if at[1]):
            value = self._held.get(name, GONE)
            if value is not began._held.get(name, GONE):
                return name
            if name in began._looks:
                own = began._owns[name]
                now = _look(value, self._runtime, own)
                changed = _changed(began._looks[name], now, self._runtime, own)
                if changed.keys() - self._own.names.keys() - self._own.adopted:
                    return name
        return None

    def found(self) -> dict[int, Look]:
        return {id(self._held[name]): found for name, found in self._looks.items()}

    def left(self) -> dict[int, Look]:
        held = [self._held[name] for name in self._looks]
        return {id(value): look(value, self._runtime, self._own) for value in held}

    def astray(self, run: DurableRun, label: str) -> str | None:
        """Before a write, its value must be in the state the write found it in. This tells what
        is not, and why."""
        name = self._strayed
        if name is None:
            return None
        did = self._found[name][1]
        cut = run.preludes.cut(self._gone[name][0]) if name in self._gone else None
        if cut is not None:
            return (
                f"{label} {did} {name!r} while {cut} was at work on what that holds. The run "
                "ended before that line did, so no record has what it had done by then"
            )
        return (
            f"{label} {did} {name!r}, and on resume {name!r} is not in the state it {did} it "
            "from: units that write one value replayed in another order than they ran, or the "
            "value comes from something that is not recorded (the prelude) and differs now"
        )

    def apply(self, run: DurableRun, label: str) -> dict[str, Any]:
        """Make the writes. Returns the record: the line's ``result``, or its ``error``."""

        def find(reference: Reference) -> Any:
            if not _is_given(reference, self._seq):
                return run.preludes.find(reference)
            found = self._object(*reference[1:])
            if found is GONE:
                raise run.stop(
                    Divergence(
                        f"{label} used an object that {reference[1][-2]!r} held, and a line that "
                        "ran beside it had changed that by then: which object it was cannot be told"
                    )
                )
            return found

        def there(reference: Reference) -> Any:
            found = find(reference)
            return GONE if found is None else found

        assembly = Assembly(there, find, {})
        assembly.add(self._done, self._runtime)
        (((value, *_), _),) = assembly.put_together()
        self._python.rebind(value["rebound"], self._gives_way(run, assembly.replaced))
        return value

    def _gives_way(self, run: DurableRun, replaced: list[tuple[Any, Any]]) -> dict[str, Any]:
        """The bindings of what cannot change in place (an iterator), each with the object that
        takes its place."""
        rebound: dict[str, Any] = {}
        refused = []
        for old, copy in replaced:
            names = [name for name, value in self._now.items() if value is old]
            others = [value for value in self._now.values() if value is not old]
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
