"""What a run does to the values its preludes define, and how a resume has it again.

The prelude runs again on every attempt, so a list it defines starts empty again, while the units
that filled it replay from their records. So a unit's record also holds the state the unit leaves
such a value in, whether it is a Python line, a tool, a hook's or an approval's handler, or a
harness's turn, and a resume puts the states back as it reaches the units.

**A state is the whole value,** with the work of every unit recorded before. The states of a value
have an order, and it never goes back to an earlier one: tools that ran at the same time may
replay in any order. It is given to the objects that the value is made of
(:mod:`kedi_durable.known`), so whatever else holds one of these has it still. Values that hold an
object together change together.

**Before a record names an object in a value,** the value has a state in the records: what the
prelude makes of it can be another one in every attempt (random ids, the order of a set).

**Whose change it is.** A unit that ends looks for values that are not as the records hold them
(a line only where its code reaches: there are many, and they are short). A change it could not
make, and a unit that still runs could, is left to that one. What code can reach is told from its
names and the objects it holds (:mod:`kedi_durable.reach`).

**Units at the same time.** A state names the units that ran then and could have changed the value
too: it may hold part of what they did. If one of them was cut, it runs again, and that part would
be there twice: a strict run stops. (A unit around the one that ended is told apart: the state is
due only where that comes to it again.) Before a unit runs, the values it can reach get the states
of the units that ran beside it, whose replays may come later and would undo what it does.

**A unit inside another** (a line of a procedure that a line calls, a hook in a tool's call) finds
the values as the outer one has made them so far, which is in no record. So its own record says
what it found there: it can change that back, and the outer one can go on to change an object
that it put there. If the outer one is cut and runs again, the objects that it puts there then are
those that the record names.

**What a binding holds** is the business of the lines that name it (:mod:`kedi_durable.bindings`),
as long as they run one after another. When a line ends that changed an object, and one that runs on
was given the same, then neither's record alone can tell what it holds. So the value of the binding
is one of the values here from then on, until the last line that was given a part of it ends. It is
as the line found it that began first: no other one had done anything to it then.

**What a class leaves out** of what it writes of an object (an index that it can make again, how
often it was asked) is no part of the value's state: a change of that alone is recorded, and a
resume gives it back, but it never stops a run.

**A unit that runs again** (it was cut or it failed, or its approval is asked again) must find the
work of the units before it, and none of its own. One that had ended takes its old place in the
order, if it leaves the values as it did then: what was recorded after it holds its work already.

Not seen: a value pickle cannot write from the start (a connection, a lock), and what
:mod:`~kedi_durable.reach` misses, when another unit runs at that moment.
"""

from __future__ import annotations

import pickle
import threading
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Mapping, Set
from dataclasses import dataclass, field, replace
from functools import partial
from math import inf
from operator import attrgetter
from typing import Any, NoReturn

from . import codec
from .contents import BUSY, OPAQUE, Look, atom, lasting, look
from .errors import DurableError, Unrecordable
from .first import First, Start, listed
from .fleeting import fleeting
from .known import Answer, Given, Known, Lost, can_be_named
from .naming import around, within
from .objects import ATOMS, comes_in_parts, is_definition, is_same_view, writes_itself
from .own_files import PYTHON, OwnModule
from .reach import GONE, Line, Name, Values, adopted_name, defines, is_adopted, part, put, said
from .store import RecordedUnit
from .tables import Assembly
from .writes import Writes


@dataclass
class _Held:
    """A value as the records hold it."""

    value: Any = GONE
    mark: Any = (type(GONE), GONE)
    order: int = 0  # of the last state of an earlier attempt in it
    live: bool = False  # units of this attempt recorded a change since
    first: Any = None  # its mark, as the prelude left it in this attempt
    pinned: bool = False  # this attempt recorded it as the prelude left it
    objects: int | None = None  # see `Look.objects`. None: they are others at every look
    aside: Any = None  # the mark of what the classes in it leave out

    def seen(self, found: Look) -> None:
        self.mark, self.objects = found.mark, found.objects
        self.aside = found.aside and found.aside.mark


@dataclass(eq=False)
class _State:
    """The state a unit of an earlier attempt left a value in."""

    unit: str
    order: int
    how: str
    """"changed" in place, "assigned" (another object), "deleted", "aside" (only what a class leaves
    out changed), "pinned" (as the prelude left it: a record names an object in it), or "begun"
    (see :meth:`Preludes.began`)."""
    beside: tuple[str, ...]  # the units that ran then and could have changed it too
    around: tuple[str, ...]  # those that its unit ran inside of
    mark: bytes | None  # of the value then
    lost: bool  # it does not hold an object any more that a binding can hold
    aside: bytes | None  # the mark of what the classes in it left out
    stands: bool  # its unit replays; otherwise this attempt runs it again


@dataclass(frozen=True)
class _Found:
    """A value that the units around one had changed when it began. It can change that back, and
    ``fresh`` are the objects that they put there, by their ids: no record names one yet, and what
    runs around the unit can go on to change it. ``is_aside``: see :meth:`Preludes._is_aside`."""

    mark: bytes | None
    fresh: Mapping[int, tuple[int, Any]]
    is_aside: bool


@dataclass
class _Running:
    code: Any  # () for a unit with no code of its own (a Kedi procedure), None when not known
    reached: set[Name]  # when it began: it can drop the name it changed a value by
    found: dict[Name, _Found] = field(default_factory=dict)  # changed by the units around it
    cancelled: bool = False  # it left no record of what it did
    lost: list[Lost] = field(default_factory=list)  # what units inside it took out of the values
    line: Any = None  # what watches the bindings of a Python line
    stops: codec.Named = field(default_factory=dict)  # see `_adopt`
    # Units that failed beside it: their records hold what it had done to these values, and do not
    # stand when they run again.
    owed: dict[Name, set[str]] = field(default_factory=dict)


class Preludes:
    """The values of the preludes of a run's program and of the Kedi modules it imports.

    ``recorded``: the run's units (the engine's, as they are now). ``writes`` is told of what a
    binding holds, when that is no value here any more. ``asked_again``: whether a
    finished approval is asked again when the run comes to it. ``conflict`` is told of a value
    that the records and this attempt cannot both be right about: it raises to stop the run, or
    returns for a run that goes on with the value as it is. ``gone``: the units whose statements the
    program has no more: no value gets the state that one of them left it in.

    The engine takes a unit's place in the order of the records while it holds :attr:`lock`.
    """

    def __init__(
        self,
        recorded: Mapping[str, RecordedUnit],
        writes: Writes,
        *,
        asked_again: Callable[[str], bool],
        conflict: Callable[[str, int | None], NoReturn],
        gone: Set[str] = frozenset(),
        first: First | None = None,
    ) -> None:
        self.lock = threading.RLock()
        self._recorded = recorded
        self._writes = writes
        self._conflict = conflict
        self._first = first
        self._modules: dict[str, Any] = {}  # each module's runtime
        self._main = ""  # the program, among them
        self._nested: set[str] = set()  # those of a program that a unit runs
        self._now = Values({})
        self._adopted: dict[Name, Any] = {}  # the values of bindings, see `_adopt`
        self._own = codec.NOTHING, codec.NOTHING.names  # and the names it was made of
        self._held: dict[Name, _Held] = {}
        self._known = Known(recorded, self._module)
        self._restoring: dict[int, Any] = {}  # handlers that are told of recorded answers
        self._running: dict[str, _Running] = {}  # and those that were cancelled
        # What earlier attempts recorded, and this one has not undone:
        self._states: dict[Name, list[_State]] = {}  # in their order
        self._left_by: dict[str, set[Name]] = {}  # of the units not reached yet
        self._inside: dict[str, set[str]] = {}  # those units, by what they ran inside of
        self._named_in: dict[str, set[Name]] = {}  # the values whose states name a unit
        # What each found there, of the units around it, with the names of those objects:
        self._found: dict[str, dict[Name, tuple[bytes | None, dict[int, codec.Reference]]]] = {}
        # Of a unit that ended, and may run again: where it is in the order, and what it changed
        # (the mark it left each value with).
        self._ended: dict[str, int] = {}
        self._changed_before: dict[str, dict[Name, bytes | None]] = {}
        self._load(asked_again, gone)

    def started(self, runtime: Any, *, nested: bool = False, since: int = 1) -> dict[str, bytes]:
        """A program starts: its prelude has run, and those of its modules (a module's own code
        runs when it is imported, before the program does). Or a Python file of the program has run
        (an :class:`~kedi_durable.own_files.OwnModule`). ``nested``: a unit of the run runs it,
        and no record holds what it does to its own preludes, so a change of that stops the run.

        What they made is put back as the first start made it. Returns that for the journal, by
        module, where it does not have it yet. ``since``: the next record."""
        with self.lock:
            modules = {runtime.module_name: runtime, **runtime._module_runtimes}
            if nested:
                modules = {f"{id(runtime)}>{name}": owner for name, owner in modules.items()}
                self._nested.update(modules)
            elif not isinstance(runtime, OwnModule):
                self._main = runtime.module_name
            self._modules.update(modules)
            began = self._now.modules.keys()
            before = {name: replace(held) for name, held in self._held.items()}, self._known.copy()
            looks = self._meets(modules, nested=nested)
            if nested:
                return {}
            starting = self._now.modules.keys() - began  # (one being imported has no prelude yet)
            self._check_fleeting({n: found for n, found in looks.items() if n[0] in starting})
            if self._first is None:
                return {}
            known = {n: owner for n, owner in self._now.modules.items() if n not in self._nested}
            self._first.starts(known, starting, self._sharing, late=bool(self._running))
            looks = self._as_first_made(self._first, before, modules, looks)
            made = self._first.record(self._start(looks), since)
            for name in looks:
                self._held[name].pinned = self._held[name].pinned or name[0] in starting
            return made

    def _check_fleeting(self, looks: Mapping[Name, Look]) -> None:
        """A value that is used up, and that no record can hold, would start from the beginning."""
        for name, found in looks.items():
            if found.mark is not OPAQUE:
                continue
            owner = self._module(name[0])
            what = fleeting(
                self._value(name),
                lambda item: look(item, owner, codec.Own()).mark is not OPAQUE,
                partial(defines, name[0]),
            )
            if what is not None:
                raise DurableError(
                    f"{self._said(name)} is or holds {what}. No record can say how far the run "
                    "came with it, so a run that goes on would start it from the beginning. Keep "
                    "the data itself (a list, a file), or make it in the line that uses it up"
                )

    def read_otherwise(self, record: int, code: Any) -> str | None:
        """A value that the code reaches, and that was another one when that record was made."""
        others = self._first.others_at(record) if self._first is not None else None
        if not others or code is None or code == ():
            return None
        with self.lock:
            self._look()
            return min((self._said(name) for name in others & self._now.reach(code)), default=None)

    def _as_first_made(
        self,
        first: First,
        before: tuple[dict[Name, _Held], Known],
        modules: dict[str, Any],
        looks: dict[Name, Look],
    ) -> dict[Name, Look]:
        """``before``: what was known before these preludes ran."""

        def meets() -> dict[Name, Look]:
            held, known = before
            self._held, self._known = {n: replace(each) for n, each in held.items()}, known.copy()
            return self._meets(modules)

        others = first.differing(self._start(looks))
        large = first.too_large(others)
        if large and not first.lenient:
            self._conflict(
                f"the prelude's {listed(map(repr, large))} changed since the first start, and the "
                "journal does not keep a value of that size to give it back. Let the program read "
                "the same data again, or go on with this data (--lenient)",
                None,
            )
        others &= first.tables().keys()
        if not others:
            return looks
        first.tell(others)
        self._gives_first(first)
        lines = first.again(others)
        if lines:
            first.run(lines)
            if first.differing(self._start(meets())):
                self._gives_first(first)
        return meets()

    def _start(self, looks: dict[Name, Look]) -> Start:
        own = codec.Own(self._known.names, self._known.defined)
        return Start(self._now.now, looks, own, self._module)

    def _module(self, name: str) -> Any:
        """The owner of a module's values."""
        found = self._now.modules.get(name)
        if found is None:
            self._conflict(
                f"a record holds values of {_called(name)}, which this attempt did not import", None
            )
        return found

    def _sharing(self, names: Set[Name]) -> set[Name]:
        """The values that hold an object together with one of these."""
        shown = self._known.shown
        mine = (name for name in self._held if (name[0], name[1].partition(".")[0]) in names)
        return {o for name in mine for i in self._known.showing(name) for o in shown[i]}

    def _gives_first(self, first: First) -> None:
        """The values are what the first start made, in the objects of this one."""
        tables = first.tables()
        assembly = Assembly(self._known.there, self._known.look_up, {})
        try:
            for name, found in tables.items():
                assembly.add(found, self._modules[name[0]])
            for name, (value, _) in zip(tables, assembly.put_together()):
                self._stand(name, value)
        except Unrecordable as error:
            self._conflict(f"what the prelude made first cannot be given back: {error}", None)

    def _meets(self, modules: dict[str, Any], *, nested: bool = False) -> dict[Name, Look]:
        """The values that the preludes of these modules made."""
        with self.lock:
            self._look()
            now = {name: v for name, v in self._now.now.items() if name[0] in modules}
            new = {name: v for name, v in now.items() if v is not self._as_held(name).value}
            for name, value in new.items():
                held = self._as_held(name)
                self._held[name] = _Held(value, None, held.order, held.live)
            if not nested:
                self._known.begin(new)
            tops = self._tops()
            looks = {name: self._look_into(name, tops) for name in now}
            if not nested:
                self._known.made({name: looks[name] for name in new})
                looks = {name: self._known.aside(name, found) for name, found in looks.items()}
                self._known.made({name: looks[name] for name in new if looks[name].aside})
            for name, found in looks.items():
                self._held[name].seen(found)
                if name in new:
                    self._held[name].first = found.mark
            return looks

    # The values as they are -------------------------------------------------------------------

    def _look(self) -> None:
        self._now = Values(self._modules, self._held, self._known.shown, self._adopted)

    def _value(self, name: Name) -> Any:
        return self._now.now.get(name, GONE)

    def _as_held(self, name: Name) -> _Held:
        return self._held.get(name) or _Held()

    def _tops(self) -> codec.Own:
        """The values as the records hold them, by their names, for looks at values that hold one:
        what became of that one is a state of its own."""
        names = {
            id(held.value): ((0, name, 0), held.value)
            for name, held in reversed(self._held.items())
            if self._value(name) is held.value and _is_named(held.value)
        }
        return codec.Own(names, self._known.defined)

    def _look_at(self, name: Name, tops: codec.Own) -> Look:
        found = self._look_into(name, tops)
        return found if name[0] in self._nested else self._known.aside(name, found)

    def _look_into(self, name: Name, tops: codec.Own) -> Look:
        value = self._value(name)
        if value is GONE or is_definition(value):
            return Look((type(value), id(value)))
        if type(value) in ATOMS:
            return Look(atom(value))
        return look(value, self._now.modules[name[0]], tops, into={id(value)})

    def own(self) -> codec.Own:
        """The objects that the values are made of, for looks at what a binding holds."""
        with self.lock:
            own, names = self._own
            if names is not self._known.names:
                names = theirs = self._known.names
                adopted: Set[int] = frozenset()
                if self._adopted:
                    shown = self._known.shown
                    adopted = {ident for ident in names if all(map(is_adopted, shown[ident]))}
                    theirs = {i: at for i, at in names.items() if i not in adopted}
                own = codec.Own(theirs, self._known.defined, adopted)
                self._own = own, names
            return own

    def find(self, reference: codec.Reference) -> Any:
        """The object that a record names."""
        with self.lock:
            found = self._known.find(reference)
        if found is GONE:
            self._conflict(
                f"a recorded value holds an object of {self._origin(reference)}, which this "
                "attempt does not have",
                reference[0] or None,
            )
        return found

    def cut(self, record: int) -> str | None:
        """What the unit is called that started with that record and never ended, if it did not."""
        with self.lock:
            key = self._known.cut(record)
            return None if key is None else self._label(key)

    def there(self, reference: codec.Reference) -> Any:
        """The same, of what this attempt has already, or GONE."""
        with self.lock:
            return self._known.there(reference)

    def known(self, reference: codec.Reference) -> Any:
        """The same, where nothing reads one that is not known yet."""
        with self.lock:
            return self._known.loaded(reference)

    def _changes(self, names: Iterable[Name], also: Set[Name] = frozenset()) -> dict[Name, Look]:
        """Looks at the values that are not as the records hold them (and those in ``also``)."""
        tops = self._tops()
        changed = {}
        for name in names:
            held, value = self._as_held(name), self._value(name)
            if id(value) not in self._restoring:
                found = self._look_at(name, tops)
                differs = _differs(held.value, held.mark, value, found.mark)
                if differs or name in also or self._has_others(name, found, tops):
                    changed[name] = found
                elif found.aside and found.aside.mark != held.aside:
                    changed[name] = found
        return changed

    def _is_aside(self, name: Name, found: Look) -> bool:
        """Whether the value is as the records hold it, but for what a class leaves out."""
        held = self._as_held(name)
        same = self._value(name) is held.value and found.mark == held.mark
        return same and held.objects in (None, found.objects)

    def _has_others(self, name: Name, found: Look, tops: codec.Own) -> bool:
        """Whether a value that holds what it held has another object in the place of one."""
        held = self._as_held(name)
        if held.objects in (None, found.objects) or not isinstance(found.mark, bytes):
            return False
        if self._look_into(name, tops).objects != found.objects:
            held.objects = None  # a class in it makes new ones when it is written
        return held.objects is not None

    def _holders(self, changed: Iterable[Name]) -> list[Name]:
        """The values that hold an object which became a value of its own, or is none any more, by
        these changes: they are written otherwise from here on."""
        moved: dict[int, Any] = {}
        for name in changed:
            before, now = self._as_held(name).value, self._value(name)
            if before is not now:
                moved.update({id(value): value for value in (before, now) if _is_named(value)})
        return [
            name
            for name, value in self._now.now.items()
            if moved
            and name not in changed
            and isinstance(self._as_held(name).mark, bytes)
            and codec.held_in(codec.held_by([value]), moved)
        ]

    # A unit that runs -------------------------------------------------------------------------

    def begins(self, key: str, code: Any) -> None:
        """The unit's code runs now: what the values it can reach hold of it already, if an earlier
        attempt began it, is taken back or told, and they get the states of the units beside it."""
        with self.lock:
            self._look()
            twice = {name: self._names(name, key) for name in self._named_in.get(key, ())}
            for name, own in self._undo(key):
                if self._order(name) >= own.order:
                    later = [state for state in self._states[name] if state.order > own.order]
                    twice[name] = [*twice.get(name, ()), *later] or [own]
            twice = {name: states for name, states in twice.items() if states}
            if twice:
                units = (state.unit for states in twice.values() for state in states)
                self._has_twice(min(twice), key, units)
            reached = self._now.reach(code)
            self._catch_up(key, reached)
            self._running[key] = _Running(code, reached, self._finds(key, reached))

    def watched(self, key: str, watch: Callable[[codec.Own], Any]) -> Any:
        """The code of a Python line runs now. What ``watch`` makes looks at the objects that it is
        given, and is told of the names that they get while it runs."""
        with self.lock:
            line = self._running[key].line = watch(self.own())
            return line

    def step(self, turn: str, code: tuple[Any, ...]) -> None:
        """A step of a harness's own runs the program's ``code`` inside ``turn``: what it changes
        is the turn's."""
        with self.lock:
            self._look()
            running = self._running[turn]
            running.code = (*running.code, *code)
            running.reached |= self._now.reach(running.code)
            self._catch_up(turn, running.reached)
            running.found |= self._finds(turn, running.reached)

    def place(self, key: str) -> int | None:
        """Where the unit ended in the order. None if it did not."""
        return self._ended.get(key)

    def ends(self, key: str) -> None:
        """The unit ended, and has no record: it was cancelled, or the run stopped."""
        with self.lock:
            if key in self._running:
                self._running[key].cancelled = True

    def gives_way(self, key: str) -> None:
        """The unit ended before it did anything: it needs an approval first."""
        with self.lock:
            self._running.pop(key, None)

    def restores_itself(self, handler: Any) -> None:
        """``handler`` is told of the recorded answers on a resume: what it does to itself is no
        state of the run's."""
        with self.lock:
            self._restoring[id(handler)] = handler

    def marks(self) -> dict[Name, tuple[Any, Any]]:
        """The values, each with its mark: see :meth:`changed_since`."""
        with self.lock:
            self._look()
            tops = self._tops()
            return {
                name: (self._value(name), self._look_into(name, tops).mark)
                for name in self._now.names
            }

    def changed_since(self, before: Mapping[Name, tuple[Any, Any]], code: Any) -> list[str]:
        """The values that ``code``, which ran since then, can have changed: it reaches them, or no
        unit that runs does."""
        with self.lock:
            now = self.marks()
            changed = [
                name
                for name, value in now.items()
                if value[1] is not BUSY  # the unit that changes it now records it
                and _differs(*before.get(name, (GONE, _Held.mark)), *value)
            ]
            reached, theirs = self._now.reach(code), self._runs()
            return sorted(self._said(n) for n in changed if n in reached or n not in theirs)

    def _reach(self, running: _Running) -> set[Name]:
        return running.reached | self._now.reach(running.code)

    def _runs(self) -> set[Name]:
        """What the units that run can reach: their records will hold it."""
        running = [running for running in self._running.values() if not running.cancelled]
        return set().union(*map(self._reach, running))

    def _beside(self, key: str) -> dict[str, set[Name]]:
        """What the units beside ``key`` can reach: those that run, or were cancelled, which it is
        not inside of, nor the other way round. One with no code of its own changes nothing."""
        return {
            other: self._reach(running)
            for other, running in self._running.items()
            if running.code != () and not (other == key or within(key, other) or within(other, key))
        }

    def _around(self, key: str) -> dict[str, set[Name]]:
        """The same of the units that ``key`` runs inside of."""
        return {
            other: self._reach(running)
            for other, running in self._running.items()
            if running.code != () and within(key, other)
        }

    def _finds(self, key: str, reached: Set[Name]) -> dict[Name, _Found]:
        """What the units around ``key`` changed of the values, and no record holds yet."""
        around = self._around(key)
        if not around:
            return {}
        looks = self._changes(set(reached) & set().union(*around.values()))
        # An interrupted turn goes on, and does not do again what its steps did.
        again = not any(outer.startswith("turn:") for outer in around)
        return {
            name: _Found(
                lasting(found.mark),
                self._known.fresh(found) if again else {},
                self._is_aside(name, found),
            )
            for name, found in looks.items()
        }

    # A unit that ends -------------------------------------------------------------------------

    def leaves(
        self, unit: Any, payload: Any, *, record: int, done: bool
    ) -> tuple[bytes | None, Any, list[str]]:
        """``unit`` ends. For its record, which is the next one: what the unit did to the values,
        and what it gives the program (an :class:`~kedi_durable.known.Answer` is written now: it
        can hold what the unit put into the values). Also the units inside it that an earlier
        attempt recorded and this one did not come to, if it is ``done``. (One that failed can
        still come to them, when it runs again.)"""
        answer = payload if isinstance(payload, Answer) else None
        ran = self._running.pop(unit.key, _Running(None, set()))
        given_up: dict[Name, Any] = {}
        if ran.line is not None:
            if answer is not None:
                answer = self._adopt(unit, ran, answer)
            given_up = self._give_up()
        before = self._known.names
        self._look()
        stale = self._not_reached(unit.key) if done else []
        held = {} if answer is None else self._known.taken(answer)
        reached = self._reach(ran) | given_up.keys()
        looks = self._changes(
            reached if unit.kind == "python" else self._now.names, {*ran.found, *ran.owed}
        )
        self._look_beside(reached, looks)
        later = self._known.changed_later(ran.lost, looks)
        said = self._said_of(unit, ran, reached, looks, {lost.name for lost in later})
        for name in self._known.values_of(held) - said.keys():
            if self._is_unrecorded(name):
                said[name] = "pinned", (), ()
        place = self._place(unit, _changed(said))
        if place is not None:  # the records after that place hold what comes with their state
            said = {name: did for name, did in said.items() if did[0] != "aside"}
        for name, (_, beside, _) in said.items() if not done else ():
            for running in (self._running[key] for key in beside if key in self._running):
                running.owed.setdefault(name, set()).add(unit.key)
        did = None
        if said:
            did, new = self._written(unit, record, said, looks, answer, place, ran.found, later)
            before = {**self._known.lost, **before, **new}
        elif unit.kind == "python" and (
            unit.key in self._ended or (not done and answer is not None and answer.changes)
        ):  # what comes after a line that changed a binding has its work too
            did = pickle.dumps((self._ended.get(unit.key), {}, {}, {}))
        self._check_bindings(unit, record)
        if answer is not None:
            payload = answer.written(self._known, record, before)
        if not any(running.lost for running in self._running.values()):
            self._known.forget_lost()
        for name in given_up:
            self._known.forget(name)
            if name not in self._states:
                self._held.pop(name, None)
        for (module, _), value in given_up.items():
            self._writes.recorded(partial(look, value, self._modules[module], self.own()))
        return did, payload, stale

    def _look_beside(self, reached: set[Name], looks: dict[Name, Look]) -> None:
        """Adds the values that only the units beside can reach, and changed, if they hold an object
        together with one whose state is written now: both have it as it is at this moment."""
        left = self._runs() - reached
        written = looks.keys() & reached
        while left and written:
            objects = set().union(*map(self._known.showing, written))
            held = {name for name in left if not objects.isdisjoint(self._known.showing(name))}
            left -= held
            reached |= held
            found = self._changes(held)
            looks.update(found)
            written = found.keys()

    def _adopt(self, unit: Any, ran: _Running, answer: Any) -> Answer:
        """A line ended. What a binding holds becomes a value, where a line that runs beside it was
        given an object too that it changed, or is at work on what it gives the program. Returns
        its answer, which is told of the objects of all such values, and of those that the others
        were at work on as it began."""
        key, start, ended = unit.key, self._began(unit.key), ran.line
        beside = {
            other: run.line
            for other, run in self._running.items()
            if run.line is not None and not (within(key, other) or within(other, key))
        }
        if beside:
            self._adopt_those(answer.changed, unit, ended, beside)
            gives = {id(v): v for v in (*answer.read, *answer.changed) if type(v) not in ATOMS}
            for ident in self._shown(gives.keys()):  # its state tells what is in it
                del gives[ident]
            for line in beside.values() if gives else ():
                self._adopt_those(line.work_in([*gives.values()], ended), unit, ended, beside)
        stops = dict(ran.stops)
        for other in sorted(beside, key=self._began, reverse=True):
            if self._began(other) < start:
                stops |= beside[other].work_before(ended, self._began(other))
            else:  # it runs on, and its record will come after this one's
                self._running[other].stops |= ended.work_before(beside[other], start)
        self._tell(stops)
        adopted = set().union(*map(self._known.showing, self._adopted))
        named = ((ident, self._known.names[ident]) for ident in adopted & ended.ids)
        stops |= {ident: at for ident, at in named if self._is_before(at[0][0], key, start)}
        answer = answer.adopts(adopted)
        return answer.stops_at(stops) if stops else answer

    def _is_before(self, record: int, key: str, start: int) -> bool:
        """Whether a record is from before that line started. (Units inside it have such ones too, if
        the line was cut and runs again.)"""
        return record < start and not within(self._known.started(record), key)

    def _adopt_those(
        self, items: Iterable[Any], unit: Any, ended: Any, beside: Mapping[str, Any]
    ) -> None:
        """What bindings hold becomes a value, until values show those of these objects that a line
        beside was given too."""
        objects = {id(item) for item in items}
        left = set().union(*(line.ids & objects for line in beside.values()))
        left -= self._shown(left)
        lines = {**beside, unit.key: ended} if left else {}
        # No other line had done anything to them when the first one that has them began.
        for key in sorted(lines, key=self._began):
            for given, bindings in lines[key].bindings():
                if not left.isdisjoint(given):
                    self._adopt_from(key, lines[key].runtime, bindings, unit)
                    left -= self._shown(left)

    def _adopt_from(self, key: str, runtime: Any, bindings: list[Any], unit: Any) -> None:
        """What these bindings of a line hold becomes a value each."""
        module = next(name for name, owner in self._modules.items() if owner is runtime)
        if module in self._nested:
            raise Unrecordable(
                f"{unit.label} changed what {bindings[-1][0]!r} holds, in a program that runs "
                "inside this one, while another line has it, and a durable run does not record "
                "that yet: a resume could have two objects there"
            )
        began = self._began(key)
        for binding, value, found in bindings:
            name = adopted_name(module, binding, began)
            self._adopted[name] = value
            # (It has no mark: no record tells yet what was done to it since then.)
            self._held[name] = _Held(value, None, pinned=True)
            self._tell(self._known.adopt(name, began, (binding, None), found))

    def _tell(self, names: codec.Named) -> None:
        """Every line that runs knows the names of what it was given: its record has them."""
        for running in self._running.values() if names else ():
            if running.line is not None:
                running.line.named(names)

    def _shown(self, objects: Set[int]) -> set[int]:
        """Those of these objects that a value holds now. (One that did at the last record can have
        lost them.)"""
        shown = self._known.shown
        names = {name for ident in objects for name in shown.get(ident, ())}
        return codec.held_of([self._adopted.get(n, self._value(n)) for n in names], objects)

    def _began(self, key: str) -> int:
        """The record of the start of a line that runs."""
        return self._recorded[key].seq

    def _give_up(self) -> dict[Name, Any]:
        """What a binding holds is no value here any more once no line runs that was given a part of
        it. The record that comes next has its objects, as what the value lost."""
        lines = [run.line for run in self._running.values() if run.line is not None]
        over = [
            name
            for name in self._adopted
            if not any(line.has(self._known.showing(name)) for line in lines)
        ]
        return {name: self._adopted.pop(name) for name in over}

    def _said_of(
        self,
        unit: Any,
        ran: _Running,
        reached: set[Name],
        looks: Mapping[Name, Look],
        lost: Set[Name],
    ) -> _Changes:
        """How ``unit`` changed the values, and which other units could have. ``lost``: they do not
        hold what it changed any more."""
        said: _Changes = {}
        begun, owed = ran.found, ran.owed
        if not looks and not lost:
            return said
        beside, around, runs = self._beside(unit.key), self._around(unit.key), self._runs()

        def could(units: dict[str, set[Name]], name: Name) -> tuple[str, ...]:
            # A change that no names show can be anyone's.
            anyone = name in looks and name not in reached
            failed = owed.get(name, ()) if units is beside else ()
            return (*(key for key, names in units.items() if anyone or name in names), *failed)

        for name, found in looks.items():
            if name in runs and (name not in reached or found.mark is BUSY):
                continue  # the change of one that runs on: its record will hold it
            if name[0] in self._nested:
                raise Unrecordable(
                    f"{unit.label} changed {name[1]!r} in the prelude of a program that runs inside "
                    "this one, and a durable run does not record that yet: a resume would go on "
                    "without it"
                )
            self._check_recordable(unit, name, found)
            as_begun = name not in begun or begun[name].is_aside
            if self._is_aside(name, found) and as_begun and name not in owed:
                if not any(self._waiting(name)):  # a state that comes holds all of it
                    said[name] = "aside", (), could(around, name)
                continue
            before, now = self._as_held(name).value, self._value(name)
            how = "changed" if now is before else "deleted" if now is GONE else "assigned"
            said[name] = how, could(beside, name), could(around, name)
        for name in (*self._holders(said), *(lost - said.keys())):
            said[name] = "changed", could(beside, name), could(around, name)
        return said

    def _check_recordable(self, unit: Any, name: Name, found: Look) -> None:
        if found.mark is BUSY:
            raise Unrecordable(
                f"{unit.label} ended, and a lock that {self._said(name)} takes to be written "
                "is still held: what it holds cannot be recorded"
            )
        if found.mark is OPAQUE:
            raise Unrecordable(
                f"{unit.label} left {self._said(name)} with something in it that pickle "
                "cannot write, so a resume could not have it again. Make a value like that on "
                "its first use, in a function that keeps it (functools.cache), or leave it "
                "out of what its class's __getstate__ returns"
            )

    def _check_bindings(self, unit: Any, record: int) -> None:
        """What ``unit``, or a line inside it, put into the values is not what a binding of the
        program held before. On a resume none of these run, and the value would get a copy."""
        names = self.own().names
        for window in unit.windows:
            for ident, binding in window.held(names.keys()).items():
                (by, *_), _ = names[ident]
                if by == record or within(self._known.unit(by), unit.key):
                    held_by = " and ".join(map(self._said, self._known.shown[ident]))
                    raise Unrecordable(
                        f"{unit.label} put an object that the program's {binding!r} holds into "
                        f"{held_by}, and a durable run does not record that yet: a resume would "
                        "have two objects there. Do it in a Python line of the program, or in a "
                        "tool that is a Kedi procedure (both are recorded)"
                    )

    def _is_unrecorded(self, name: Name) -> bool:
        """Whether no record holds a state of the value."""
        held = self._as_held(name)
        recorded = held.pinned or held.live or held.order or self._states.get(name)
        return not recorded and isinstance(held.mark, bytes)

    def _written(
        self,
        unit: Any,
        record: int,
        said: _Changes,
        looks: Mapping[Name, Look],
        answer: Answer | None,
        place: int | None,
        begun: Mapping[Name, _Found],
        later: Iterable[Lost],
    ) -> tuple[bytes, codec.Named]:
        changed = _changed(said)
        moved = any(said[name][0] in ("assigned", "deleted") for name in changed)
        for name in said:
            held, value = self._as_held(name), self._value(name)
            if name in changed:
                order, live = held.order if place is None else place, held.live or place is None
                self._held[name] = _Held(value, None, order, live, held.first)
            else:
                held.pinned = True
        tops = self._tops()
        # What is a value of its own is another object now, or there was no need to look before.
        found = {n: looks[n] if n in looks and not moved else self._look_at(n, tops) for n in said}
        for name in said:
            self._check_recordable(unit, name, found[name])  # another unit can have changed it
            self._held[name].seen(found[name])
        values = {name: self._value(name) for name in said}
        fresh = {
            ident: ((record, ("begun", *name), number), item)
            for name, it in begun.items()
            for ident, (number, item) in it.fresh.items()
        }
        names = self._known.names
        with codec.unrecordable(f"{unit.label} (in the prelude)"):
            dumped, lost, new = self._known.write(record, values, found, answer, fresh, later)
        for running in self._running.values():
            if running.line is not None:
                running.line.named(new)
        around = [self._running[key] for key in self._around(unit.key)]
        names = {**self._known.lost, **names, **new}
        for each in lost if around else ():
            self._known.keep_lost(each, names)
        for running in around:
            running.lost += lost
        if place is not None:
            self._ended[unit.key] = place
        else:
            self._ended.pop(unit.key, None)
        marks = {n: None if found[n].renewed else lasting(found[n].mark) for n in said}
        self._changed_before[unit.key] = {name: marks[name] for name in changed}
        whole = {
            name: (*did, marks[name], bool(dumped[name][1]), lasting(self._held[name].aside))
            for name, did in said.items()
        }
        names = {**fresh, **self._known.names}
        made = {
            name: (it.mark, {number: names[ident][0] for ident, (number, _) in it.fresh.items()})
            for name, it in begun.items()
            if it.fresh
        }
        return pickle.dumps((place, whole, dumped, made)), {**fresh, **new}

    def recorded(self, key: str, seq: int) -> None:
        """The record of what the unit left is the ``seq``-th."""
        self._ended.setdefault(key, seq)
        self._known.recorded(key, seq)

    def began(self, key: str) -> bytes | None:
        """For the record that a unit starts: if it had ended before, where, and how it had left
        what it changed. The records after that one hold its work."""
        if key not in self._ended:
            return None
        before = self._changed_before.get(key, {})
        said = {name: ("begun", (), (), mark, False, None) for name, mark in before.items()}
        return pickle.dumps((self._ended[key], said, {}, {}))

    def _place(self, unit: Any, changed: Iterable[Name]) -> int | None:
        """Where the states ``unit`` leaves come in the order (None: last, by its record). One that
        ended before and runs again has its old place, if it did the same again: what was recorded
        after that holds its work."""
        before = self._changed_before.get(unit.key, {})
        names = {*changed, *before}
        after = [
            (state.order, name)
            for name in names
            for state in self._waiting(name)
            if state.stands and state.how != "aside" and not within(state.unit, unit.key)
        ]
        if not after:
            return None
        first, name = min(after)
        ended, tops = self._ended.get(unit.key, 0), self._tops()
        if ended < first and all(self._order(other) < ended for other in names):
            left = {name: lasting(self._look_into(name, tops).mark) for _, name in after}
            if all(mark is not None and mark == before.get(name) for name, mark in left.items()):
                return ended
        self._conflict(
            f"{unit.label} changed {self._said(name)}, and what "
            f"{self._label(next(self._waiting(name)).unit)} did to it in an earlier attempt is not "
            "back yet: one of the two changes would be lost",
            self._first_of(state.unit for other in names for state in self._waiting(other)),
        )

    # A unit that replays ----------------------------------------------------------------------

    def restore(self, key: str, given: Iterable[tuple[codec.Reference, Any]] = ()) -> None:
        """The unit replays: the values get the states that it and the units inside it left.
        ``given``: the objects it was given that have a name, as this attempt has them."""
        with self.lock:
            self.has(key, (*self._found_again(key), *given))
            due: dict[Name, _State] = {}
            units = (key, *self._inside.pop(key, ()))
            for unit in units:
                for name in self._left_by.pop(unit, ()):
                    state = self._state(name, unit)
                    if state.how == "begun":  # it never ended again
                        self._states[name].remove(state)
                        continue
                    state.stands = True
                    if name not in due or due[name].order < state.order:
                        due[name] = state
            for name, state in list(due.items()):
                held = self._as_held(name)
                if state.order <= held.order or (held.live and state.how == "aside"):
                    del due[name]
                elif held.live and not self._is_as_made(name, state):
                    self._conflict(
                        f"{self._said(name)} was changed in this attempt before {self._label(key)} "
                        "replayed, which changed it too: one of the two changes would be lost",
                        self._first_of([state.unit]),
                    )
            if due:
                self._put({**self._passed(max(s.order for s in due.values())), **due}, key)

    def has(self, key: str, given: Iterable[tuple[codec.Reference, Any]]) -> None:
        """The unit has these objects, by the names that the records have for them. (:data:`GONE`:
        it had an object of that name, and which one that is cannot be told by it.)"""
        with self.lock:
            for name, item in given:
                if item is GONE:
                    if name[1][-1] is None and self._known.loaded(name) is None:
                        self._conflict(
                            f"{self._label(key)} was given {name[1][-2]!r} with a part in it of "
                            "what a line beside it had done, which has no record: which objects "
                            "it had cannot be told",
                            self._first_of([key]),
                        )
                elif not self._known.is_given(name, item):
                    self._conflict(
                        f"{self._label(key)} put a value of the program into one of a prelude, "
                        "and a unit that ran beside it, and replayed before it, has that already: "
                        "the two would not be one object any more",
                        self._first_of([key]),
                    )

    def _found_again(self, key: str) -> Iterator[tuple[codec.Reference, Any]]:
        """The objects that the units around ``key``, which run again, put into the values before
        it came: they are those that its record found there."""
        around = self._around(key)
        begun = self._found.pop(key, {}) if around else {}
        if begun:
            self._look()
        for name, (mark, names) in begun.items():
            found = self._look_at(name, self._tops())
            fresh = self._known.fresh(found)
            if lasting(found.mark) != mark and self._are_bound(fresh, around):
                self._conflict(
                    f"{self._said(name)} holds an object of the program's bindings, and not what "
                    f"it held when {self._label(key)} came to it in an earlier attempt: which "
                    "object the record means cannot be told",
                    self._first_of([key]),
                )
            for number, item in fresh.values():
                if number in names:
                    yield names[number], item

    def _are_bound(self, objects: Mapping[int, Any], units: Iterable[str]) -> bool:
        """Whether a binding that one of these units was given holds one of the objects."""
        codes = [self._running[unit].code for unit in units]
        held = [
            value for code in codes if isinstance(code, Line) for value in code.bindings.values()
        ]
        return bool(codec.held_in(held, objects))

    def _passed(self, until: float, names: Iterable[Name] | None = None) -> dict[Name, _State]:
        """The last states before ``until`` that these values (or all) were not given yet. Units
        that ran at the same time may replay in any order, and values that hold an object together
        must have it as it was at one moment."""
        found = {}
        for name in self._states if names is None else names:
            for state in self._waiting(name):
                if state.order >= until or not state.stands or not self._all_done(state.around):
                    if state.how == "aside":
                        continue
                    break  # what comes next holds this one's work too
                found[name] = state
        return found

    def _is_as_made(self, name: Name, state: _State) -> bool:
        """Whether the state is only what the prelude made of the value, in this attempt too."""
        return state.how == "pinned" and state.mark == lasting(self._as_held(name).first)

    def _catch_up(self, key: str, reached: Iterable[Name]) -> None:
        """Give the values that a unit can reach the states of the units that ran beside it."""
        if self._states:
            self._put(self._passed(self._ended.get(key, inf), reached), key)

    def _all_done(self, keys: Iterable[str]) -> bool:
        return all(self._done(key) for key in keys)

    def _done(self, key: str) -> bool:
        record = self._recorded.get(key)
        return record is not None and record.status == "done"

    def _has_twice(self, name: Name, key: str, units: Iterable[str]) -> None:
        self._conflict(
            f"{self._said(name)} already holds what {self._label(key)} did to it, or part of it, from "
            "the record of another unit, and that runs again now: the value would have it twice",
            self._first_of(units),
        )

    def _put(self, due: Mapping[Name, _State], key: str) -> None:
        for name in [name for name, state in due.items() if self._is_as_made(name, state)]:
            held, state = self._as_held(name), due[name]
            if held.mark == held.first:
                if state.aside != lasting(held.aside):
                    continue  # the prelude made something else of what is left out, this time
                held.order = state.order
            due = {other: state for other, state in due.items() if other != name}
        if not due:
            return
        self._look()
        beside, tops = self._beside(key), self._tops()
        for name in due:
            held = self._as_held(name)
            others = [other for other, names in beside.items() if name in names]
            now = self._value(name), self._look_into(name, tops).mark
            if others and _differs(held.value, held.mark, *now) and due[name].how == "aside":
                due = {other: state for other, state in due.items() if other != name}
            elif others and _differs(held.value, held.mark, *now):
                self._conflict(
                    f"{self._said(name)} gets the state that {self._label(due[name].unit)} left it "
                    f"in, and {self._label(others[0])} is changing it now: that change would be "
                    "lost",
                    self._first_of([due[name].unit]),
                )
            else:
                for other in self._running:  # one that ended before has done nothing yet this time
                    ran = name in self._changed_before.get(other, ())
                    if ran and self._ended[other] < due[name].order:
                        self._has_twice(name, other, [due[name].unit])
        try:
            self._give(due)
        except Unrecordable as error:
            self._conflict(
                f"{self._label(key)} cannot be given back: {error}", self._first_of([key])
            )

    def _give(self, due: Mapping[Name, _State]) -> None:
        """Give the values their states, and every object in them."""
        passed = [
            (state.order, state.unit, name, False)
            for name, last in due.items()
            for state in self._waiting(name)
            if state.lost and state.order < last.order
        ]
        steps = sorted(
            [*passed, *((state.order, state.unit, name, True) for name, state in due.items())]
        )
        given = self._known.give((unit, name, is_state) for _, unit, name, is_state in steps)
        for name, value in given.tops.items():
            self._stand(name, value)
        self._look()
        self._settle(due, given)
        self._known.let_go(item for *_, items in given.lost for item in items)
        for unit, name, items in given.lost:
            around = [running for key, running in self._running.items() if within(unit, key)]
            if around:
                lost = Lost(name, items)
                self._known.keep_lost(lost, given.names)
                for running in around:
                    running.lost.append(lost)

    def _stand(self, name: Name, value: Any) -> None:
        """The name stands for this object. A tuple that holds the same objects stays the same."""
        if is_adopted(name):
            self._adopted[name] = value
            if value is GONE:
                del self._adopted[name]
        elif not is_same_view(self._now.now.get(name, GONE), value):
            _set(self._now.modules, name, value)

    def _settle(self, due: Mapping[Name, _State], given: Given) -> None:
        """The values are as their records say, and no other holds a part of them that is not."""
        for name, state in due.items():
            held = self._as_held(name)
            self._held[name] = _Held(self._value(name), None, state.order, held.live, held.first)
        tops, looks = self._tops(), {}
        for name, state in due.items():
            looks[name] = self._look_at(name, tops)
            self._held[name].seen(looks[name])
            if not self._is_back(name, state.mark, looks[name], tops):
                self._conflict(
                    f"{self._said(name)} is not as {self._label(state.unit)} left it, once it was "
                    "given that state",
                    self._first_of([state.unit]),
                )
        for record, holders in self._known.left_out_of(looks).items():
            unit = self._known.unit(record)
            first = self._ended.get(unit, record)
            if first != record:  # the states since then are of its earlier objects
                self._conflict(
                    f"{self._label(unit)} ran again, and what it put into "
                    f"{self._said(min(holders))} is held by something else too: the records after "
                    "it have the object of its earlier run there, and the two would not be one "
                    "object any more",
                    first,
                )
        self._known.show(looks, given.names)
        shown = self._known.shown
        for name in {name for ident in given.names for name in shown.get(ident, ())} - due.keys():
            if self._look_into(name, tops).mark != self._as_held(name).mark:
                self._conflict(
                    f"{self._said(name)} holds an object together with "
                    f"{self._said(next(iter(due)))}, which got an earlier or a later state: the two "
                    "do not belong together",
                    self._first_of(state.unit for state in due.values()),
                )
        for item in given.replaced:
            holders = [
                name
                for name, value in self._now.now.items()
                if codec.held_in([value], {id(item): item})
            ]
            if holders or self._known.is_taken(item):
                where = f" of {self._said(holders[0])}" if holders else ""
                self._conflict(
                    f"an object{where} cannot be given its recorded state in place "
                    f"({type(item).__name__}), and something else holds it: that one would keep the "
                    "old state",
                    self._first_of(state.unit for state in due.values()),
                )

    def _is_back(self, name: Name, recorded: bytes | None, now: Look, tops: codec.Own) -> bool:
        if recorded is None or lasting(now.mark) == recorded:
            return True
        if self._look_into(name, tops).mark != now.mark:
            return True  # its class writes it otherwise every time
        return any(writes_itself(kind) and not comes_in_parts(kind) for kind in now.kinds)

    # What earlier attempts recorded -------------------------------------------------------------

    def _load(self, asked_again: Callable[[str], bool], gone: Set[str]) -> None:
        for key, unit in self._recorded.items():
            left = pickle.loads(unit.prelude) if unit.prelude else (None, {}, {}, {})
            place, said, _, self._found[key] = left
            # A unit that failed and had changed nothing has no place: no record holds its work.
            if unit.status == "done" or unit.prelude is not None:
                self._ended[key] = unit.seq if place is None else place
            if not said:
                continue
            stands = unit.status != "started" and key not in gone and self._stands(key, asked_again)
            for name, (how, beside, inside, mark, lost, aside) in said.items():
                state = _State(
                    key, self._ended[key], how, beside, inside, mark, lost, aside, stands
                )
                self._states.setdefault(name, []).append(state)
                for other in beside:
                    self._named_in.setdefault(other, set()).add(name)
            self._left_by[key] = set(said)
            for outer in around(key):
                self._inside.setdefault(outer, set()).add(key)
        for states in self._states.values():
            states.sort(key=lambda state: state.order)

    def _stands(self, key: str, asked_again: Callable[[str], bool]) -> bool:
        """Whether the unit's record stands: the outermost finished unit around it, or it, replays."""
        for outer in (*around(key), key):
            if self._done(outer):
                return not asked_again(outer)
        return False

    def _undo(self, key: str) -> list[tuple[Name, _State]]:
        """The values do not get the states the unit left them in: it runs again, or is no part
        of the run any more."""
        self._found.pop(key, None)
        undone = [(name, self._state(name, key)) for name in self._left_by.pop(key, ())]
        for name, state in undone:
            self._states[name].remove(state)
        undone = [(name, state) for name, state in undone if state.how != "aside"]
        if undone:
            self._changed_before[key] = {name: state.mark for name, state in undone}
        return undone

    def void(self, keys: Iterable[str]) -> None:
        """What the units did is no part of the run now: another answer was given to the approval
        of the call they ran in, or the unit around them ended without them."""
        with self.lock:
            left = {key: self._undo(key) for key in keys}
            for key, undone in left.items():
                self._ended.pop(key, None)
                self._changed_before.pop(key, None)
                held = [name for name in self._named_in.get(key, ()) if self._names(name, key)]
                for name, state in undone:
                    after = [s for s in self._states[name] if s.stands and s.order > state.order]
                    if after or self._order(name) >= state.order:
                        held.append(name)
                for name in dict.fromkeys(held):
                    self._conflict(
                        f"{self._said(name)} holds what {self._label(key)} did to it, from the "
                        "record of another unit, and that is no part of the run any more",
                        self._first_of([key]),
                    )

    def forget(self, keys: Iterable[str]) -> None:
        """A lenient run does these units again."""
        with self.lock:
            for key in keys:
                self._undo(key)
                self._ended.pop(key, None)
                self._changed_before.pop(key, None)

    def left_something(self, key: str) -> bool:
        """Whether an earlier attempt recorded that the unit, or one inside it, changed a value,
        and this attempt has not come to it."""
        with self.lock:
            return any(unit in self._left_by for unit in (key, *self._inside.get(key, ())))

    def _not_reached(self, key: str) -> list[str]:
        stale = [unit for unit in self._inside.pop(key, ()) if unit in self._left_by]
        self.void(stale)
        return stale

    def _state(self, name: Name, unit: str) -> _State:
        return next(state for state in self._states[name] if state.unit == unit)

    def _waiting(self, name: Name) -> Iterator[_State]:
        """The states the value was not given yet, in their order."""
        states = self._states.get(name, [])
        first = bisect_right(states, self._order(name), key=attrgetter("order"))
        return map(states.__getitem__, range(first, len(states)))

    def _names(self, name: Name, key: str) -> list[_State]:
        """The states of the value that hold what the unit had done by then."""
        return [s for s in self._states.get(name, ()) if s.stands and key in s.beside]

    def _first_of(self, units: Iterable[str]) -> int | None:
        """The first record of these units."""
        return min(
            (self._recorded[unit].seq for unit in units if unit in self._recorded), default=None
        )

    def _order(self, name: Name) -> int:
        return self._as_held(name).order

    # Words --------------------------------------------------------------------------------------

    def _said(self, name: Name) -> str:
        module, key = name
        key, adopted, _ = key.partition("#")
        if module.startswith(PYTHON):
            return f"{said(key)!r} of {_called(module)}"
        whose = "the program's" if adopted else "the prelude's"
        return f"{whose} {said(key)!r}" + ("" if module == self._main else f" (of {module})")

    def _origin(self, reference: codec.Reference) -> str:
        record, place, _ = reference
        if record == 0:
            return self._said(place[-2:])
        return self._label(self._known.unit(record))

    def _label(self, key: str) -> str:
        record = self._recorded.get(key)
        return key if record is None else record.label


def _called(module: str) -> str:
    return f"the module {module.removeprefix(PYTHON)}"


_Changes = dict[Name, tuple[str, tuple[str, ...], tuple[str, ...]]]
"""What a record says of each value, beside the value: a state's ``how``, ``beside`` and ``around``.
(And then its ``mark``, whether it ``lost`` something, and the mark ``aside``.)"""


def _changed(said: _Changes) -> list[Name]:
    """The values whose state is another now."""
    return [name for name, (how, *_) in said.items() if how not in ("aside", "pinned")]


def _fixed(value: Any) -> bool:
    """Whether nothing in the value can change (that of a class or a function is a value of its
    own)."""
    return value is GONE or type(value) in ATOMS or is_definition(value)


def _is_named(value: Any) -> bool:
    return value is not GONE and can_be_named(value)


def _differs(before: Any, was: Any, now: Any, mark: Any) -> bool:
    """Whether a value (``before``, marked ``was``) is another now."""
    if mark == was and (now is before or _fixed(now)):
        return False
    # A client, made by the prelude or on its first use, is never recorded.
    return not (mark is OPAQUE and (was is OPAQUE or _fixed(before)))


def _set(modules: Mapping[str, Any], name: Name, value: Any) -> None:
    """Give a name of a prelude, or an attribute of a class or function of it, another object."""
    namespace, (owner, *path) = modules[name[0]]._prelude_env, name[1].split(".")
    if not path:
        if value is GONE:
            dict.pop(namespace, owner, None)
        else:
            dict.__setitem__(namespace, owner, value)
        return
    keeper = dict.get(namespace, owner)
    for step in path[:-1]:
        keeper = part(keeper, step)
    put(keeper, path[-1], value)
