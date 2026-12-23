"""What a run does to the values its preludes define, and how a resume has it again.

The prelude runs again on every attempt, so a list it defines starts empty again, while the units
that filled it replay from their records. So a unit's record also holds the state the unit leaves
such a value in, whether it is a Python line, a tool, a hook's or an approval's handler, or a
harness's turn, and a resume puts the states back as it reaches the units.

**A state is the whole value,** with the work of every unit recorded before. The states of a value
have an order, and it never goes back to an earlier one: tools that ran at the same time may
replay in any order.

**Whose change it is.** A unit that ends looks for values that are not as the records hold them
(a line only where its code reaches: there are many, and they are short). A change it could not
make, and a unit that still runs could, is left to that one. What code can reach is told from its
names and the objects it holds (:mod:`kedi_durable.reach`).

**Units at the same time.** A state names the units that ran then and could have changed the value
too: it may hold part of what they did. If one of them was cut, it runs again, and that part would
be there twice: a strict run stops. (A unit around the one that ended is told apart: the state is
due only where that comes to it again.) Before a unit runs, the values it can reach get the states
of the units that ran beside it, whose replays may come later and would undo what it does.

**A unit that runs again** (it was cut or it failed, or its approval is asked again) must find the
work of the units before it, and none of its own. One that had ended takes its old place in the
order: what was recorded after it holds its work already.

Not seen: a value pickle cannot write from the start (a connection, a lock), and what
:mod:`~kedi_durable.reach` misses, when another unit runs at that moment.
"""

from __future__ import annotations

import hashlib
import pickle
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from math import inf
from typing import Any, cast

from . import codec
from .contents import BUSY, OPAQUE, atom, contents
from .errors import Unrecordable
from .naming import around, within
from .objects import ATOMS, fill, is_changeable, is_data, is_definition, left_out
from .reach import GONE, Name, Values
from .store import RecordedUnit


@dataclass
class _Held:
    """A value as the records hold it."""

    value: Any = GONE
    mark: Any = (type(GONE), GONE)
    made: str = ""  # the unit that gave the name this object ("": the prelude)
    order: int = 0  # of the last state of an earlier attempt in it
    live: bool = False  # units of this attempt recorded a change since
    left: dict[str, Any] = field(default_factory=dict)
    """What the value's class left out of what it writes, when the name got this object."""


@dataclass(eq=False)
class _State:
    """The state a unit of an earlier attempt left a value in."""

    unit: str
    order: int
    how: str  # "changed" in place, "assigned" (another object), "deleted", or "begun" (see `began`)
    beside: tuple[str, ...]  # the units that ran then and could have changed it too
    around: tuple[str, ...]  # those that its unit ran inside of
    stands: bool  # its unit replays; otherwise this attempt runs it again


@dataclass
class _Running:
    code: Any  # () for a unit with no code of its own (a Kedi procedure), None when not known
    reached: set[Name]  # when it began: it can drop the name it changed a value by
    cancelled: bool = False  # it left no record of what it did


class Preludes:
    """The values of the preludes of a run's program and of the Kedi modules it imports.

    ``recorded``: the run's units (the engine's, as they are now). ``asked_again``: whether a
    finished approval is asked again when the run comes to it. ``conflict`` is told of a value
    that the records and this attempt cannot both be right about: it raises to stop the run, or
    returns for a run that goes on with the value as it is.

    The engine takes a unit's place in the order of the records while it holds :attr:`lock`.
    """

    def __init__(
        self,
        recorded: Mapping[str, RecordedUnit],
        *,
        asked_again: Callable[[str], bool],
        conflict: Callable[[str], None],
    ) -> None:
        self.lock = threading.RLock()
        self._recorded = recorded
        self._conflict = conflict
        self._modules: dict[str, Any] = {}  # each module's runtime
        self._main = ""  # the program, among them
        self._nested: set[str] = set()  # those of a program that a unit runs
        self._now = Values({})
        self._held: dict[Name, _Held] = {}
        self._objects: dict[codec.Reference, Any] = {}  # those that a state can name
        self._defined: dict[int, tuple[codec.Reference, Any]] = {}  # classes and functions
        self._restoring: dict[int, Any] = {}  # handlers that are told of recorded answers
        self._running: dict[str, _Running] = {}  # and those that were cancelled
        # What earlier attempts recorded, and this one has not undone:
        self._states: dict[Name, list[_State]] = {}  # in their order
        self._left_by: dict[str, set[Name]] = {}  # of the units not reached yet
        self._inside: dict[str, set[str]] = {}  # those units, by what they ran inside of
        self._named_in: dict[str, set[Name]] = {}  # the values whose states name a unit
        # Of a unit that ended, and may run again:
        self._ended: dict[str, int] = {}  # where it is in the order
        self._changed_before: dict[str, list[Name]] = {}  # what it had changed
        self._load(asked_again)

    def started(self, runtime: Any, *, nested: bool = False) -> None:
        """A program starts: its prelude has run, and those of its modules (a module's own code
        runs when it is imported, before the program does). ``nested``: a unit of the run runs it,
        and no record holds what it does to its own preludes, so a change of that stops the run."""
        with self.lock:
            modules = {runtime.module_name: runtime, **runtime._module_runtimes}
            if nested:
                modules = {f"{id(runtime)}>{name}": owner for name, owner in modules.items()}
                self._nested.update(modules)
            else:
                self._main = runtime.module_name
            self._modules.update(modules)
            self._look()
            names = [name for name in self._now.now if name[0] in modules]
            for name in names:
                value, held = self._now.now[name], self._as_held(name)
                if value is not held.value:
                    self._held[name] = _Held(
                        value, None, "", held.order, held.live, _left_out(value)
                    )
                    self._objects[(*name, "")] = value
                    if is_definition(value) and not nested:
                        self._defined.setdefault(id(value), ((*name, ""), value))
            self._mark_again(names)

    # The values as they are -------------------------------------------------------------------

    def _look(self) -> None:
        self._now = Values(self._modules, self._held)

    def _value(self, name: Name) -> Any:
        return self._now.now.get(name, GONE)

    def _as_held(self, name: Name) -> _Held:
        return self._held.get(name) or _Held()

    def _mark(self, name: Name, own: codec.Own) -> Any:
        """What tells one state of a value from another. Another prelude value in it counts by its
        name: what became of that one is a state of its own."""
        value = self._value(name)
        if value is GONE or is_definition(value):
            return type(value), id(value)
        if type(value) in ATOMS:
            return atom(value)
        found = contents(value, self._now.modules[name[0]], replace(own, whole=value))
        return hashlib.sha256(found).digest() if isinstance(found, bytes) else found

    def _mark_again(self, names: Iterable[Name]) -> None:
        own = self._own()
        for name in names:
            self._held[name].mark = self._mark(name, own)

    def _own(self, but: Iterable[Name] = ()) -> codec.Own:
        """The preludes' objects as the records hold them, for a value that holds one. ``but``:
        without these."""
        without = set(but)
        names = {
            id(held.value): ((*name, held.made), held.value)
            for name, held in reversed(self._held.items())
            if name not in without and _named(held.value) and self._value(name) is held.value
        }
        return codec.Own(names, self._defined)

    def own(self, ending: str | None = None) -> codec.Own:
        """The preludes' objects, for the record of a value that holds one. ``ending``: the unit
        whose record it is, which gave a name the object it stands for now, if none did before."""
        with self.lock:
            self._look()
            own = self._own()
            if ending is None:
                return own
            names = dict(own.names)
            for name, value in self._now.now.items():
                if value is not self._as_held(name).value and _named(value):
                    if self._mark(name, own) is not OPAQUE:  # it is recorded
                        names.setdefault(id(value), ((*name, ending), value))
            return codec.Own(names, self._defined)

    def known(self, reference: codec.Reference) -> Any:
        """The object that a record names, where nothing reads one that is not known yet."""
        with self.lock:
            return self._objects.get(reference)

    def find(self, reference: codec.Reference) -> Any:
        """The object that a record names."""
        module, key, made = reference
        with self.lock:
            if reference not in self._objects and self._recorded_by(made) is not None:
                # The value was given a later state only: nothing needed this one before.
                for name, how, value, _ in self._recorded_values(made):
                    if how == "assigned":
                        self._objects.setdefault((*name, made), value)
            found = self._objects.get(reference)
        if found is None:
            self._conflict(
                f"a recorded value holds {self._said((module, key))} as {self._label(made)} made "
                "it, which this attempt does not have"
            )
        return found

    def _changes(self, names: Iterable[Name]) -> dict[Name, Any]:
        """The values that are not as the records hold them, with their marks now."""
        own = self._own()
        changed = {}
        for name in names:
            held, value = self._as_held(name), self._value(name)
            if id(value) not in self._restoring:
                mark = self._mark(name, own)
                if _differs(held.value, held.mark, value, mark):
                    changed[name] = mark
        return changed

    def _holders(self, changed: Iterable[Name]) -> list[Name]:
        """The values that hold an object which lost its name, or got one, by these changes: they
        are written otherwise from here on."""
        moved: dict[int, Any] = {}
        for name in changed:
            before, now = self._as_held(name).value, self._value(name)
            if before is not now:
                moved.update({id(value): value for value in (before, now) if _named(value)})
        return [
            name
            for name, value in self._now.now.items()
            if moved
            and name not in changed
            and self._as_held(name).mark is not OPAQUE
            and codec.holds(value, moved)
        ]

    # A unit that runs -------------------------------------------------------------------------

    def begins(self, key: str, code: Any) -> None:
        """The unit's code runs now: what the values it can reach hold of it already, if an earlier
        attempt began it, is taken back or told, and they get the states of the units beside it."""
        with self.lock:
            self._look()
            twice = [name for name in self._named_in.get(key, ()) if self._names(name, key)]
            twice += [name for name, state in self._undo(key) if self._order(name) >= state.order]
            for name in dict.fromkeys(twice):
                self._conflict(
                    f"{self._said(name)} already holds what {self._label(key)} did to it, or part "
                    "of it, from the record of another unit, and that runs again now: the value "
                    "would have it twice"
                )
            reached = self._now.reach(code)
            self._catch_up(key, reached)
            self._running[key] = _Running(code, reached)

    def step(self, turn: str, code: tuple[Any, ...]) -> None:
        """A step of a harness's own runs the program's ``code`` inside ``turn``: what it changes
        is the turn's."""
        with self.lock:
            self._look()
            running = self._running[turn]
            running.code = (*running.code, *code)
            running.reached |= self._now.reach(running.code)
            self._catch_up(turn, running.reached)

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
            own = self._own()
            return {name: (self._value(name), self._mark(name, own)) for name in self._now.names}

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

    # A unit that ends -------------------------------------------------------------------------

    def leaves(self, unit: Any, *, done: bool) -> tuple[bytes | None, list[str]]:
        """``unit`` ends: what it did to the values, for the record it makes now, and the units
        inside it that an earlier attempt recorded and this one did not come to, if it is
        ``done``. (One that failed can still come to them, when it runs again.)"""
        self._look()
        ran = self._running.pop(unit.key, _Running(None, set()))
        stale = self._not_reached(unit.key) if done else []
        reached = self._reach(ran)
        changes = self._changes(reached if unit.kind == "python" else self._now.names)
        if not changes:
            return None, stale
        beside, around, runs = self._beside(unit.key), self._around(unit.key), self._runs()

        def could(units: dict[str, set[Name]], name: Name) -> tuple[str, ...]:
            # A change that no names show can be anyone's.
            anyone = name in changes and name not in reached
            return tuple(key for key, names in units.items() if anyone or name in names)

        said: dict[Name, _Said] = {}
        for name, mark in changes.items():
            if name in runs and (name not in reached or mark is BUSY):
                continue  # the change of one that runs on: its record will hold it
            if name[0] in self._nested:
                raise Unrecordable(
                    f"{unit.label} changed {name[1]!r} in the prelude of a program that runs inside "
                    "this one, and a durable run does not record that yet: a resume would go on "
                    "without it"
                )
            if mark is BUSY:
                raise Unrecordable(
                    f"{unit.label} ended, and a lock that {self._said(name)} takes to be written "
                    "is still held: what it holds cannot be recorded"
                )
            if mark is OPAQUE:
                raise Unrecordable(
                    f"{unit.label} left {self._said(name)} with something in it that pickle "
                    "cannot write, so a resume could not have it again. Make a value like that on "
                    "its first use, in a function that keeps it (functools.cache), or leave it "
                    "out of what its class's __getstate__ returns"
                )
            before, now = self._as_held(name).value, self._value(name)
            how = "changed" if now is before else "deleted" if now is GONE else "assigned"
            said[name] = how, could(beside, name), could(around, name)
        for name in self._holders(said):
            said[name] = "changed", could(beside, name), could(around, name)
        if not said:
            return None, stale
        place = self._place(unit, said)
        for name, (how, *_) in said.items():
            held, value = self._as_held(name), self._value(name)
            self._held[name] = _Held(
                value,
                None,
                unit.key if how == "assigned" else held.made,
                held.order if place is None else place,
                held.live or place is None,
                _left_out(value) if how == "assigned" else held.left,
            )
        self._mark_again(said)
        self._changed_before[unit.key] = list(said)
        if place is not None:
            self._ended[unit.key] = place
        else:
            self._ended.pop(unit.key, None)
        return pickle.dumps((place, said, self._dumped(unit, said))), stale

    def recorded(self, key: str, seq: int) -> None:
        """The record of what the unit left is the ``seq``-th."""
        self._ended.setdefault(key, seq)

    def began(self, key: str) -> bytes | None:
        """For the record that a unit starts: if it had ended before, where, and what it had
        changed. The records after that one hold its work."""
        said: dict[Name, _Said] = {
            name: ("begun", (), ()) for name in self._changed_before.get(key, ())
        }
        return pickle.dumps((self._ended[key], said, {})) if said else None

    def _place(self, unit: Any, names: Iterable[Name]) -> int | None:
        """Where the states ``unit`` leaves come in the order (None: last, by its record)."""
        after = [
            (state.order, name)
            for name in names
            for state in self._waiting(name)
            if state.stands and not within(state.unit, unit.key)
        ]
        if not after:
            return None
        ended = self._ended.get(unit.key, 0)
        if ended < min(after)[0] and all(self._order(name) < ended for name in names):
            return ended  # it ended there before, and what was recorded after it holds its work
        name = min(after)[1]
        self._conflict(
            f"{unit.label} changed {self._said(name)}, and what "
            f"{self._label(self._waiting(name)[0].unit)} did to it in an earlier attempt is not "
            "back yet: one of the two changes would be lost"
        )
        return None

    def _dumped(self, unit: Any, said: Mapping[Name, _Said]) -> dict[str, Any]:
        """The values, those of one module in one pickle: an object that two of them hold stays
        one. One that is new is written where it is met first, so what is new comes first."""
        own = self._own([name for name, (how, *_) in said.items() if how != "changed"])
        names_now = dict(own.names)
        own = replace(own, names=names_now)
        dumped = {}
        for module in dict.fromkeys(module for module, _ in said):
            owner = self._now.modules[module]
            names = [n for n, (how, *_) in said.items() if n[0] == module and how != "deleted"]
            names.sort(key=lambda name: said[name][0] != "assigned")
            values = [self._value(name) for name in names]
            changed = [self._value(name) for name in names if said[name][0] == "changed"]
            data = {name: self._data(name) for name in names if said[name][0] == "changed"}
            try:
                dumped[module] = names, codec.dump_own([data, *values], owner, own, changed)
            except Exception as error:  # what another unit put in one just now
                raise Unrecordable(
                    f"{unit.label} left a value of the prelude that a durable run cannot record: "
                    f"{error}"
                ) from error
            for name in names:  # a value of another module can hold a new one too
                value = self._value(name)
                if said[name][0] == "assigned" and _named(value):
                    names_now.setdefault(id(value), ((*name, unit.key), value))
        return dumped

    def _data(self, name: Name) -> dict[str, Any] | None:
        """The plain data that a value's class leaves out of what it writes. None when a client
        that it leaves out is another than it was: the data can be about that."""
        left, was = left_out(self._value(name)), self._as_held(name).left
        if any(not is_data(value) and was.get(key) is not value for key, value in left.items()):
            return None
        return {key: value for key, value in left.items() if is_data(value)}

    # A unit that replays ----------------------------------------------------------------------

    def restore(self, key: str) -> None:
        """The unit replays: the values get the states that it and the units inside it left."""
        with self.lock:
            due: dict[Name, _State] = {}
            for unit in (key, *self._inside.pop(key, ())):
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
                if state.order <= held.order:
                    del due[name]
                elif held.live:
                    del due[name]
                    self._conflict(
                        f"{self._said(name)} was changed in this attempt before {self._label(key)} "
                        "replayed, which changed it too: one of the two changes would be lost"
                    )
            self._put(due, key)

    def _catch_up(self, key: str, reached: Iterable[Name]) -> None:
        """Give the values that a unit can reach the states of the units that ran beside it."""
        if not self._states:
            return
        until = self._ended.get(key, inf)
        due = {}
        for name in reached:
            for state in self._waiting(name):
                if state.order >= until or not state.stands or not self._all_done(state.around):
                    break  # what comes next holds this one's work too
                due[name] = state
        self._put(due, key)

    def _all_done(self, keys: Iterable[str]) -> bool:
        return all(self._done(key) for key in keys)

    def _done(self, key: str) -> bool:
        record = self._recorded.get(key)
        return record is not None and record.status == "done"

    def _recorded_by(self, unit: str) -> bytes | None:
        record = self._recorded.get(unit)
        return None if record is None else record.prelude

    def _put(self, due: Mapping[Name, _State], key: str) -> None:
        if not due:
            return
        self._look()
        beside, own = self._beside(key), self._own()
        for name in due:
            held = self._as_held(name)
            others = [other for other, names in beside.items() if name in names]
            now = self._value(name), self._mark(name, own)
            if others and _differs(held.value, held.mark, *now):
                self._conflict(
                    f"{self._said(name)} gets the state that {self._label(due[name].unit)} left it "
                    f"in, and {self._label(others[0])} is changing it now: that change would be "
                    "lost"
                )
        for unit in sorted({state.unit for state in due.values()}, key=self._ended.__getitem__):
            for name, how, value, data in self._recorded_values(unit):
                if name in due and due[name].unit == unit:
                    self._give(name, due[name], value, data)
                elif how == "assigned":  # another value can hold it
                    self._objects.setdefault((*name, unit), value)
        self._look()
        self._mark_again(due)

    def _recorded_values(self, unit: str) -> Iterator[tuple[Name, str, Any, Any]]:
        """The values the unit left, how, and the data that their classes leave out (see
        :meth:`_data`): those that are new objects first."""
        _, said, dumped = pickle.loads(cast("bytes", self._recorded_by(unit)))
        yield from ((name, how, GONE, None) for name, (how, *_) in said.items() if how == "deleted")
        for module, (names, written) in dumped.items():
            values = codec.load_own(written, self._now.modules[module], self.find)
            data = next(values)
            for name, value in zip(names, values):
                yield name, said[name][0], value, data.get(name)

    def _give(self, name: Name, state: _State, value: Any, data: dict[str, Any] | None) -> None:
        held, now = self._as_held(name), self._value(name)
        passed = [s for s in self._waiting(name) if s.order <= state.order]
        made = next((s.unit for s in reversed(passed) if s.how == "assigned"), None)
        left = held.left
        if value is GONE or made is not None or not fill(now, value, data):
            shared = (
                made is None and _named(now) and codec.holds(self._others(name), {id(now): now})
            )
            if value is not GONE and shared:
                self._conflict(
                    f"{self._said(name)} cannot be given its recorded state in place "
                    f"({type(now).__name__}), and another value of the prelude holds it: that one "
                    "would keep the old state"
                )
            _set(self._now.modules, name, value)
            now, left = value, _left_out(value)
        made = held.made if made is None else made
        self._held[name] = _Held(now, None, made, state.order, held.live, left)
        if _named(now):
            self._objects[(*name, made)] = now

    def _others(self, name: Name) -> list[Any]:
        return [value for other, value in self._now.now.items() if other != name]

    # What earlier attempts recorded -------------------------------------------------------------

    def _load(self, asked_again: Callable[[str], bool]) -> None:
        for key, unit in self._recorded.items():
            place, said, _ = pickle.loads(unit.prelude) if unit.prelude else (None, {}, {})
            if place is not None or unit.status != "started":
                self._ended[key] = unit.seq if place is None else place
            if not said:
                continue
            stands = unit.status != "started" and self._stands(key, asked_again)
            for name, (how, beside, inside) in said.items():
                state = _State(key, self._ended[key], how, beside, inside, stands)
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
        undone = [(name, self._state(name, key)) for name in self._left_by.pop(key, ())]
        for name, state in undone:
            self._states[name].remove(state)
        if undone:
            self._changed_before[key] = [name for name, _ in undone]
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
                        "record of another unit, and that is no part of the run any more"
                    )

    def void_from(self, seq: int) -> None:
        """A lenient run does again what was recorded from ``seq`` on."""
        with self.lock:
            for key in [k for k, unit in list(self._recorded.items()) if unit.seq >= seq]:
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

    def _waiting(self, name: Name) -> list[_State]:
        """The states the value was not given yet, in their order."""
        order = self._order(name)
        return [state for state in self._states.get(name, ()) if state.order > order]

    def _names(self, name: Name, key: str) -> bool:
        return any(state.stands and key in state.beside for state in self._states.get(name, ()))

    def _order(self, name: Name) -> int:
        return self._as_held(name).order

    # Words --------------------------------------------------------------------------------------

    def _said(self, name: Name) -> str:
        module, key = name
        return f"the prelude's {key!r}" + ("" if module == self._main else f" (of {module})")

    def _label(self, key: str) -> str:
        record = self._recorded.get(key)
        return key if record is None else record.label


_Said = tuple[str, tuple[str, ...], tuple[str, ...]]
"""What a record says of a value, beside the value: a state's ``how``, ``beside`` and ``around``."""


def _fixed(value: Any) -> bool:
    """Whether nothing in the value can change (that of a class or a function is a value of its
    own)."""
    return value is GONE or type(value) in ATOMS or is_definition(value)


def _named(value: Any) -> bool:
    """Whether another value that holds this object is written with its name: it must hold the same
    object after a resume."""
    return not _fixed(value) and is_changeable(type(value))


def _left_out(value: Any) -> dict[str, Any]:
    return {} if value is GONE else left_out(value)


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
    for nested in path[:-1]:
        keeper = getattr(keeper, nested)
    if value is GONE:
        delattr(keeper, path[-1])
    else:
        setattr(keeper, path[-1], value)
