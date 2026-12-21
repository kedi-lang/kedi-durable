"""What Python in the program body does to the prelude's own values.

The prelude runs again on every attempt, so a list it defines starts empty again. A replayed line
does not run, so what the line did to that list, itself or through the prelude's functions and
classes, must be done again from its record, as for a program binding. Which values a line can
reach is told from names: those in its code, and in the code of the functions, methods and
classes it reaches through them.

Not seen: a value pickle cannot write (a connection, a lock), and what a closure or a module
keeps to itself.

What a *tool* or a hook's handler changes in the prelude is not recorded yet: its unit records
its result only, so a resume would lose the change without an error. Until it is recorded,
:class:`Guard` tells that it happened, and the run stops.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, partial
from types import (
    BuiltinFunctionType,
    CellType,
    CodeType,
    FunctionType,
    MethodType,
    ModuleType,
)
from typing import Any

from . import codec


@lru_cache(maxsize=4096)
def _names_in(code: CodeType) -> frozenset[str]:
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            names |= _names_in(constant)
    return frozenset(names)


def _functions(value: Any, *, deep: bool = True) -> list[FunctionType]:
    """The functions ``value`` runs when code uses it: itself, what it wraps, a class's methods,
    or those of what a container or a partial holds."""
    if isinstance(value, FunctionType):
        wrapped = getattr(value, "__wrapped__", None)
        cells = [cell.cell_contents for cell in value.__closure__ or () if cell != _EMPTY]
        held = [cell for cell in cells if isinstance(cell, FunctionType)]
        return [value, *(_functions(wrapped) if wrapped is not None else []), *held]
    if isinstance(value, (staticmethod, classmethod, MethodType)):
        return _functions(value.__func__)
    if isinstance(value, property):
        return [f for part in (value.fget, value.fset, value.fdel) for f in _functions(part)]
    if isinstance(value, partial):
        return _functions(value.func)
    if isinstance(value, type):
        return [
            function
            for base in value.__mro__
            for member in list(vars(base).values())
            if not isinstance(member, type)
            for function in _functions(member, deep=False)
        ]
    if deep and isinstance(value, (list, tuple, set, frozenset, dict)) and len(value) <= 1000:
        items = value.values() if isinstance(value, dict) else value
        return [
            function
            for item in list(items)
            if isinstance(item, (FunctionType, MethodType, partial, type))
            for function in _functions(item, deep=False)
        ]
    wrapped = getattr(value, "__wrapped__", None)
    return _functions(wrapped, deep=False) if isinstance(wrapped, FunctionType) else []


_EMPTY = CellType()


def _reachable(namespace: Mapping[str, Any], names: Iterable[str]) -> dict[str, Any]:
    """The prelude's data that code naming ``names`` can reach, by name."""
    found: dict[str, Any] = {}
    seen: set[str] = set()
    pending = list(names)
    while pending:
        name = pending.pop()
        if name in seen or name.startswith("__") or not dict.__contains__(namespace, name):
            continue
        seen.add(name)
        value = dict.__getitem__(namespace, name)
        if isinstance(value, ModuleType):
            continue
        runs = _functions(value)
        if not isinstance(value, (type, FunctionType)):
            found[name] = value
            runs += _functions(type(value))
        for function in runs:
            if function.__globals__ is namespace:
                pending.extend(_names_in(function.__code__))
    return found


_inner: ContextVar[dict[tuple[int, str], str] | None] = ContextVar(
    "kedi_durable_inner_prelude", default=None
)
"""The prelude values that Python inside a running Python unit changed, by the prelude's id and the
value's name, with the fingerprint each was changed from: the outer unit records them."""


_lock = threading.Lock()
_busy: Counter[tuple[int, str]] = Counter()
"""The prelude values a Python unit that runs now may be changing, by the prelude's id and the
value's name."""
_written: Counter[tuple[int, str]] = Counter()
"""How many Python units that could write each prelude value have ended, live or replayed."""
_units = {"running": 0, "ended": 0}
"""Python units running now, and ended so far: one may have given the prelude a new name."""


def wrote(namespace: Any, names: Iterable[str]) -> None:
    """A Python unit wrote these prelude values, or could have: its record holds what it did."""
    with _lock:
        _written.update((id(namespace), name) for name in names)
        _units["ended"] += 1


class Watch:
    """The prelude values one Python unit can change, as they were before it ran."""

    def __init__(self, runtime: Any, names: Iterable[str]) -> None:
        self._runtime = runtime
        self._namespace = runtime._prelude_env if isinstance(runtime._prelude_env, dict) else {}
        self._before = {
            name: (value, codec.snapshot(value, runtime))
            for name, value in _reachable(self._namespace, names).items()
        }
        self._changes: dict[tuple[int, str], str] = {}

    @contextmanager
    def running(self) -> Iterator[None]:
        """While the line runs: units inside it report what they change in the prelude."""
        keys = [(id(self._namespace), name) for name in self._before]
        with _lock:
            _busy.update(keys)
            _units["running"] += 1
        token = _inner.set(self._changes)
        try:
            yield
        finally:
            _inner.reset(token)
            with _lock:
                _written.update(keys)
                _busy.subtract(keys)
                _units["running"] -= 1
                _units["ended"] += 1

    def record(self) -> dict[str, tuple[Any, str]]:
        """What changed: each value now, and the fingerprint of the state it was changed from."""
        changed: dict[str, tuple[Any, str]] = {}
        for name, (value, snap) in self._before.items():
            if not dict.__contains__(self._namespace, name):
                continue
            now = dict.__getitem__(self._namespace, name)
            if snap is codec.OPAQUE or codec.snapshot(now, self._runtime) is codec.OPAQUE:
                continue  # pickle cannot write it: a client the prelude makes on first use
            if snap is codec.SKIP:
                if now is value or (type(now) is type(value) and now == value):
                    continue
                changed[name] = (now, codec.state(value, self._runtime) or "")
            elif codec.snapshot(now, self._runtime) != snap:
                changed[name] = (now, codec.fingerprint(snap))
        for (owner, name), start in self._changes.items():
            if name in changed:
                continue
            if owner != id(self._namespace):
                raise codec.Unrecordable(
                    f"Python it calls in an imported module changed {name!r}, a value of that "
                    "module's prelude, which a resume could not restore"
                )
            changed[name] = (dict.__getitem__(self._namespace, name), start)
        report(self._namespace, {name: start for name, (_, start) in changed.items()})
        return changed


def report(namespace: Any, changed: Mapping[str, str]) -> None:
    """Tell the Python unit around this one what it changed: that unit replays without it."""
    outer = _inner.get()
    if outer is not None:
        for name, start in changed.items():
            outer.setdefault((id(namespace), name), start)


_CODE = (ModuleType, type, FunctionType, MethodType, BuiltinFunctionType)


def _data(namespace: Any) -> dict[str, Any]:
    """The prelude's values that are not its code: what a tool or a handler could change."""
    return {
        name: value
        for name, value in list(dict.items(namespace))
        if not name.startswith("__") and not isinstance(value, _CODE)
    }


class Guard:
    """Every value of the prelude, the program's and its imported modules', as it was before
    Python ran that the run replays from a record without recording what it does to them: a
    tool, or a hook's handlers."""

    def __init__(self, runtime: Any) -> None:
        runtimes = [runtime, *getattr(runtime, "_module_runtimes", {}).values()]
        self._before: list[tuple[Any, Any, dict[str, tuple[Any, Any]], dict[str, int]]] = []
        self._ended = _units["ended"]
        seen: set[int] = set()
        for owner in runtimes:
            namespace = getattr(owner, "_prelude_env", None)
            if not isinstance(namespace, dict) or id(namespace) in seen:
                continue
            seen.add(id(namespace))
            values = {
                name: (value, codec.snapshot(value, owner))
                for name, value in _data(namespace).items()
            }
            with _lock:
                written = {name: _written[(id(namespace), name)] for name in values}
            self._before.append((owner, namespace, values, written))

    def changed(self) -> list[str]:
        """The values that differ now, by name. Left out: one a Python unit wrote meanwhile (its
        record holds that), and one pickle could not write before (a connection), or that was a
        plain value and is such an object now (a client made on first use)."""
        names: list[str] = []
        with _lock:
            python_ran = bool(_units["running"]) or _units["ended"] != self._ended
        for owner, namespace, values, written in self._before:
            now = _data(namespace)
            for name in values.keys() | now.keys():
                key = (id(namespace), name)
                with _lock:
                    if _busy[key] or _written[key] != written.get(name, 0):
                        continue
                if name not in values or name not in now:
                    if not python_ran:  # a name a Python unit made or removed is in its record
                        names.append(name)
                    continue
                value, snap = values[name]
                after = codec.snapshot(now[name], owner)
                if snap is codec.OPAQUE or (after is codec.OPAQUE and snap is codec.SKIP):
                    continue  # a client made on first use: every attempt makes its own
                if after is codec.OPAQUE:
                    names.append(name)  # a value that could be written, and now cannot
                elif snap is codec.SKIP or after is codec.SKIP:
                    same = now[name] is value or (
                        type(now[name]) is type(value) and now[name] == value
                    )
                    if not same:
                        names.append(name)
                elif after != snap:
                    names.append(name)
        return sorted(names)
