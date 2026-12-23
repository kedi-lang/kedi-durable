"""What Python in the program body does to the prelude's own values.

The prelude runs again on every attempt, so a list it defines starts empty again. A replayed line
does not run, so what the line did to that list, itself or through the prelude's functions and
classes, must be done again from its record, as for a program binding. Which values a line can
reach is told from names: those in its code, and in the code of the functions, methods and
classes it reaches through them.

Not seen: a value pickle cannot write (a connection, a lock), and what a closure or a module
keeps to itself.
"""

from __future__ import annotations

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
from .bindings import change_in_place
from .engine import Divergence, DurableRun
from .writes import Target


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


class Watch:
    """The prelude values one Python unit can change, as they were before it ran."""

    def __init__(self, runtime: Any, names: Iterable[str]) -> None:
        self._runtime = runtime
        self._namespace = runtime._prelude_env if isinstance(runtime._prelude_env, dict) else {}
        self._before = {
            name: (value, codec.snapshot(value, runtime))
            for name, value in _reachable(self._namespace, names).items()
        }
        self._after: dict[str, tuple[Any, Any]] = {}
        self._changes: dict[tuple[int, str], str] = {}

    def found(self) -> dict[Target, tuple[Any, Any]]:
        """The values, each with its mark, as they were."""
        return {
            ("prelude", id(self._namespace), name): (value, codec.marked(value, snap))
            for name, (value, snap) in self._before.items()
        }

    def left(self) -> dict[Target, Any]:
        """The line is over: the marks of the values as it left them."""
        for name in self._before:
            now = dict.get(self._namespace, name)
            self._after[name] = now, codec.snapshot(now, self._runtime)
        return {
            ("prelude", id(self._namespace), name): codec.marked(now, snap)
            for name, (now, snap) in self._after.items()
        }

    @contextmanager
    def running(self) -> Iterator[None]:
        """While the line runs: units inside it report what they change in the prelude."""
        token = _inner.set(self._changes)
        try:
            yield
        finally:
            _inner.reset(token)

    def record(self) -> dict[str, tuple[Any, str]]:
        """What changed: each value now, and the fingerprint of the state it was changed from."""
        changed: dict[str, tuple[Any, str]] = {}
        for name, (value, snap) in self._before.items():
            now, after = self._after[name]
            if not dict.__contains__(self._namespace, name):
                continue
            if snap is codec.OPAQUE or after is codec.OPAQUE:
                continue  # pickle cannot write it: a client the prelude makes on first use
            if codec.marked(now, after) != codec.marked(value, snap):
                start = codec.state(value, self._runtime) if snap is codec.SKIP else None
                changed[name] = (now, start or codec.fingerprint(snap))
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


class Replay:
    """What a line's record did to the prelude's values, done again."""

    def __init__(self, runtime: Any, changes: Mapping[str, tuple[Any, str]]) -> None:
        self._runtime = runtime
        self._namespace = runtime._prelude_env
        self._changes = changes

    def found(self) -> dict[Target, tuple[Any, Any]]:
        now = {name: dict.get(self._namespace, name) for name in self._changes}
        return {
            ("prelude", id(self._namespace), name): (value, codec.mark(value, self._runtime))
            for name, value in now.items()
        }

    def left(self) -> dict[Target, Any]:
        return {target: mark for target, (_, mark) in self.found().items()}

    def apply(self, run: DurableRun, label: str) -> None:
        for name, (value, start) in self._changes.items():
            now = dict.get(self._namespace, name)
            if codec.state(now, self._runtime) != start:
                raise run.stop(
                    Divergence(
                        f"{label} changed {name!r}, a value of the prelude, and on resume it is "
                        "not in the state it was changed from: a tool changed it, which no record "
                        "holds, or the prelude makes it differently now. The run stops rather "
                        "than go on with another value."
                    )
                )
            if not change_in_place(now, value):
                dict.__setitem__(self._namespace, name, value)
        report(self._namespace, {name: start for name, (_, start) in self._changes.items()})


def report(namespace: Any, changed: Mapping[str, str]) -> None:
    """Tell the Python unit around this one what it changed: that unit replays without it."""
    outer = _inner.get()
    if outer is not None:
        for name, start in changed.items():
            outer.setdefault((id(namespace), name), start)


CODE = (ModuleType, type, FunctionType, BuiltinFunctionType)
"""What a namespace holds besides its data."""


def data(namespace: Any) -> dict[str, Any]:
    """The prelude's values that are not its code: what a tool or a handler could change."""
    return {
        name: value
        for name, value in list(dict.items(namespace))
        if not name.startswith("__") and not isinstance(value, CODE)
    }
