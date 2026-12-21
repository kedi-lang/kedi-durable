"""What Python in the program body does to the prelude's own values.

The prelude runs again on every attempt, so a list it defines starts empty again. A replayed line
does not run, so what the line (or a prelude function it calls) did to that list must be done
again from its record, as for a program binding. Which values a line can reach is told from the
names in its code, and in the code of the prelude functions it names.

Not seen: a value pickle cannot write (a connection, a lock), state inside an imported module, and
what a *tool* changes in the prelude (its unit records its result only).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from functools import lru_cache
from types import CodeType, FunctionType, ModuleType
from typing import Any

from . import codec


@lru_cache(maxsize=4096)
def _names_in(code: CodeType) -> frozenset[str]:
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            names |= _names_in(constant)
    return frozenset(names)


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
        function = value
        while not isinstance(function, FunctionType) and hasattr(function, "__wrapped__"):
            function = function.__wrapped__
        if isinstance(function, FunctionType):
            while hasattr(function, "__wrapped__") and isinstance(
                function.__wrapped__, FunctionType
            ):
                pending.extend(_names_in(function.__code__))
                function = function.__wrapped__
            if function.__globals__ is namespace:
                pending.extend(_names_in(function.__code__))
        elif not isinstance(value, (type, ModuleType)):
            found[name] = value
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
        self._changes: dict[tuple[int, str], str] = {}

    def __enter__(self) -> Watch:
        self._token = _inner.set(self._changes)
        return self

    def __exit__(self, *_: object) -> None:
        _inner.reset(self._token)

    def record(self) -> dict[str, tuple[Any, str]]:
        """What changed: each value now, and the fingerprint of the state it was changed from."""
        changed: dict[str, tuple[Any, str]] = {}
        for name, (value, snap) in self._before.items():
            if not dict.__contains__(self._namespace, name):
                continue
            now = dict.__getitem__(self._namespace, name)
            if snap is codec.OPAQUE:
                continue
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
