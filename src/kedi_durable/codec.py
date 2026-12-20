"""How a durable run stores Python values: pickle that names the program's own classes.

What a Python execution leaves behind, and what a tool returns, is recorded with pickle, so it
replays as the same kind of object. Pickle finds a class or function by its module, and what a
Kedi program defines has no module another process can import: a ``~Type`` lives in a module
named after its memory address, and a class or function from the prelude claims ``builtins``.
Those are written by the name the program gives them, and looked up in the program again on
replay, after its prelude has run.

A pending promise in a recorded value is resolved first: the record holds what it resolved to.

A journal holds pickles, and loading a pickle can run code: load only journals you wrote.
"""

from __future__ import annotations

import hashlib
import io
import pickle
import sys
from contextvars import ContextVar
from types import FunctionType
from typing import Any

from kedi.promise import KediPromise, force

from .engine import DurableError

_SYNTHETIC_MODULE = "_kedi_type_introspection_"


class Unrecordable(DurableError):
    """A value cannot be recorded, so the unit that produced it cannot be replayed."""


class _Lazy(Exception):
    """A snapshot met a pending promise, which it must not resolve."""


def _importable(obj: Any) -> bool:
    module_name = getattr(obj, "__module__", None)
    if not module_name or module_name.startswith(_SYNTHETIC_MODULE):
        return False
    target: Any = sys.modules.get(module_name)
    for part in getattr(obj, "__qualname__", "").split("."):
        if target is None or part == "<locals>":
            return False
        target = getattr(target, part, None)
    return target is obj


def _spaces(runtime: Any) -> list[tuple[str, Any]]:
    """Where the program binds classes and functions by name, innermost type scope first."""
    spaces: list[tuple[str, Any]] = [
        ("type", layer) for layer in reversed(getattr(runtime, "_type_env_stack", None) or [])
    ]
    for space in ("prelude", "import"):
        mapping = getattr(runtime, f"_{space}_env", None)
        if mapping:
            spaces.append((space, mapping))
    return spaces


def _program_names(runtime: Any) -> dict[int, tuple[str, str]]:
    found: dict[int, tuple[str, str]] = {}
    for space, mapping in _spaces(runtime):
        for name, value in dict.items(mapping):
            if isinstance(value, (type, FunctionType)) and id(value) not in found:
                found[id(value)] = (space, name)
    return found


def _resolve(runtime: Any, space: str, name: str) -> Any:
    for kind, mapping in _spaces(runtime):
        if kind == space and dict.__contains__(mapping, name):
            return dict.__getitem__(mapping, name)
    raise Unrecordable(
        f"a recorded value uses {name!r} from the program's {space}, which the program no "
        "longer defines; resume with the program the run started with"
    )


def _same(value: Any) -> Any:
    return value


_loading: ContextVar[Any] = ContextVar("kedi_durable_loading")
"""The running program a value is being loaded into, where a recorded name is looked up."""


def _named(space: str, name: str) -> Any:
    """What a pickle holds in place of a class or function the program defines."""
    return _resolve(_loading.get(), space, name)


class _Pickler(pickle.Pickler):
    def __init__(self, file: io.BytesIO, runtime: Any, *, resolve_promises: bool) -> None:
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self._runtime = runtime
        self._names: dict[int, tuple[str, str]] | None = None
        self._resolve_promises = resolve_promises

    def _by_name(self, obj: Any) -> Any:
        if _importable(obj):
            return NotImplemented
        if self._names is None:
            self._names = _program_names(self._runtime)
        found = self._names.get(id(obj))
        if found is not None:
            return _named, found
        if (getattr(obj, "__module__", None) or "").startswith(_SYNTHETIC_MODULE):
            # Pickle would name its module, which only this process has.
            raise Unrecordable(
                f"the Kedi type {obj.__qualname__!r} is not bound by that name where the run "
                "can find it again (a type private to an imported module?); export it"
            )
        kind = "class" if isinstance(obj, type) else "function"
        raise Unrecordable(
            f"the {kind} {obj.__qualname__!r} has no name the run can find it by again (a lambda, "
            "or one defined inside a function or a Python block?); define it in the prelude"
        )

    def reducer_override(self, obj: Any) -> Any:
        # Not ``persistent_id``: pickle calls that for every number and string in a value. It
        # calls this only for what is neither, so copying a list of 100,000 numbers stays in C.
        if isinstance(obj, (type, FunctionType)):
            return self._by_name(obj)
        if isinstance(obj, KediPromise):
            if not self._resolve_promises:
                raise _Lazy
            return _same, (force(obj),)
        return NotImplemented


def dumps(value: Any, runtime: Any, *, what: str) -> bytes:
    """Pickle ``value``. ``what`` names the unit in the error when the value cannot be."""
    buffer = io.BytesIO()
    try:
        _Pickler(buffer, runtime, resolve_promises=True).dump(value)
    except Unrecordable as error:
        raise Unrecordable(f"{what} left a value a durable run cannot record: {error}") from error
    except Exception as error:
        raise Unrecordable(
            f"{what} left a value a durable run cannot record ({error}). Keep values like this "
            "in the prelude, which runs on every attempt, or make them data (for example "
            "list(...) for a generator)."
        ) from error
    return buffer.getvalue()


def loads(data: bytes, runtime: Any) -> Any:
    token = _loading.set(runtime)
    try:
        return pickle.loads(data)  # a journal this program wrote (see the module docstring)
    finally:
        _loading.reset(token)


SKIP = object()
"""A snapshot of a value whose identity tells whether it changed (an immutable value)."""

OPAQUE = object()
"""A snapshot of a value that cannot be pickled, or that holds a pending promise."""

IMMUTABLE = (str, bytes, int, float, complex, bool, type(None))


class _Canonical(_Pickler):
    """Pickle that writes equal contents as equal bytes, in any process: no memo (so sharing
    inside a value does not show), and a set's elements in a fixed order."""

    def __init__(self, file: io.BytesIO, runtime: Any) -> None:
        super().__init__(file, runtime, resolve_promises=False)
        self.fast = True

    def reducer_override(self, obj: Any) -> Any:
        if isinstance(obj, (set, frozenset)):
            return type(obj), (sorted(obj, key=lambda item: _canonical(item, self._runtime)),)
        return super().reducer_override(obj)


def _canonical(value: Any, runtime: Any) -> bytes:
    buffer = io.BytesIO()
    _Canonical(buffer, runtime).dump(value)
    return buffer.getvalue()


def snapshot(value: Any, runtime: Any) -> Any:
    """What a binding holds, to tell later whether code changed it in place. Never resolves a
    promise."""
    return SKIP if isinstance(value, IMMUTABLE) else _contents(value, runtime)


def state(value: Any, runtime: Any) -> str | None:
    """The fingerprint of what ``value`` holds now, to tell on replay whether a binding is in the
    state a unit found it in. None when that cannot be told (see :data:`OPAQUE`)."""
    contents = _contents(value, runtime)
    return None if contents is OPAQUE else fingerprint(contents)


def _contents(value: Any, runtime: Any) -> Any:
    try:
        return _canonical(value, runtime)
    except Exception:  # noqa: BLE001 - not picklable, a pending promise, or a cycle
        pass
    # A value that refers to itself has no memo-free pickle; plain pickle still tells a change.
    buffer = io.BytesIO()
    try:
        _Pickler(buffer, runtime, resolve_promises=False).dump(value)
    except Exception:  # noqa: BLE001 - not picklable, or a pending promise
        return OPAQUE
    return buffer.getvalue()


def fingerprint(snap: bytes) -> str:
    return hashlib.sha256(snap).hexdigest()[:24]
