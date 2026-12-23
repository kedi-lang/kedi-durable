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

import gc
import hashlib
import io
import operator
import pickle
import sys
from contextvars import ContextVar
from itertools import compress
from types import BuiltinFunctionType, FunctionType, MappingProxyType, MethodType, ModuleType
from typing import Any

from kedi.artifacts.models import ArtifactHandle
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


def _inventory_session(handle: Any) -> str:
    """The session of the run's inventory that holds ``handle``'s artifact."""
    from .seam import active_run

    run = active_run()
    session = run.artifacts.session_of(handle.manager) if run and run.artifacts else None
    if session is None:
        raise Unrecordable(
            f"the artifact {handle.ref.ref_id} is in an inventory this durable run does not keep"
        )
    return session


def _artifact(session: str, ref_id: str) -> Any:
    """What a pickle holds in place of an artifact handle: the same artifact, in the inventory
    the run reopened."""
    from .seam import active_run

    run = active_run()
    manager = run.artifacts.manager(session) if run and run.artifacts else None
    if manager is None:
        raise Unrecordable(
            f"a recorded value holds the artifact {ref_id} of the inventory {session}, which "
            "this attempt has not opened"
        )
    from kedi.artifacts.errors import ArtifactNotFoundError

    try:
        return manager.handle(ref_id)
    except ArtifactNotFoundError as error:
        raise Unrecordable(
            f"a recorded value holds the artifact {ref_id}, which the run's inventory {session} "
            "does not hold"
        ) from error


def _read_only(mapping: dict[Any, Any]) -> Any:
    """A read-only view of ``mapping``, which pickle cannot write as it is (Kedi hands hooks and
    approval handlers their arguments so)."""
    return MappingProxyType(mapping)


_loading: ContextVar[Any] = ContextVar("kedi_durable_loading")
"""The running program a value is being loaded into, where a recorded name is looked up."""


def _named(space: str, name: str) -> Any:
    """What a pickle holds in place of a class or function the program defines."""
    return _resolve(_loading.get(), space, name)


class _Naming:
    """What the picklers share: the program's classes and functions written by name, and what
    becomes of a pending promise."""

    _runtime: Any
    _names: dict[int, tuple[str, str]] | None
    _resolve_promises: bool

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
        if isinstance(obj, ArtifactHandle):
            return _artifact, (_inventory_session(obj), obj.ref.ref_id)
        if type(obj) is MappingProxyType:
            return _read_only, (dict(obj),)
        if isinstance(obj, KediPromise):
            if not self._resolve_promises:
                raise _Lazy
            return _same, (force(obj),)
        return NotImplemented


class _Pickler(_Naming, pickle.Pickler):
    def __init__(
        self, file: io.BytesIO, runtime: Any, *, resolve_promises: bool, fast: bool = False
    ) -> None:
        pickle.Pickler.__init__(self, file, protocol=pickle.HIGHEST_PROTOCOL)
        self._runtime = runtime
        self._names = None
        self._resolve_promises = resolve_promises
        self.fast = fast


class _SortedSets(_Naming, pickle._Pickler):  # pyright: ignore[reportPrivateUsage]
    """Pickle that writes a set's items in a fixed order, and no memo. It is pickle's Python
    implementation: the C one never hands a set to ``reducer_override``, and writes it in the
    order it iterates, which for strings differs between processes (the hash seed)."""

    def __init__(self, file: io.BytesIO, runtime: Any) -> None:
        pickle._Pickler.__init__(self, file, protocol=pickle.HIGHEST_PROTOCOL)  # pyright: ignore[reportPrivateUsage]
        self._runtime = runtime
        self._names = None
        self._resolve_promises = False
        self.fast = True

    def reducer_override(self, obj: Any) -> Any:
        if isinstance(obj, (set, frozenset)):
            items = sorted(obj, key=lambda item: _canonical(item, self._runtime))
            return type(obj), (items,), getattr(obj, "__dict__", None) or None
        if type(obj) in (list, dict) and not _holds_set(obj):
            # Most of a value holds no set: C pickle writes that part, fast and the same anywhere.
            # (Not a tuple: the arguments this returns are one.)
            return _written, (_fast_pickle(obj, self._runtime),)
        return super().reducer_override(obj)


def _written(data: bytes) -> Any:
    """Stands for a part of a value written by C pickle (in a copy, which is never loaded)."""
    raise NotImplementedError


_ATOMS = frozenset({str, bytes, bytearray, int, float, complex, bool, type(None)})
_NOT_CONTENTS = (type, ModuleType, FunctionType, BuiltinFunctionType, MethodType)


def _holds_set(value: Any) -> bool:
    """Whether a set or frozenset of two or more items can be reached from ``value``: their order
    differs between processes. It goes one level of the value at a time, each level in a few
    calls, so a value of many items is not one call per item."""
    level = [value]
    seen = {id(value)}
    while level:
        kinds = set(map(type, level))
        if any(issubclass(kind, (set, frozenset)) for kind in kinds) and any(
            isinstance(item, (set, frozenset)) and len(item) > 1 for item in level
        ):
            return True
        found = gc.get_referents(*level)
        kinds = set(map(type, found))
        skip = {kind for kind in kinds if kind in _ATOMS or issubclass(kind, _NOT_CONTENTS)}
        if kinds <= skip:
            return False
        inside = list(compress(found, map(operator.not_, map(skip.__contains__, map(type, found)))))
        fresh = dict(zip(map(id, inside), inside))
        new = fresh.keys() - seen
        seen |= new
        level = list(map(fresh.__getitem__, new))
    return False


def _fast_pickle(value: Any, runtime: Any) -> bytes:
    buffer = io.BytesIO()
    _Pickler(buffer, runtime, resolve_promises=False, fast=True).dump(value)
    return buffer.getvalue()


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


def _canonical(value: Any, runtime: Any) -> bytes:
    """Equal contents as equal bytes, in any process: no memo, so sharing inside a value does not
    show, and a set's items in a fixed order."""
    data = _fast_pickle(value, runtime)
    # A set of two or more items starts with these two opcodes, and a frozenset ends with one. A
    # subclass of either is written by its class's name and its items as a list.
    maybe = (pickle.EMPTY_SET + pickle.MARK, pickle.FROZENSET, pickle.STACK_GLOBAL)
    if any(opcode in data for opcode in maybe) and _holds_set(value):
        # The byte can also be part of other data; a set is there. The slower Python pickle writes
        # the value again with every set's items sorted.
        buffer = io.BytesIO()
        _SortedSets(buffer, runtime).dump(value)
        data = buffer.getvalue()
    return data


def snapshot(value: Any, runtime: Any) -> Any:
    """What a binding holds, to tell later whether code changed it in place. Never resolves a
    promise."""
    return SKIP if isinstance(value, IMMUTABLE) else _contents(value, runtime)


def marked(value: Any, snap: Any) -> Any:
    """What tells one state of a value from another in this process: its snapshot, or the value
    itself when it cannot change."""
    return (type(value), value) if snap is SKIP else snap


def mark(value: Any, runtime: Any) -> Any:
    return marked(value, snapshot(value, runtime))


def settled(value: Any) -> Any:
    """What a binding holds for the program: an answer that has come is its value. One that is
    still pending, or that failed, stays a promise."""
    while isinstance(value, KediPromise):
        future = value._future
        if not future.done() or future.cancelled() or future.exception() is not None:
            break
        value = value.resolve()
    return value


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
