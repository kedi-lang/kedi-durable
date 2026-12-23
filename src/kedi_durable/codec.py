"""How a durable run stores Python values: pickle that names the program's own classes.

What a Python execution leaves behind, and what a tool returns, is recorded with pickle, so it
replays as the same kind of object. Pickle finds a class or function by its module, and what a
Kedi program defines has no module another process can import: a ``~Type`` lives in a module
named after its memory address, and a class or function from the prelude claims ``builtins``.
Those are written by the name the program gives them, and looked up in the program again on
replay, after its prelude has run.

The preludes' own objects can be written by name too (:class:`Own`), so a value that holds one
still holds that object after a resume, and not a copy of it.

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
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from itertools import compress
from types import FunctionType, MappingProxyType, MemberDescriptorType, ModuleType
from typing import Any

from kedi.artifacts.models import ArtifactHandle
from kedi.promise import KediPromise, force

from .errors import Unrecordable

_SYNTHETIC_MODULE = "_kedi_type_introspection_"


class _Lazy(Exception):
    """A snapshot met a pending promise, which it must not resolve."""


Reference = tuple[str, str, str]
"""One of the preludes' own objects: its module, its name there, and the unit that gave it that
name ("" when the prelude did)."""


@dataclass(frozen=True)
class Own:
    """The preludes' own objects, by their ids: a value that holds one is written with its name,
    except ``whole``, the one that is written itself."""

    names: Mapping[int, Reference]
    objects: tuple[Any, ...] = ()  # kept, so no other object gets one of the ids
    whole: Any = None


NOTHING = Own({})


def importable(obj: Any) -> bool:
    """Whether a Python module holds this class or function by its name."""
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
        if importable(obj):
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
            value = settled(obj)
            if isinstance(value, KediPromise):
                if not self._resolve_promises:
                    raise _Lazy
                value = force(value)
            return _same, (value,)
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


class _Referring(_Pickler):
    """Writes the preludes' own objects by name. Pickle asks ``persistent_id`` about every number
    and string of a value, so only a value that holds such an object is written this way."""

    def __init__(self, file: io.BytesIO, runtime: Any, own: Own, **options: bool) -> None:
        super().__init__(file, runtime, **options)
        self.own = own

    def persistent_id(self, obj: Any) -> Reference | None:
        return None if obj is self.own.whole else self.own.names.get(id(obj))


class _SortedSets(_Naming, pickle._Pickler):  # pyright: ignore[reportPrivateUsage]
    """Pickle that writes a set's items in a fixed order, and no memo. It is pickle's Python
    implementation: the C one never hands a set to ``reducer_override``, and writes it in the
    order it iterates, which for strings differs between processes (the hash seed)."""

    def __init__(self, file: io.BytesIO, runtime: Any, own: Own) -> None:
        pickle._Pickler.__init__(self, file, protocol=pickle.HIGHEST_PROTOCOL)  # pyright: ignore[reportPrivateUsage]
        self._runtime = runtime
        self._names = None
        self._resolve_promises = False
        self.fast = True
        self._own = own

    def persistent_id(self, obj: Any) -> Reference | None:
        return None if obj is self._own.whole else self._own.names.get(id(obj))

    def reducer_override(self, obj: Any) -> Any:
        if isinstance(obj, (set, frozenset)):
            items = sorted(obj, key=lambda item: _canonical(item, self._runtime, self._own))
            return type(obj), (items,), getattr(obj, "__dict__", None) or None
        if type(obj) in (list, dict) and not _holds_set(obj):
            # Most of a value holds no set: C pickle writes that part, fast and the same anywhere.
            # (Not a tuple: the arguments this returns are one.)
            return _written, (_fast_pickle(obj, self._runtime, self._own),)
        return super().reducer_override(obj)


def _written(data: bytes) -> Any:
    """Stands for a part of a value written by C pickle (in a copy, which is never loaded)."""
    raise NotImplementedError


ATOMS = frozenset({str, bytes, bytearray, int, float, complex, bool, type(None)})


def levels(
    roots: Iterable[Any],
    *,
    skip: Callable[[type], bool],
    held: Callable[[dict[int, Any]], list[Any]],
) -> Iterator[dict[int, Any]]:
    """What ``roots`` hold, one level after another, each object once and by its id, without those
    of a type to ``skip``. ``held`` gives what a level holds. A level is taken in a few calls, so
    a value of many items is not one call per item."""
    seen: dict[int, Any] = {}
    level = list(roots)
    while level:
        kinds = set(map(type, level))
        skipped = {kind for kind in kinds if skip(kind)}
        if skipped == kinds:
            return
        if skipped:
            keep = map(operator.not_, map(skipped.__contains__, map(type, level)))
            level = list(compress(level, keep))
        fresh = dict(zip(map(id, level), level))
        for known in fresh.keys() & seen.keys():
            del fresh[known]
        if not fresh:
            return
        seen.update(fresh)
        yield fresh
        level = held(fresh)


def inside(level: dict[int, Any]) -> list[Any]:
    """What the objects of a level hold."""
    return gc.get_referents(*level.values())


def of_kedi(module: Any) -> bool:
    """Whether a Python module, by its name, is Kedi's own."""
    return str(module).partition(".")[0] == "kedi"


@lru_cache(maxsize=1024)
def _no_contents(kind: type) -> bool:
    return kind in ATOMS or issubclass(kind, (type, ModuleType, FunctionType))


def _holds_set(value: Any) -> bool:
    """Whether a set or frozenset of two or more items can be reached from ``value``: their order
    differs between processes."""
    for level in levels([value], skip=_no_contents, held=inside):
        kinds = {k for k in set(map(type, level.values())) if issubclass(k, (set, frozenset))}
        if kinds and any(type(item) in kinds and len(item) > 1 for item in level.values()):
            return True
    return False


def holds(value: Any, objects: Mapping[int, Any]) -> bool:
    """Whether ``value`` holds one of ``objects`` (by their ids). Kedi's own objects lead to the
    whole program, so they are not followed; an answer that has come counts as its value."""

    def held(level: dict[int, Any]) -> list[Any]:
        answers = KediPromise in set(map(type, level.values()))
        return inside(level if not answers else {i: settled(item) for i, item in level.items()})

    return bool(objects) and any(
        (level.keys() & objects.keys()) - {id(value)}
        for level in levels([value], skip=_not_followed, held=held)
    )


@lru_cache(maxsize=1024)
def _not_followed(kind: type) -> bool:
    return _no_contents(kind) or (kind is not KediPromise and of_kedi(kind.__module__))


def _pickler(buffer: io.BytesIO, runtime: Any, own: Own, **options: bool) -> _Pickler:
    if own.names:
        return _Referring(buffer, runtime, own, **options)
    return _Pickler(buffer, runtime, **options)


def _fast_pickle(value: Any, runtime: Any, own: Own) -> bytes:
    buffer = io.BytesIO()
    _pickler(buffer, runtime, own, resolve_promises=False, fast=True).dump(value)
    return buffer.getvalue()


def dumps(value: Any, runtime: Any, *, what: str, own: Own = NOTHING) -> bytes:
    """Pickle ``value``. ``what`` names the unit in the error when the value cannot be."""
    own = own if holds(value, own.names) else NOTHING
    try:
        return _steady(lambda b: _pickler(b, runtime, own, resolve_promises=True).dump(value))
    except Unrecordable as error:
        raise Unrecordable(f"{what} left a value a durable run cannot record: {error}") from error
    except Exception as error:
        raise Unrecordable(
            f"{what} left a value a durable run cannot record ({error}). Keep values like this "
            "in the prelude, which runs on every attempt, or make them data (for example "
            "list(...) for a generator)."
        ) from error


def _left_out(_: Reference) -> None:
    """In place of a prelude's object, where nothing reads it."""


class _Unpickler(pickle.Unpickler):
    """Loads a journal this program wrote (see the module docstring)."""

    def __init__(self, data: bytes, find: Callable[[Reference], Any]) -> None:
        super().__init__(io.BytesIO(data))
        self._find = find

    def persistent_load(self, pid: Any) -> Any:
        return self._find(pid)


def loads(data: bytes, runtime: Any, find: Callable[[Reference], Any] = _left_out) -> Any:
    """The value :func:`dumps` wrote. ``find`` gives the prelude's object of a name in it."""
    return next(load_own(data, runtime, find))


def dump_own(
    values: Sequence[tuple[Any, bool]], runtime: Any, own: Mapping[int, Reference]
) -> bytes:
    """Pickle values of a prelude, one after another: an object that two of them hold, and that
    has no name, stays one object. Each comes with whether it is written whole though it has a
    name."""

    refers = any(holds(value, own) for value, _ in values)

    def write(buffer: io.BytesIO) -> None:
        pickler = _pickler(buffer, runtime, Own(own if refers else {}), resolve_promises=False)
        for value, whole in values:
            if isinstance(pickler, _Referring):
                pickler.own = Own(own, whole=value if whole else None)
            pickler.dump(value)

    return _steady(write)


def _steady(write: Callable[[io.BytesIO], object]) -> bytes:
    """What ``write`` puts in a buffer. Another thread can add to a value while it is written: then
    it is written again."""
    for last in (False, False, True):
        buffer = io.BytesIO()
        try:
            write(buffer)
            break
        except RuntimeError as error:
            if last or "changed size" not in str(error):
                raise
    return buffer.getvalue()


def load_own(data: bytes, runtime: Any, find: Callable[[Reference], Any]) -> Iterator[Any]:
    """The values :func:`dump_own` wrote."""
    unpickler = _Unpickler(data, find)
    while True:
        token = _loading.set(runtime)
        try:
            value = unpickler.load()
        except EOFError:
            return
        finally:
            _loading.reset(token)
        yield value


SKIP = object()
"""A snapshot of a value whose identity tells whether it changed (an immutable value)."""

OPAQUE = object()
"""A snapshot of a value that cannot be pickled, or that holds a pending promise."""

IMMUTABLE = (str, bytes, int, float, complex, bool, type(None))


def _canonical(value: Any, runtime: Any, own: Own) -> bytes:
    """Equal contents as equal bytes, in any process: no memo, so sharing inside a value does not
    show, and a set's items in a fixed order."""
    data = _fast_pickle(value, runtime, own)
    # A set of two or more items starts with these two opcodes, and a frozenset ends with one. A
    # subclass of either is written by its class's name and its items as a list.
    maybe = (pickle.EMPTY_SET + pickle.MARK, pickle.FROZENSET, pickle.STACK_GLOBAL)
    if any(opcode in data for opcode in maybe) and _holds_set(value):
        # The byte can also be part of other data; a set is there. The slower Python pickle writes
        # the value again with every set's items sorted.
        buffer = io.BytesIO()
        _SortedSets(buffer, runtime, own).dump(value)
        data = buffer.getvalue()
    return data


def snapshot(value: Any, runtime: Any, own: Own = NOTHING) -> Any:
    """What a binding holds, to tell later whether code changed it in place. Never resolves a
    promise. A prelude's object in it counts by its name (``own``)."""
    return SKIP if isinstance(value, IMMUTABLE) else contents(value, runtime, own)


def mark(value: Any, runtime: Any, own: Own = NOTHING) -> Any:
    """What tells one state of a value from another in this process: its snapshot, or the value
    itself when it cannot change."""
    snap = snapshot(value, runtime, own)
    return (type(value), value) if snap is SKIP else snap


def settled(value: Any) -> Any:
    """What a binding holds for the program: an answer that has come is its value. One that is
    still pending, or that failed, stays a promise."""
    while isinstance(value, KediPromise):
        future = value._future
        if not future.done() or future.cancelled() or future.exception() is not None:
            break
        value = value.resolve()
    return value


def state(value: Any, runtime: Any, own: Own = NOTHING) -> str | None:
    """The fingerprint of what ``value`` holds now, to tell on replay whether a binding is in the
    state a unit found it in. None when that cannot be told (see :data:`OPAQUE`)."""
    found = contents(value, runtime, own)
    return None if found is OPAQUE else fingerprint(found)


def contents(value: Any, runtime: Any, own: Own) -> Any:
    """Bytes that tell what ``value`` holds from anything else (:data:`OPAQUE` when nothing can)."""
    own = own if holds(value, own.names) else NOTHING
    try:
        return _steady(lambda buffer: buffer.write(_canonical(value, runtime, own)))
    except Exception:  # noqa: BLE001, S110 - not picklable, a pending promise, or a cycle
        pass
    try:
        # A value that refers to itself has no memo-free pickle; plain pickle still tells a change.
        return _steady(lambda b: _pickler(b, runtime, own, resolve_promises=False).dump(value))
    except Exception:  # noqa: BLE001 - not picklable, or a pending promise
        return OPAQUE


def fingerprint(snap: bytes) -> str:
    return hashlib.sha256(snap).hexdigest()[:24]


def changeable(value: Any) -> bool:
    """Whether code can change the object itself, so that it matters which object a value is. One
    of a library's class that compares by what it holds (a tuple, a date, a UUID) cannot."""
    kind = type(value)
    return kind.__hash__ in (None, object.__hash__) or not importable(kind)


def change_in_place(target: Any, value: Any) -> bool:
    """Give ``target`` the contents of ``value``, keeping its identity. False if it cannot."""
    kind = type(target)
    if kind is not type(value) or isinstance(target, IMMUTABLE):
        return False
    slots = _slots(kind)
    if isinstance(target, (list, bytearray)):
        target[:] = value
    elif isinstance(target, (dict, set, deque)):
        target.clear()
        (target.extend if isinstance(target, deque) else target.update)(value)
    elif not _is_its_attributes(kind):
        return _set_state(target, value)
    elif not slots and not hasattr(target, "__dict__"):
        return False
    if hasattr(target, "__dict__"):
        state, kept = vars(target), _left_out_of_pickles(target)
        state.clear()
        state.update({**kept, **vars(value)})
    for name in slots:
        if hasattr(value, name):
            object.__setattr__(target, name, getattr(value, name))
        elif hasattr(target, name):
            object.__delattr__(target, name)
    return True


def _is_its_attributes(kind: type) -> bool:
    """Whether an object of the class is no more than its attributes. A ``random.Random`` or a
    ``BytesIO`` is more, and pickle writes it in a way of its own."""
    return (
        kind.__reduce_ex__ is object.__reduce_ex__
        and kind.__reduce__ is object.__reduce__
        and isinstance(getattr(kind, "__setstate__", _is_its_attributes), FunctionType)
    )


def _set_state(target: Any, value: Any) -> bool:
    """Give ``target`` the state pickle writes for ``value``. It can not when a part of that is in
    what the object is made from."""
    try:
        make, args, state, *_ = value.__reduce_ex__(4)
        if (make, args) != tuple(target.__reduce_ex__(4)[:2]):
            return False
        target.__setstate__(state)
    except Exception:  # noqa: BLE001 - it has no such state, or takes none
        return False
    return True


def _slots(kind: type) -> list[str]:
    """The slots of a class written in Python."""
    return [
        name
        for base in kind.__mro__
        if "__slots__" in vars(base)
        for name, member in vars(base).items()
        if isinstance(member, MemberDescriptorType)
    ]


def _left_out_of_pickles(target: Any) -> dict[str, Any]:
    """The attributes that a class's own ``__getstate__`` leaves out (a client): they stay."""
    if type(target).__getstate__ is object.__getstate__:
        return {}
    state = target.__getstate__()
    written = state.get("__dict__", state) if isinstance(state, dict) else vars(target)
    return {name: value for name, value in vars(target).items() if name not in written}
