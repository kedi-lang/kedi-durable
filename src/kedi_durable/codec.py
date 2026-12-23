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
import importlib
import io
import pickle
import sys
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import lru_cache
from types import FunctionType, MappingProxyType, ModuleType
from typing import Any

from kedi.artifacts.models import ArtifactHandle
from kedi.promise import KediPromise, force

from .errors import Unrecordable
from .objects import (
    DEFINITIONS,
    KEDI_TYPES,
    METHODS,
    importable,
    is_leaf,
    levels,
    library_of,
    remade,
    writes_itself,
)


class Pending(Exception):
    """A value holds a promise that has not come, and it must not be waited for."""


Reference = tuple[str, str, str]
"""One of the preludes' own objects: its module, its name there, and the unit that gave it that
name ("" when the prelude did)."""

Named = Mapping[int, tuple[Reference, Any]]
"""Objects by their ids, each with its name. (It holds them, so no other object gets an id.)"""


@dataclass(frozen=True)
class Own:
    """The preludes' own objects: a value that holds one is written with its name, except
    ``whole``, the one that is written itself. ``defined``: the classes and functions, by the
    names they had when the prelude ended."""

    names: Named = field(default_factory=dict)
    defined: Named = field(default_factory=dict)
    whole: Any = None

    def find(self, reference: Reference) -> Any:
        named = (*self.names.values(), *self.defined.values())
        return next(value for name, value in named if name == reference)


NOTHING = Own()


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


_loading: ContextVar[tuple[Any, Callable[[Reference], Any]]] = ContextVar("kedi_durable_loading")
"""The running program a value is being loaded into, where a recorded name is looked up, and what
gives the prelude's object of a name."""


def _named(space: str, name: str) -> Any:
    """What a pickle holds in place of a class or function the program defines."""
    return _resolve(_loading.get()[0], space, name)


def _defined(*reference: str) -> Any:
    """The same, for one that a prelude defines."""
    return _loading.get()[1](reference)  # type: ignore[arg-type]


class Naming(pickle.Pickler):
    """Writes the program's classes and functions by name, and a promise as what it resolved to.

    Pickle asks ``reducer_override`` only about what is neither text, a number nor a plain
    container, so a list of 100,000 numbers is written without a call for each."""

    def __init__(self, file: io.BytesIO, runtime: Any, own: Own) -> None:
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.own = own
        self._runtime = runtime
        self._names: dict[int, tuple[str, str]] | None = None

    def reducer_override(self, obj: Any) -> Any:
        if isinstance(obj, ModuleType):
            if sys.modules.get(obj.__name__) is obj:
                return importlib.import_module, (obj.__name__,)
            raise Unrecordable(f"the module {obj.__name__!r} cannot be imported by that name")
        if isinstance(obj, DEFINITIONS):
            return self._by_name(obj)
        if isinstance(obj, ArtifactHandle):
            return _artifact, (_inventory_session(obj), obj.ref.ref_id)
        if isinstance(obj, METHODS) and (library := library_of(obj)) is not None:
            return getattr, (library, obj.__name__)
        if type(obj) is MappingProxyType:
            return _read_only, tuple(gc.get_referents(obj))
        if isinstance(obj, KediPromise):
            return _same, (self.answer(obj),)
        return NotImplemented

    def answer(self, promise: Any) -> Any:
        value = settled(promise)
        if isinstance(value, KediPromise):
            raise Pending
        return value

    def _by_name(self, obj: Any) -> Any:
        if importable(obj):
            return NotImplemented
        if id(obj) in self.own.defined:
            return _defined, self.own.defined[id(obj)][0]
        if self._names is None:
            self._names = _program_names(self._runtime)
        found = self._names.get(id(obj))
        if found is not None:
            return _named, found
        if (getattr(obj, "__module__", None) or "").startswith(KEDI_TYPES):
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


class _Pickler(Naming):
    """Writes a record. ``made_by``: the classes in it that have a say in how it is loaded."""

    def __init__(self, file: io.BytesIO, runtime: Any, own: Own, wait: bool) -> None:
        super().__init__(file, runtime, own)
        self._wait = wait
        self.made_by: set[type] = set()

    def answer(self, promise: Any) -> Any:
        return force(promise) if self._wait else super().answer(promise)

    def reducer_override(self, obj: Any) -> Any:
        found = super().reducer_override(obj)
        if found is NotImplemented and not isinstance(obj, type):
            if writes_itself(type(obj)):
                self.made_by.add(type(obj))
            found = remade(obj)
        return found


class _Referring(_Pickler):
    """Writes the preludes' own objects by name. Pickle asks ``persistent_id`` about every number
    and string of a value, so only a value that holds such an object is written this way."""

    def persistent_id(self, obj: Any) -> Reference | None:
        found = self.own.names.get(id(obj))
        return None if found is None or obj is self.own.whole else found[0]


def of_kedi(module: Any) -> bool:
    """Whether a Python module, by its name, is Kedi's own."""
    return str(module).partition(".")[0] == "kedi"


def settled(value: Any) -> Any:
    """What a binding holds for the program: an answer that has come is its value. One that is
    still pending, or that failed, stays a promise."""
    while isinstance(value, KediPromise):
        future = value._future
        if not future.done() or future.cancelled() or future.exception() is not None:
            break
        value = value.resolve()
    return value


def held_by(objects: Sequence[Any]) -> list[Any]:
    """What the objects hold. A promise holds its answer, if that has come."""
    if KediPromise not in set(map(type, objects)):
        return gc.get_referents(*objects)
    promises = [item for item in objects if type(item) is KediPromise]
    answers = [value for value in map(settled, promises) if type(value) is not KediPromise]
    return answers + gc.get_referents(*(i for i in objects if type(i) is not KediPromise))


def holds(value: Any, objects: Mapping[int, Any]) -> bool:
    """Whether ``value`` holds one of ``objects`` (by their ids). Kedi's own objects lead to the
    whole program, so they are not followed."""
    return bool(objects) and any(
        (level.keys() & objects.keys()) - {id(value)}
        for level in levels([value], skip=_not_followed, held=lambda at: held_by([*at.values()]))
    )


@lru_cache(maxsize=1024)
def _not_followed(kind: type) -> bool:
    return is_leaf(kind) or (kind is not KediPromise and of_kedi(kind.__module__))


def dumps(value: Any, runtime: Any, *, what: str, own: Own = NOTHING) -> bytes:
    """Pickle ``value``. ``what`` names the unit in the error when the value cannot be."""
    try:
        return _dumped([(value, None)], runtime, own, wait=True)
    except Unrecordable as error:
        raise Unrecordable(f"{what} left a value a durable run cannot record: {error}") from error
    except Exception as error:
        raise Unrecordable(
            f"{what} left a value a durable run cannot record ({error}). Keep values like this "
            "in the prelude, which runs on every attempt, or make them data (for example "
            "list(...) for a generator)."
        ) from error


def dump_own(values: Sequence[Any], runtime: Any, own: Own, whole: Sequence[Any]) -> bytes:
    """Pickle values of a prelude, one after another: an object that two of them hold, and that
    has no name, stays one object. Those among ``whole`` are written themselves, though they have
    a name."""
    theirs = set(map(id, whole))
    return _dumped([(v, v if id(v) in theirs else None) for v in values], runtime, own, wait=False)


def _dumped(values: Sequence[tuple[Any, Any]], runtime: Any, own: Own, *, wait: bool) -> bytes:
    """Another thread can add to a value while it is written: then it is written again."""
    pickler_class = _Referring if any(holds(v, own.names) for v, _ in values) else _Pickler
    for last in (False, False, True):
        buffer = io.BytesIO()
        pickler = pickler_class(buffer, runtime, own, wait)
        try:
            for value, whole in values:
                pickler.own = replace(own, whole=whole)
                pickler.dump(value)
            break
        except RuntimeError as error:
            if last or "changed size" not in str(error):
                raise
    data = buffer.getvalue()
    unknown = {kind for kind in pickler.made_by if kind not in _loads_its_own}
    if unknown:
        _load_once(data, runtime, own, unknown)
    return data


_loads_its_own: weakref.WeakSet[type] = weakref.WeakSet()
"""Classes that have a say in how their objects are loaded, and that did load one."""


def _load_once(data: bytes, runtime: Any, own: Own, kinds: set[type]) -> None:
    """A resume is too late to find that a class cannot load what it wrote."""
    try:
        for _ in load_own(data, runtime, own.find):
            pass
    except Exception as error:
        names = ", ".join(sorted(kind.__qualname__ for kind in kinds))
        raise Unrecordable(f"pickle writes {names}, and cannot load it again: {error}") from error
    _loads_its_own.update(kinds)


class _Unpickler(pickle.Unpickler):
    """Loads a journal this program wrote (see the module docstring)."""

    def __init__(self, data: bytes, find: Callable[[Reference], Any]) -> None:
        super().__init__(io.BytesIO(data))
        self._find = find

    def persistent_load(self, pid: Any) -> Any:
        return self._find(pid)


def _nowhere(reference: Reference) -> Any:
    raise Unrecordable(f"a recorded value holds the prelude's {reference[1]!r}")


def loads(data: bytes, runtime: Any, find: Callable[[Reference], Any] = _nowhere) -> Any:
    """The value :func:`dumps` wrote. ``find`` gives the prelude's object of a name in it."""
    return next(load_own(data, runtime, find))


def load_own(data: bytes, runtime: Any, find: Callable[[Reference], Any]) -> Iterator[Any]:
    """The values :func:`dump_own` wrote."""
    unpickler = _Unpickler(data, find)
    while True:
        token = _loading.set((runtime, find))
        try:
            value = unpickler.load()
        except EOFError:
            return
        finally:
            _loading.reset(token)
        yield value
