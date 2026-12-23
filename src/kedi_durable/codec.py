"""How a durable run stores Python values: pickle that names the program's own classes.

What a Python execution leaves behind, and what a tool returns, is recorded with pickle, so it
replays as the same kind of object. Pickle finds a class or function by its module, and what a
Kedi program defines has no module another process can import: a ``~Type`` lives in a module
named after its memory address, and a class or function from the prelude claims ``builtins``.
Those are written by the name the program gives them, and looked up in the program again on
replay, after its prelude has run.

An object that the program has already (one of a prelude's, or of a binding's) goes by a name
too (:data:`Reference`), so a value that holds it still holds that object after a resume, and not a
copy of it. It stands at the place of its number in pickle's memo: the one who writes tells pickle
that these objects are written, and the one who reads puts them there first (:func:`_placed`).

A pending promise in a recorded value is resolved first: the record holds what it resolved to.

A journal holds pickles, and loading a pickle can run code: load only journals you wrote.
"""

from __future__ import annotations

import gc
import importlib
import io
import pickle
import struct
import sys
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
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
    is_plain,
    levels,
    library_of,
    remade,
    taker,
    writes_itself,
)


class Pending(Exception):
    """A value holds a promise that has not come, and it must not be waited for."""


Reference = tuple[int, Any, int]
"""The name of an object: the record it was new in, by its place in the order of the records (0:
the prelude made it), where it is there, and its number there (:mod:`kedi_durable.known`)."""

Named = Mapping[int, tuple[Reference, Any]]
"""Objects by their ids, each with its name. (It holds them, so no other object gets an id.)"""


@dataclass(frozen=True)
class Own:
    """The objects that go by a name: those of the preludes' values, and the classes and functions
    that a prelude defines (``defined``), by the names they had when it ended."""

    names: Named = field(default_factory=dict)
    defined: Named = field(default_factory=dict)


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


Find = Callable[[Reference], Any]
"""Gives the object of a name."""

_loading: ContextVar[tuple[Any, Find]] = ContextVar("kedi_durable_loading")
"""The running program a value is being loaded into, where a recorded name is looked up, and what
gives the object of one."""


def _named(space: str, name: str) -> Any:
    """What a pickle holds in place of a class or function the program defines."""
    return _resolve(_loading.get()[0], space, name)


def _defined(*reference: Any) -> Any:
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

    def __init__(self, file: io.BytesIO, runtime: Any, own: Own) -> None:
        super().__init__(file, runtime, own)
        self.made_by: set[type] = set()

    def reducer_override(self, obj: Any) -> Any:
        found = super().reducer_override(obj)
        if found is NotImplemented and not isinstance(obj, type):
            if writes_itself(type(obj)):
                self.made_by.add(type(obj))
            found = remade(obj)
        return found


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
    """What the objects hold, as far as pickle would write it. A promise holds its answer, if that
    has come."""
    asked = {kind for kind in set(map(type, objects)) if not is_plain(kind)}
    if not asked:
        return gc.get_referents(*objects)
    held = gc.get_referents(*(item for item in objects if type(item) not in asked))
    for item in objects:
        if type(item) is KediPromise:
            answer = settled(item)
            held += [] if type(answer) is KediPromise else [answer]
        elif type(item) in asked:
            with suppress(Exception):  # pickle cannot write it
                held += gc.get_referents(taker(type(item))(item))
    return held


def held_in(values: Iterable[Any], *objects: Mapping[int, Any]) -> dict[int, Any]:
    """Those of ``objects`` (tables of them, by their ids) that the values are, or hold. What one
    of them holds is not looked at. Kedi's own objects lead to the whole program, so they are not
    followed."""
    found: dict[int, Any] = {}

    def held(level: dict[int, Any]) -> list[Any]:
        known = set().union(*(level.keys() & table.keys() for table in objects))
        found.update((ident, level[ident]) for ident in known)
        return held_by([item for ident, item in level.items() if ident not in known])

    if any(objects):
        for _ in levels(values, skip=_not_followed, held=held):
            pass
    return found


@lru_cache(maxsize=1024)
def _not_followed(kind: type) -> bool:
    return is_leaf(kind) or (kind is not KediPromise and of_kedi(kind.__module__))


def settle(values: Iterable[Any]) -> None:
    """Wait for the answers that the values hold, and that have not come yet."""

    def held(level: dict[int, Any]) -> list[Any]:
        for item in level.values():
            if type(item) is KediPromise:
                force(item)
        return held_by([*level.values()])

    for _ in levels(values, skip=_not_followed, held=held):
        pass


# Written -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Written:
    """A record's bytes, and the pickler that wrote them."""

    data: bytes
    pickler: pickle.Pickler

    def numbers(self) -> dict[int, tuple[int, Any]]:
        """Every object in the record by its id, with its number there."""
        return self.pickler.memo.copy()  # type: ignore[attr-defined]


def write(
    value: Any,
    runtime: Any,
    defined: Named = NOTHING.defined,
    known: Iterable[tuple[Reference, Any]] = (),
    whole: Iterable[tuple[Reference, Any]] = (),
    kinds: Sequence[type] = (),
) -> Written:
    """Pickle ``value``. The ``known`` objects in it are written as their names. So are those of
    ``whole``, which are written themselves too: for a reader that has to make one, or that gives
    the object it has the contents of that. ``kinds``: the classes of the known ones, for a reader
    that has to make one of these.

    Another thread can add to a value while it is written: then it is written again."""
    known, whole = list(known), list(whole)
    own = Own(defined=defined)
    for last in (False, False, True):
        buffer = io.BytesIO()
        pickler = _Pickler(buffer, runtime, own)
        pickler.memo = {id(item): (number, item) for number, (_, item) in enumerate(known)}
        try:
            pickler.dump([item for _, item in whole])
            copies = buffer.tell()
            pickler.dump(value)
            break
        except RuntimeError as error:
            if last or "changed size" not in str(error):
                raise
    written = buffer.getvalue()
    numbers = pickler.memo.copy() if whole else {}
    at = [numbers[id(item)][0] for _, item in whole]
    of_kinds = io.BytesIO()
    table = {kind: number for number, kind in enumerate(dict.fromkeys(kinds))}
    _Pickler(of_kinds, runtime, own).dump(list(table))
    names = _in_runs([reference for reference, _ in (*known, *whole)])
    which = [table[kind] for kind in kinds]
    parts = names, of_kinds.getvalue(), which, at, written[:copies], written[copies:]
    data = pickle.dumps(parts, protocol=pickle.HIGHEST_PROTOCOL)
    unknown = {kind for kind in pickler.made_by if kind not in _loads_its_own}
    if unknown:
        _load_once(data, runtime, own, [*known, *whole], unknown)
    return Written(data, pickler)


def _in_runs(references: list[Reference]) -> list[tuple[int, Any, Any]]:
    """The names, those that follow each other in one place together, with their numbers."""
    runs: list[tuple[int, Any, list[int]]] = []
    for record, place, number in references:
        if not runs or runs[-1][:2] != (record, place):
            runs.append((record, place, []))
        runs[-1][2].append(number)
    return [(record, place, _counted(numbers)) for record, place, numbers in runs]


def _counted(numbers: list[int]) -> Any:
    count = range(numbers[0], numbers[0] + len(numbers))
    return count if list(count) == numbers else numbers


_loads_its_own: weakref.WeakSet[type] = weakref.WeakSet()
"""Classes that have a say in how their objects are loaded, and that did load one."""


def _load_once(
    data: bytes, runtime: Any, own: Own, named: list[tuple[Reference, Any]], kinds: set[type]
) -> None:
    """A resume is too late to find that a class cannot load what it wrote."""
    objects = {name: item for name, item in (*own.defined.values(), *named)}
    try:
        read(data, runtime, lambda name, _: objects[name])
    except Exception as error:
        names = ", ".join(sorted(kind.__qualname__ for kind in kinds))
        raise Unrecordable(f"pickle writes {names}, and cannot load it again: {error}") from error
    _loads_its_own.update(kinds)


def dumps(value: Any, runtime: Any, *, what: str, own: Own = NOTHING) -> bytes:
    """Pickle ``value``. ``what`` names the unit in the error when the value cannot be."""
    with unrecordable(what):
        settle([value])
        known = held_in([value], own.names)
        return write(value, runtime, own.defined, map(own.names.__getitem__, known)).data


@contextmanager
def unrecordable(what: str) -> Iterator[None]:
    """Say of an error that the value which ``what`` left cannot be recorded."""
    try:
        yield
    except Unrecordable as error:
        raise Unrecordable(f"{what} left a value a durable run cannot record: {error}") from error
    except Exception as error:
        raise Unrecordable(
            f"{what} left a value a durable run cannot record ({error}). Keep values like this "
            "in the prelude, which runs on every attempt, or make them data (for example "
            "list(...) for a generator)."
        ) from error


# Read --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Read:
    """What a record holds. ``known`` and ``whole``: the objects of the names :func:`write` was
    given, ``copies``: those of ``whole`` as they were written. ``numbers``: every object by its
    number in the record."""

    value: Any
    known: list[tuple[Reference, Any]]
    whole: list[tuple[Reference, Any]]
    copies: list[Any]
    numbers: Mapping[int, Any]


def read(
    data: bytes,
    runtime: Any,
    find: Callable[[Reference, type | None], Any],
    like: Callable[[Reference, Any], Any] | None = None,
) -> Read:
    """What :func:`write` wrote. ``find`` gives the object of a name: it is told the class too,
    where the writer gave that. ``like`` gives one of ``whole``: it is told the copy. (None: the
    same as ``find``.)"""
    runs, of_kinds, which, at, copied, written = pickle.loads(data)
    names = [(record, place, number) for record, place, numbers in runs for number in numbers]
    split = len(names) - len(at)
    objects: list[Any] = []
    token = _loading.set((runtime, lambda name: find(name, None)))
    try:
        kinds: list[type | None] = list(map(pickle.loads(of_kinds).__getitem__, which))
        objects += map(find, names[:split], kinds + [None] * (split - len(kinds)))
        whole = [(place, split + number) for number, place in enumerate(at)]
        stream = _placed(enumerate(range(split))), copied, _placed(whole), written
        unpickler = _Unpickler(io.BytesIO(b"".join(stream)), objects)
        unpickler.load()
        copies = unpickler.load()
        objects += map(like or (lambda name, _: find(name, None)), names[split:], copies)
        unpickler.load()
        value = unpickler.load()
    finally:
        _loading.reset(token)
    named = list(zip(names, objects))
    return Read(value, named[:split], named[split:], copies, unpickler.memo.copy())


class _Unpickler(pickle.Unpickler):
    """Loads a journal this program wrote (see the module docstring)."""

    def __init__(self, file: io.BytesIO, objects: list[Any]) -> None:
        super().__init__(file)
        self._objects = objects

    def persistent_load(self, pid: Any) -> Any:
        return self._objects[pid]


def _placed(numbers: Iterable[tuple[int, int]]) -> bytes:
    """A pickle that puts objects of the reader's (by their index) at numbers of its memo."""
    code = struct.Struct("<ciccIc")
    index, get, put, drop = pickle.BININT, pickle.BINPERSID, pickle.LONG_BINPUT, pickle.POP
    each = [code.pack(index, theirs, get, put, number, drop) for number, theirs in numbers]
    return b"".join((pickle.PROTO + b"\x05", *each, pickle.NONE + pickle.STOP))


def _nowhere(reference: Reference) -> Any:
    raise Unrecordable(f"a recorded value holds an object of the prelude's ({reference})")


def loads(data: bytes, runtime: Any, find: Find = _nowhere) -> Any:
    """The value :func:`dumps` wrote. ``find`` gives the object of a name in it."""
    return read(data, runtime, lambda name, _: find(name)).value
