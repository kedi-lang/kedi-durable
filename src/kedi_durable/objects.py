"""What an object is made of, by its class: taken apart, made again, and given its contents.

An object's *own contents* are its items and its attributes, with the objects among them as they
are: what those hold is theirs. A class that pickles in a way of its own is asked for that.

An object that is given contents stays the object it is, so whatever else holds it sees them. The
container methods that a class overrides are not called: a dict that drops its oldest item on an
assignment gets the items it had.
"""

from __future__ import annotations

import ast
import copyreg
import dis
import gc
import importlib
import operator
import pickle
import site
import sys
import sysconfig
import threading
from array import array
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import suppress
from enum import Enum
from functools import lru_cache
from itertools import chain, compress, count
from pathlib import Path
from types import (
    BuiltinFunctionType,
    CodeType,
    FunctionType,
    MappingProxyType,
    MemberDescriptorType,
    MethodType,
    ModuleType,
)
from typing import Any, NamedTuple

ATOMS = frozenset({str, bytes, int, float, complex, bool, type(None)})
"""Classes whose objects cannot change, and hold no other object. (Those of a subclass can.)"""

DEFINITIONS = (type, FunctionType, ModuleType)
"""What is told by which one it is, and written by a name."""

METHODS = (MethodType, BuiltinFunctionType)
"""Bound methods. A function written in C is of the same class as a bound method of a list."""

KEDI_TYPES = "_kedi_type_introspection_"
"""How the module of a ``~Type`` is called: the memory address of the type follows."""

_HAS_REFERENTS = 1 << 14  # Py_TPFLAGS_HAVE_GC: an object without it holds no other one


class Waits(Exception):
    """The object's class takes a lock to write it, and another thread or call has that now."""


def importable(obj: Any) -> bool:
    """Whether a Python module holds this class or function by its name."""
    module = getattr(obj, "__module__", None) or ""
    target: Any = None if module.startswith(KEDI_TYPES) else sys.modules.get(module)
    for part in getattr(obj, "__qualname__", "").split("."):
        if target is None or part == "<locals>":
            return False
        target = getattr(target, part, None)
    return target is obj


_LIBRARIES = tuple(
    Path(folder).resolve()
    for folder in {
        *(sysconfig.get_path(name) for name in ("stdlib", "platstdlib", "purelib", "platlib")),
        *site.getsitepackages(),
        site.getusersitepackages(),
    }
)
"""Where the interpreter keeps its own modules and the installed packages."""


@lru_cache(maxsize=2048)
def is_installed(origin: str | None) -> bool:
    """Whether a module is Python's own or an installed package's, by where its spec found it."""
    if origin in ("built-in", "frozen"):
        return True
    return origin is not None and any(map(Path(origin).resolve().is_relative_to, _LIBRARIES))


def is_definition(value: Any) -> bool:
    """Whether the value is a class, a function or a module. A function can be written in C, be of
    a library's own kind (numpy's are), or be what a library hands out as one
    (:func:`library_of`)."""
    if isinstance(value, METHODS):
        return _is_written_in_c(value) or library_of(value) is not None
    if isinstance(value, DEFINITIONS):
        return True
    return can_be_function(type(value)) and _goes_by_its_name(value) and importable(value)


@lru_cache(maxsize=2048)
def can_be_function(kind: type) -> bool:
    """Whether an object of the class can be a function, though it is not what ``def`` makes."""
    if kind in METHODS:
        return True
    own = container(kind) is None and not _is_its_attributes(kind) and not writes_itself(kind)
    return own and hasattr(kind, "__call__") and not issubclass(kind, DEFINITIONS)


def _goes_by_its_name(obj: Any) -> bool:
    """Whether pickle writes no more of it than a name."""
    try:
        return isinstance(_reduce(obj), str)
    except Exception:  # noqa: BLE001 - pickle cannot write it at all
        return False


def _reduce(obj: Any) -> Any:
    """What pickle asks an object for."""
    reduce = copyreg.dispatch_table.get(type(obj), _counter if type(obj) is count else None)
    return reduce(obj) if reduce is not None else obj.__reduce_ex__(4)


def _counter(counter: count[Any]) -> Any:
    """An ``itertools.count``, which pickle cannot write from Python 3.14 on: the numbers that it
    shows, its next one and its step."""
    try:
        return count, tuple(ast.literal_eval(f"[{repr(counter)[len('count(') : -1]}]"))
    except (ValueError, SyntaxError):  # it counts in something else than numbers
        return counter.__reduce_ex__(4)


def _is_written_in_c(function: Any) -> bool:
    return function.__self__ is None or isinstance(function.__self__, ModuleType)


def library_of(method: Any) -> ModuleType | None:
    """The library that keeps the object of a bound method to itself, and hands out the method:
    ``random.choice``, say. What that object holds is the library's, as what its modules hold."""
    module = sys.modules.get(type(method.__self__).__module__)
    if _is_written_in_c(method) or getattr(module, method.__name__, None) is not method:
        return None
    spec = getattr(module, "__spec__", None)
    return module if is_installed(getattr(spec, "origin", None)) else None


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


# Classes -----------------------------------------------------------------------------------------


@lru_cache(maxsize=2048)
def is_leaf(kind: type) -> bool:
    """Whether an object of the class cannot change, and holds nothing that can."""
    if kind in ATOMS or kind in (type(...), type(NotImplemented)):
        return True
    if issubclass(kind, (*DEFINITIONS, Enum)):
        return True
    return not kind.__flags__ & _HAS_REFERENTS and kind.__hash__ not in (None, object.__hash__)


@lru_cache(maxsize=2048)
def is_view(kind: type) -> bool:
    """Whether an object of the class holds the same objects for ever, though these can change: a
    tuple, a bound method, a read-only mapping."""
    if issubclass(kind, tuple):
        return kind is tuple or (_plainly_reduced(kind) and not kind.__dictoffset__)
    return kind in (*METHODS, MappingProxyType)


@lru_cache(maxsize=2048)
def is_changeable(kind: type) -> bool:
    """Whether code can change an object of the class, so that it matters which object a value is.
    One of a library's class that compares by what it holds (a tuple, a date, a UUID) cannot."""
    return kind.__hash__ in (None, object.__hash__) or not importable(kind)


_CONTAINERS: dict[type, tuple[Any, ...]] = {
    OrderedDict: (OrderedDict.__reduce__,),
    dict: (object.__reduce__, defaultdict.__reduce__, Counter.__reduce__),
    list: (object.__reduce__,),
    set: (set.__reduce__,),
    frozenset: (frozenset.__reduce__,),
    deque: (deque.__reduce__,),
    bytearray: (bytearray.__reduce__,),
}


@lru_cache(maxsize=2048)
def container(kind: type) -> Any:
    """The builtin container that the class is, or adds attributes and methods to."""
    base = next((base for base in _CONTAINERS if issubclass(kind, base)), None)
    if base is None or kind is base:
        return base
    plain = kind.__reduce_ex__ is base.__reduce_ex__
    return base if plain and kind.__reduce__ in _CONTAINERS[base] else None


def _plainly_reduced(kind: type) -> bool:
    return kind.__reduce_ex__ is object.__reduce_ex__ and kind.__reduce__ is object.__reduce__


@lru_cache(maxsize=2048)
def _is_its_attributes(kind: type) -> bool:
    """Whether an object of the class is no more than its attributes. A named tuple with
    attributes, a ``random.Random`` or a ``BytesIO`` is more. So is one that a library written in C
    keeps something else in (an open file): pickle refuses it for its size."""
    setstate = getattr(kind, "__setstate__", None)
    pointers = bool(kind.__dictoffset__) + bool(kind.__weakrefoffset__) + len(_slots(kind))
    return (
        _plainly_reduced(kind)
        and kind.__basicsize__ <= object.__basicsize__ + pointers * tuple.__itemsize__
        and kind not in copyreg.dispatch_table
        and not hasattr(kind, "__getnewargs__")
        and not hasattr(kind, "__getnewargs_ex__")
        and (setstate is None or isinstance(setstate, FunctionType))
    )


@lru_cache(maxsize=2048)
def _slots(kind: type) -> tuple[str, ...]:
    """The slots of a class written in Python."""
    return tuple(
        name
        for base in kind.__mro__
        if "__slots__" in vars(base)
        for name, member in vars(base).items()
        if isinstance(member, MemberDescriptorType)
    )


_WRITERS = ("__getstate__", "__reduce__", "__reduce_ex__", "__getnewargs__", "__getnewargs_ex__")


@lru_cache(maxsize=2048)
def writes_itself(kind: type) -> bool:
    """Whether Python code has a say in how an object of the class is written, or made again."""
    names = (*_WRITERS, "__setstate__", "__new__")
    return any(isinstance(getattr(kind, name, None), FunctionType) for name in names)


# Attributes --------------------------------------------------------------------------------------


def _attributes(obj: Any) -> dict[str, Any]:
    found = dict(getattr(obj, "__dict__", {}))
    for name in _slots(type(obj)):
        with suppress(AttributeError):  # one that is not set
            found[name] = object.__getattribute__(obj, name)
    return found


def left_out(obj: Any) -> dict[str, Any]:
    """The attributes that the object's class does not write, or not as they are: a client, a lock,
    or what it can work out again."""
    if not isinstance(type(obj).__getstate__, FunctionType) or _attributes_are_items(obj):
        return {}
    check_locks(obj)
    state = obj.__getstate__()
    written: dict[Any, Any] = {}
    for part in state if isinstance(state, tuple) else (state,):
        written |= part if isinstance(part, dict) else {}
    return {
        name: value
        for name, value in _attributes(obj).items()
        if name not in written or written[name] is not value
    }


class Held(NamedTuple):
    """What an object holds, whatever its class writes of it. ``attributes``: a name, its value, a
    name... ``stays``: the names of what pickle cannot write (a client, a lock), and every attempt
    makes for itself. (None stands for them in the attributes.) ``made``: such a one is not the one
    that the prelude made."""

    attributes: tuple[Any, ...]
    stays: tuple[str, ...]
    made: bool


def held(obj: Any, was: Mapping[str, Any], can_be_written: Callable[[Any], bool]) -> Held:
    """``was``: what the class left out when the prelude had made the object ({} for one that it
    did not make). When a client is another one now, the numbers and texts that are left out with
    it stay too, for they tell of it mostly (an id, whether it is connected)."""
    out = left_out(obj)
    stays = {name for name, value in out.items() if not can_be_written(value)}
    made = any(was.get(n) is not out[n] and not isinstance(out[n], _LOCKS) for n in stays)
    if made:
        stays |= {name for name, value in out.items() if type(value) in ATOMS}
    attributes = ((n, None if n in stays else v) for n, v in _attributes(obj).items())
    return Held(tuple(chain.from_iterable(attributes)), tuple(sorted(stays)), made)


def check_locks(obj: Any) -> None:
    """Raise :class:`Waits` where the code that writes the object would wait for a lock."""
    names, spaces = _takes_locks(type(obj))
    spaces = (_attributes(obj), *spaces) if names else ()
    for name in names:
        found = (getattr(type(obj), name, None), *(dict.get(space, name) for space in spaces))
        if any(map(_is_held, found)):
            raise Waits("its class takes a lock to write it, and that is held now")


@lru_cache(maxsize=2048)
def _takes_locks(kind: type) -> tuple[tuple[str, ...], tuple[Any, ...]]:
    """The names in the code that writes an object of the class, and where they are looked up, when
    that code takes a lock."""
    code = [getattr(kind, name, None) for name in _WRITERS]
    names: set[str] = set()
    spaces: dict[int, Any] = {}
    takes, seen = False, set()
    while code:
        function = code.pop()
        if not isinstance(function, FunctionType) or function in seen:
            continue
        seen.add(function)
        spaces[id(function.__globals__)] = function.__globals__
        for part in _parts(function.__code__):
            takes |= "acquire" in part.co_names or any(
                i.opname in ("BEFORE_WITH", "LOAD_SPECIAL") for i in dis.get_instructions(part)
            )
            names.update(part.co_names)
            for name in part.co_names:
                code += [getattr(kind, name, None), dict.get(function.__globals__, name)]
    return (tuple(sorted(names)), tuple(spaces.values())) if takes else ((), ())


def _parts(code: CodeType) -> Iterator[CodeType]:
    yield code
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            yield from _parts(constant)


_LOCKS = (
    type(threading.Lock()),
    type(threading.RLock()),
    *(threading.Condition, threading.Event, threading.Semaphore),
)


def _is_held(lock: Any) -> bool:
    """Whether this thread would wait for ``lock``."""
    if isinstance(lock, threading.Condition):
        lock = vars(lock)["_lock"]
    if isinstance(lock, type(threading.RLock())):
        if lock.acquire(blocking=False):
            lock.release()
            return False
        return True
    return isinstance(lock, type(threading.Lock())) and lock.locked()


# Taken apart -------------------------------------------------------------------------------------


@lru_cache(maxsize=2048)
def taker(kind: type) -> Callable[[Any], Any]:
    """What takes an object of the class apart: into a new list, dict or tuple of its own contents.
    What is in there only to hold others is a tuple."""
    if kind is list:
        return list.copy
    if kind is dict:
        return _entries
    if container(kind) is not None:
        return container_parts
    if not _is_its_attributes(kind):
        return _reduced
    if has_a_say(kind):
        return _state
    return _attributes if _slots(kind) else _variables


def take_all(kind: type, objects: Iterable[Any]) -> list[Any]:
    """The same for many objects of one class."""
    if kind is dict:
        taken = list(map(dict.copy, objects))
        if ATOMS.issuperset(map(type, chain.from_iterable(taken))):
            return taken
        objects = taken
    return list(map(taker(kind), objects))


@lru_cache(maxsize=2048)
def is_plain(kind: type) -> bool:
    """Whether pickle writes all that an object of the class holds, and nothing else."""
    parts = container(kind) is not None or _is_its_attributes(kind)
    return is_view(kind) or (parts and kind.__getstate__ is object.__getstate__)


_WRITE_ALL = ("dataclasses", "pydantic.")
"""Libraries whose classes have a say, and write the attributes as they are."""


@lru_cache(maxsize=2048)
def has_a_say(kind: type) -> bool:
    """Whether the class decides what is written of an object's attributes, or takes them back
    itself."""
    says = [getattr(kind, name, None) for name in ("__getstate__", "__setstate__")]
    if says == [object.__getstate__, None]:
        return False
    return not all(str(getattr(s, "__module__", "")).startswith(_WRITE_ALL) for s in says)


def _entries(obj: dict[Any, Any]) -> Any:
    """The items of a dict: a dict, or (a key, its value, a key...) where the hash of a key depends
    on what it holds, for that is not there yet when a record is loaded."""
    if ATOMS.issuperset(map(type, obj)):
        return obj.copy()
    return tuple(chain.from_iterable(obj.items()))


def _variables(obj: Any) -> dict[str, Any]:
    return vars(obj).copy()


def _state(obj: Any) -> Any:
    """What the class gives as its state: a dict, or any other state in a tuple."""
    check_locks(obj)
    state = obj.__getstate__()
    return state.copy() if type(state) is dict else (state,)


def _attributes_are_items(obj: Any) -> bool:
    """Whether a dict was made its own ``__dict__``."""
    return getattr(obj, "__dict__", None) is obj


_ITEMS = "its items"
"""The attributes of a dict that is its own ``__dict__``."""


def container_parts(obj: Any, items: Any = None) -> tuple[Any, ...]:
    """What the container was made with, its attributes, and then the items (those of a dict: a key,
    its value, a key...). ``items``: these, in another order. A frozenset is told as a class that
    makes its objects itself."""
    kind = type(obj)
    base = container(kind)
    if base is bytearray:
        items = (bytes(obj),)
    elif items is None:
        pairs = base in (dict, OrderedDict)
        items = chain.from_iterable(base.items(obj)) if pairs else base.__iter__(obj)
    attributes: Any = None
    if _attributes_are_items(obj):
        attributes = _ITEMS
    elif kind is not base and has_a_say(kind):
        attributes = (_state(obj),)
    elif kind is not base:
        attributes = tuple(chain.from_iterable(_attributes(obj).items()))
    if base is frozenset:
        state = _state_in(kind, attributes) if attributes else None
        return kind, (tuple(items),), state, None, None, None
    made_with = None
    if isinstance(obj, defaultdict):
        made_with = obj.default_factory
    elif isinstance(obj, deque):
        made_with = obj.maxlen
    return made_with, attributes, *items


def items_of(kind: type, parts: tuple[Any, ...]) -> tuple[Any, ...]:
    """The items in the parts of a set, or of a frozenset."""
    return parts[1][0] if container(kind) is frozenset else parts[2:]


def _state_in(kind: type, attributes: tuple[Any, ...]) -> Any:
    """The state that the attributes of a container's parts tell."""
    if not has_a_say(kind):
        return dict(zip(attributes[::2], attributes[1::2]))
    (state,) = attributes
    return state if isinstance(state, dict) else state[0]


def _reduced(obj: Any) -> tuple[Any, ...]:
    """What pickle writes: what makes the object, from what, its state, its items, its pairs, and
    what gives it the state."""
    check_locks(obj)
    found: Any = _made_error(obj) or _reduce(obj)
    if isinstance(found, str):  # its module holds it by that name
        found = _by_name, (pickle.whichmodule(obj, found), found)  # pyright: ignore
        if _by_name(*found[1]) is not obj:
            raise pickle.PicklingError(f"{obj!r} is not what its module has by that name")
    make, args, state, items, pairs, gives = (*found, None, None, None, None)[:6]
    items = None if items is None else tuple(items)
    return make, args, state, items, None if pairs is None else tuple(pairs), gives


def _by_name(module: str, name: str) -> Any:
    return operator.attrgetter(name)(importlib.import_module(module))


# Made again --------------------------------------------------------------------------------------


def remade(obj: Any) -> Any:
    """What pickle writes for an object that its class would not make again from what pickle hands
    it: an exception or a container whose class has an ``__init__`` or methods of its own. And what
    it cannot write by itself: a counter.
    ``NotImplemented`` for others."""
    kind = type(obj)
    if kind is count:
        return _counter(obj)
    base = container(kind)
    if base in (None, frozenset) or kind in (base, defaultdict, Counter):
        return _made_error(obj) or NotImplemented
    return made_empty, (kind,), container_parts(obj), None, None, give


def _made_error(obj: Any) -> tuple[Any, ...] | None:
    """The same, for an exception."""
    kind = type(obj)
    if not isinstance(obj, BaseException) or not isinstance(kind.__init__, FunctionType):
        return None
    if any(isinstance(m, FunctionType) for m in (kind.__reduce__, kind.__reduce_ex__)):
        return None
    _, args, *state = obj.__reduce__()  # type: ignore[misc]
    return _exception, (kind, args), *state


def _exception(kind: Any, args: tuple[Any, ...]) -> BaseException:
    """An exception as the class it derives from makes it."""
    inits = (base for base in kind.__mro__ if "__init__" in vars(base))
    base: Any = next(base for base in inits if not isinstance(vars(base)["__init__"], FunctionType))
    error = base.__new__(kind, *args)
    base.__init__(error, *args)
    return error


@lru_cache(maxsize=2048)
def comes_in_parts(kind: type) -> bool:
    """Whether an object of the class can be made without contents, and be given its own ones then
    (:func:`give`): a list, or what is no more than its attributes."""
    base = container(kind)
    return _is_its_attributes(kind) if base is None else base is not frozenset


def made_empty(kind: type) -> Any:
    """A new object of a class that :func:`comes_in_parts`."""
    base: Any = container(kind) or kind
    return base.__new__(kind)


def build(obj: Any, state: Any, items: Any, pairs: Any, gives: Any) -> None:
    """Give an object that its class has made the rest of what :func:`_reduced` told, as pickle
    does."""
    if items and hasattr(obj, "extend"):
        obj.extend(items)
    else:
        for item in items or ():
            obj.append(item)
    for key, value in pairs or ():
        obj[key] = value
    if state is not None:
        _load_state(obj, state) if gives is None else gives(obj, state)


def _load_state(obj: Any, state: Any) -> None:
    if hasattr(obj, "__setstate__"):
        obj.__setstate__(state)
        return
    variables, slots = state if isinstance(state, tuple) and len(state) == 2 else (state, None)
    if variables:
        vars(obj).update(variables)
    for name, value in (slots or {}).items():
        setattr(obj, name, value)


# Given contents ----------------------------------------------------------------------------------


def _loads(kind: type, own: Held | None, is_new: bool) -> bool:
    """Whether the class loads the state of an object that is given contents."""
    if own is None:
        return has_a_say(kind)
    return bool(own.stays) and (own.made or is_new) and hasattr(kind, "__setstate__")


def asks_nothing(kind: type, parts: Any, own: Held | None, is_new: bool) -> bool:
    """Whether :func:`give` asks nothing of the objects in these parts, so that they can still be
    without their own: no code of a class runs, and no key or item is hashed that is not plain."""
    base = container(kind)
    if _loads(kind, own, is_new) or base is frozenset:
        return False
    if base is None:
        return True
    if type(parts) in (list, dict):
        return True
    if base in (dict, OrderedDict):
        return kind is not dict and ATOMS.issuperset(map(type, parts[2::2]))
    return base is not set or ATOMS.issuperset(map(type, parts[2:]))


def give(obj: Any, parts: Any, own: Held | None = None, is_new: bool = True) -> None:
    """Give an object that :func:`comes_in_parts` these own contents, as :func:`taker` took them
    from one like it. It stays the object it is. One whose class has a say loads its state as
    pickle has it do that; or it is given what it held (``own``), and what pickle could not write
    of that stays as it is, if the object ``is_new`` as its class makes it."""
    kind = type(obj)
    if kind is list:
        obj[:] = parts
        return
    if kind is dict:
        obj.clear()
        obj.update(parts if type(parts) is dict else zip(parts[::2], parts[1::2]))
        return
    if container(kind) is None:
        state = parts if isinstance(parts, dict) else parts[0]
    else:
        made_with, attributes, *items = parts
        _give_items(obj, items, made_with)
        if attributes == _ITEMS:
            obj.__dict__ = obj
        if attributes is None or attributes == _ITEMS:
            return
        state = _state_in(kind, attributes)
    if own is not None:
        _give_held(obj, state, own, is_new)
    elif has_a_say(kind):
        _give_state(obj, state)
    else:
        _give_attributes(obj, state)


def _give_items(obj: Any, items: list[Any], made_with: Any) -> None:
    base = container(type(obj))
    if base is deque:
        deque.__init__(obj, items, made_with)
        return
    if base in (list, bytearray):
        base.__setitem__(obj, slice(None), items if base is list else items[0])
        return
    base.clear(obj)
    pairs = zip(items[::2], items[1::2])
    if base is set:
        set.update(obj, items)
    elif base is dict:
        dict.update(obj, pairs)
    else:
        for key, value in pairs:
            OrderedDict.__setitem__(obj, key, value)
    if isinstance(obj, defaultdict):
        obj.default_factory = made_with


def _give_held(obj: Any, state: Any, own: Held, is_new: bool) -> None:
    stays = _attributes(obj)
    if _loads(type(obj), own, is_new):
        _give_state(obj, state)
        stays |= _attributes(obj)
    given = dict(zip(own.attributes[::2], own.attributes[1::2]))
    for name in own.stays:
        if name in stays:
            given[name] = stays[name]
        else:
            del given[name]
    _give_attributes(obj, given)


def _give_state(obj: Any, state: Any) -> None:
    """Let the class give the object this state, as if it was new, and then what it leaves out."""
    stays = _stays(obj)
    has_variables = hasattr(obj, "__dict__")
    own = vars(obj) if has_variables else {}
    fresh: dict[str, Any] = {}
    _give_attributes(obj, {}, fresh)
    _load_state(obj, state)
    if stays:
        now = _attributes(obj)
        for name in stays.keys() - now.keys():
            object.__setattr__(obj, name, stays[name])
    if has_variables and vars(obj) is fresh:  # and not a dict that the class gave it
        own.clear()
        own.update(fresh)
        object.__setattr__(obj, "__dict__", own)


def _stays(obj: Any) -> dict[str, Any]:
    """The attributes that an object keeps when it is given contents."""
    stays = _attributes(obj)
    if stays:  # (one that was just made has none, and its class may not write it yet)
        with suppress(Waits):
            return left_out(obj)
    return stays


def _give_attributes(
    obj: Any, attributes: Mapping[str, Any], variables: dict[str, Any] | None = None
) -> None:
    """These, and no others. ``variables``: its ``__dict__`` is this one then."""
    slots = _slots(type(obj))
    for name in slots:
        if name in attributes:
            object.__setattr__(obj, name, attributes[name])
        else:
            with suppress(AttributeError):  # it was not set
                object.__delattr__(obj, name)
    if hasattr(obj, "__dict__"):
        if variables is not None:
            object.__setattr__(obj, "__dict__", variables)
        else:
            vars(obj).clear()
        vars(obj).update((name, v) for name, v in attributes.items() if name not in slots)


@lru_cache(maxsize=2048)
def _holds_no_more(kind: type) -> bool:
    """Whether an object of the class has no place for anything but attributes, however the class
    writes it: one written in Python, that derives from no class with a state in C."""
    places = len(_slots(kind)) + (kind.__dictoffset__ > 0) + (kind.__weakrefoffset__ > 0)
    return kind.__basicsize__ == object.__basicsize__ + 8 * places


def fill(target: Any, made: Any) -> bool:
    """Give ``target`` the contents of ``made``, a new object that nothing else uses, so that it
    stays the object it is: for a class that makes its objects itself. False when it cannot be."""
    if type(target) is not type(made):
        return False
    if _is_array(target):
        return _fill_array(target, made)
    if not _holds_no_more(type(target)):
        try:
            make, args, _, items, pairs, _ = _reduced(target)
            made_by, given, state, *_ = _reduced(made)
        except Exception:  # noqa: BLE001 - it cannot be told
            return False
        if make != made_by or not _is_the_same(args, given) or items or pairs:
            return False
        if state is not None and hasattr(target, "__setstate__"):
            if not isinstance(target, BaseException):
                target.__setstate__(state)
                return True
    _give_attributes(target, {**_stays(target), **_attributes(made)})
    return True


def _is_array(obj: Any) -> bool:
    numpy = sys.modules.get("numpy")
    return isinstance(obj, array) or (numpy is not None and isinstance(obj, numpy.ndarray))


def _fill_array(target: Any, made: Any) -> bool:
    """An array gets the numbers where they are, for another can be a view of them."""
    if isinstance(target, array):
        if target.typecode == made.typecode:
            target[:] = made
        return target.typecode == made.typecode
    if (target.shape, target.dtype) != (made.shape, made.dtype) or not target.flags.writeable:
        return False
    target[...] = made
    return True


# Compared ----------------------------------------------------------------------------------------


def holds_the_same(kind: type, was: Any, now: Any) -> bool:
    """Whether two takings of the own contents of an object of the class (:func:`taker`) hold the
    same objects, and equal atoms. False where that is not known."""
    if container(kind) in (set, frozenset):  # in any order
        was, now = ((*_but_items(kind, own), *_tokens(kind, own)) for own in (was, now))
    return _are_the_same(was, now)


def _but_items(kind: type, parts: tuple[Any, ...]) -> tuple[Any, ...]:
    return parts[2:3] if container(kind) is frozenset else parts[:2]


def _tokens(kind: type, parts: tuple[Any, ...]) -> list[str]:
    """What tells the items of a set, in an order of their own."""
    items = items_of(kind, parts)
    return sorted(repr((type(i), i) if type(i) in ATOMS else id(i)) for i in items)


def _are_the_same(was: Any, now: Any) -> bool:
    if type(was) is not type(now) or len(was) != len(now) or not _each_is_the_same(was, now):
        return False
    return type(was) is not dict or _each_is_the_same(was.values(), now.values())


def _each_is_the_same(was: Iterable[Any], now: Iterable[Any]) -> bool:
    return all(map(operator.is_, was, now)) or all(map(_is_the_same, was, now))


def _is_the_same(was: Any, now: Any) -> bool:
    if was is now:
        return True
    kind = type(was)
    if kind is not type(now):
        return False
    if kind is tuple:
        return len(was) == len(now) and all(map(_is_the_same, was, now))
    if kind not in ATOMS:
        return False
    return repr(was) == repr(now) if kind in (float, complex) else bool(was == now)


def is_same_view(was: Any, now: Any) -> bool:
    """Whether two values that cannot change (tuples, bound methods) hold the same objects."""
    if type(was) is not type(now) or not is_view(type(was)):
        return was is now or _is_the_same(was, now)
    if getattr(was, "__name__", None) != getattr(now, "__name__", None):
        return False
    held, holds = gc.get_referents(was), gc.get_referents(now)
    return len(held) == len(holds) and all(map(is_same_view, held, holds))
