"""What an object is made of, by its class: taken apart, made again, and given its contents.

An object's *own contents* are its items and its attributes, with the objects among them as they
are: what those hold is theirs. A class that pickles in a way of its own is asked for that.

An object that is given contents stays the object it is, so whatever else holds it sees them. The
container methods that a class overrides are not called: a dict that drops its oldest item on an
assignment gets the items it had.
"""

from __future__ import annotations

import copyreg
import dis
import gc
import operator
import site
import sys
import sysconfig
import threading
from array import array
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from enum import Enum
from functools import lru_cache
from itertools import compress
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
from typing import Any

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
    reduce = copyreg.dispatch_table.get(type(obj))
    return reduce(obj) if reduce is not None else obj.__reduce_ex__(4)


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
    attributes, a ``random.Random`` or a ``BytesIO`` is more."""
    setstate = getattr(kind, "__setstate__", None)
    return (
        _plainly_reduced(kind)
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
    """The attributes that the object's class leaves out of what it writes: a client, a lock, or
    what it can work out again."""
    if not isinstance(type(obj).__getstate__, FunctionType) or _attributes_are_items(obj):
        return {}
    check_locks(obj)
    state = obj.__getstate__()
    written: set[Any] = set()
    for part in state if isinstance(state, tuple) else (state,):
        if isinstance(part, dict):
            written |= part.keys() | (part.get("__dict__") or {}).keys()
    return {name: value for name, value in _attributes(obj).items() if name not in written}


_PLAIN = {list, dict, tuple, set, frozenset}


def is_data(value: Any) -> bool:
    """Whether the value is text, numbers and plain containers of them: a copy of it serves as
    well."""
    found = levels([value], skip=ATOMS.__contains__, held=inside)
    return all(set(map(type, level.values())) <= _PLAIN for level in found)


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
    """What takes an object of the class apart: into a new list, dict or tuple of its own
    contents."""
    if kind is list or kind is dict:
        return kind.copy
    if container(kind) is not None:
        return _container_parts
    if not _is_its_attributes(kind):
        return _reduced
    plain = kind.__getstate__ is object.__getstate__ and not _slots(kind)
    return _variables if plain and kind.__dictoffset__ else _state


@lru_cache(maxsize=2048)
def is_plain(kind: type) -> bool:
    """Whether pickle writes all that an object of the class holds, and nothing else."""
    parts = container(kind) is not None or _is_its_attributes(kind)
    return is_view(kind) or (parts and kind.__getstate__ is object.__getstate__)


def _variables(obj: Any) -> dict[str, Any]:
    return vars(obj).copy()


def _state(obj: Any) -> Any:
    check_locks(obj)
    state = obj.__getstate__()
    return state.copy() if type(state) is dict else (state,)


def _attributes_are_items(obj: Any) -> bool:
    """Whether a dict was made its own ``__dict__``."""
    return getattr(obj, "__dict__", None) is obj


_ITEMS = "its items"
"""The attributes of a dict that is its own ``__dict__``."""


def _container_parts(obj: Any) -> tuple[Any, Any, Any]:
    """The items, what else the container was made with, and the attributes."""
    base = container(type(obj))
    if base in (dict, OrderedDict):
        items: Any = dict(base.items(obj))
    else:
        items = bytes(obj) if base is bytearray else list(base.__iter__(obj))
    made_with = None
    if isinstance(obj, defaultdict):
        made_with = obj.default_factory
    elif isinstance(obj, deque):
        made_with = obj.maxlen
    if _attributes_are_items(obj):
        return items, made_with, _ITEMS
    return items, made_with, None if type(obj) is base else _state(obj)


def _reduced(obj: Any) -> tuple[Any, ...]:
    """What pickle writes: what makes the object, from what, its state, its items, its pairs."""
    check_locks(obj)
    found = _reduce(obj)
    if isinstance(found, str):  # its module holds it by that name
        return found, (), None, None, None
    make, args, state, items, pairs = (*found, None, None, None)[:5]
    return make, args, state, items and list(items), pairs and list(pairs)


# Made again --------------------------------------------------------------------------------------


def remade(obj: Any) -> Any:
    """What pickle writes for an object that its class would not make again from what pickle hands
    it: an exception or a container whose class has an ``__init__`` or methods of its own.
    ``NotImplemented`` for others."""
    kind = type(obj)
    if isinstance(obj, BaseException):
        if any(isinstance(m, FunctionType) for m in (kind.__reduce__, kind.__reduce_ex__)):
            return NotImplemented
        if not isinstance(kind.__init__, FunctionType):
            return NotImplemented
        _, args, *state = obj.__reduce__()
        return _exception, (kind, args), *state
    base = container(kind)
    if base in (None, frozenset) or kind in (base, defaultdict, Counter):
        return NotImplemented
    return _empty, (kind,), _container_parts(obj), None, None, _give_parts


def _exception(kind: Any, args: tuple[Any, ...]) -> BaseException:
    """An exception as the class it derives from makes it."""
    inits = (base for base in kind.__mro__ if "__init__" in vars(base))
    base: Any = next(base for base in inits if not isinstance(vars(base)["__init__"], FunctionType))
    error = base.__new__(kind, *args)
    base.__init__(error, *args)
    return error


def _empty(kind: Any) -> Any:
    return container(kind).__new__(kind)


def _give_parts(obj: Any, parts: tuple[Any, Any, Any]) -> None:
    """Give a new container the parts of :func:`_container_parts`."""
    items, made_with, attributes = parts
    if isinstance(obj, defaultdict):
        obj.default_factory = made_with
    elif isinstance(obj, deque):
        deque.__init__(obj, (), made_with)
    _give_items(obj, items)
    if attributes == _ITEMS:
        obj.__dict__ = obj
    elif attributes is not None:
        _give_state(obj, attributes)


def _give_state(obj: Any, attributes: Any) -> None:
    """Give a new object what :func:`_state` took, as pickle does."""
    state = attributes if isinstance(attributes, dict) else attributes[0]
    if state is None:
        return
    if hasattr(obj, "__setstate__"):
        obj.__setstate__(state)
        return
    both = state if isinstance(state, tuple) else (state, None)
    _give_attributes(obj, {**(both[0] or {}), **(both[1] or {})})


def _give_items(obj: Any, items: Any) -> None:
    base = container(type(obj))
    if base in (list, bytearray):
        base.__setitem__(obj, slice(None), items)
        return
    base.clear(obj)
    if base is OrderedDict:
        for key, value in items.items():
            OrderedDict.__setitem__(obj, key, value)
    elif base is deque:
        deque.extend(obj, items)
    else:
        base.update(obj, items)


def _give_attributes(obj: Any, attributes: dict[str, Any]) -> None:
    """These, and no others."""
    for name in _slots(type(obj)):
        if name in attributes:
            object.__setattr__(obj, name, attributes.pop(name))
        else:
            with suppress(AttributeError):  # it was not set
                object.__delattr__(obj, name)
    if hasattr(obj, "__dict__"):
        vars(obj).clear()
        vars(obj).update(attributes)


# Given contents ----------------------------------------------------------------------------------


@lru_cache(maxsize=2048)
def comes_in_parts(kind: type) -> bool:
    """Whether an object of the class can be made without contents, and be given its own ones then
    (:func:`give`): a list, or what is no more than its attributes. (The size of a deque is as it
    was made with.)"""
    base = container(kind)
    return _is_its_attributes(kind) if base is None else base not in (frozenset, deque)


def made_empty(kind: type) -> Any:
    """A new object of a class that :func:`comes_in_parts`."""
    base = container(kind)
    return (kind if base is None else base).__new__(kind)


def give(obj: Any, parts: Any, data: dict[str, Any] | None = None) -> bool:
    """Give the object these own contents, as :func:`taker` took them from one like it. False when
    it cannot be. What its class leaves out of what it writes stays as it is. ``data``: the plain
    data among that is known, and is this."""
    kind = type(obj)
    if kind is list or kind is dict:
        _give_items(obj, parts)
    elif taker(kind) is _variables:
        _give_attributes(obj, dict(parts))
    else:
        made = made_empty(kind)
        if container(kind) is None:
            _give_state(made, parts)
        else:
            _give_parts(made, parts)
        return fill(obj, made, data)
    return True


def fits(target: Any, value: Any) -> bool:
    """Whether :func:`fill` can give ``target`` the contents of ``value``."""
    kind = type(target)
    if target is value:
        return True
    if kind is not type(value):
        return False
    if is_leaf(kind):
        return bool(target == value)
    if is_view(kind):  # it holds the same objects for ever: those are filled
        held, now = gc.get_referents(target), gc.get_referents(value)
        named = getattr(target, "__name__", None) == getattr(value, "__name__", None)
        return named and len(held) == len(now) and all(map(fits, held, now))
    base = container(kind)
    if base is None and not _is_its_attributes(kind):
        return _array_fits(target, value) if _is_array(target) else _reduced_fits(target, value)
    if base is frozenset:
        return bool(frozenset.__eq__(target, value))
    return not isinstance(target, deque) or target.maxlen == value.maxlen


def fill(target: Any, value: Any, data: dict[str, Any] | None = None) -> bool:
    """Give ``target`` the contents of ``value``, an object nothing else uses, so that it stays the
    object it is. False when it cannot be. ``data``: see :func:`give`."""
    kind = type(target)
    if target is value:
        return True
    if not fits(target, value):
        return False
    if is_leaf(kind):
        return True
    if is_view(kind):
        return all(map(fill, gc.get_referents(target), gc.get_referents(value)))
    base = container(kind)
    if base is None and not _is_its_attributes(kind):
        return _fill_array(target, value) if _is_array(target) else _fill_reduced(target, value)
    if base is not None and base is not frozenset:
        if isinstance(target, defaultdict):
            target.default_factory = value.default_factory
        _give_items(target, _container_parts(value)[0])
        if _attributes_are_items(value):
            target.__dict__ = target
            return True
    _fill_attributes(target, value, data)
    return True


def _fill_attributes(target: Any, value: Any, data: dict[str, Any] | None) -> None:
    now, stays = _attributes(value), _attributes(target)
    if stays:  # (one that was just made has none, and its class may not write it yet)
        with suppress(Waits):
            stays = left_out(target)
    if data is not None:
        stays = {**{name: old for name, old in stays.items() if not is_data(old)}, **data}
    _give_attributes(target, {**stays, **now})


@lru_cache(maxsize=2048)
def _holds_no_more(kind: type) -> bool:
    """Whether an object of the class has no place for anything but attributes, however the class
    writes it: one written in Python, that derives from no class with a state in C."""
    places = len(_slots(kind)) + (kind.__dictoffset__ > 0) + (kind.__weakrefoffset__ > 0)
    return kind.__basicsize__ == object.__basicsize__ + 8 * places


def _reduced_fits(target: Any, value: Any) -> bool:
    """For a class that is more than its attributes: what made the object has to be the same."""
    if _holds_no_more(type(target)):
        return True
    try:
        make, args, _, items, pairs = _reduced(value)
        made, given, *_ = _reduced(target)
    except Exception:  # noqa: BLE001 - it cannot be told
        return False
    return (
        make == made
        and len(args) == len(given)
        and not items
        and not pairs
        and all(map(fits, given, args))
    )


def _fill_reduced(target: Any, value: Any) -> bool:
    if not _holds_no_more(type(target)):
        try:
            _, args, state, *_ = _reduced(value)
            if not all(map(fill, _reduced(target)[1], args)):
                return False
            if state is not None and hasattr(target, "__setstate__"):
                if not isinstance(target, BaseException):
                    target.__setstate__(state)
                    return True
        except Exception:  # noqa: BLE001 - it takes no such state
            return False
    _fill_attributes(target, value, None)
    return True


def _is_array(obj: Any) -> bool:
    numpy = sys.modules.get("numpy")
    return isinstance(obj, array) or (numpy is not None and isinstance(obj, numpy.ndarray))


def _array_fits(target: Any, value: Any) -> bool:
    if isinstance(target, array):
        return target.typecode == value.typecode
    return (target.shape, target.dtype) == (value.shape, value.dtype) and target.flags.writeable


def _fill_array(target: Any, value: Any) -> bool:
    """An array gets the numbers where they are, for another can be a view of them."""
    if isinstance(target, array):
        target[:] = value
    else:
        target[...] = value
    return True


# Compared ----------------------------------------------------------------------------------------


def holds_the_same(kind: type, was: Any, now: Any) -> bool:
    """Whether two takings of the own contents of an object of the class (:func:`taker`) hold the
    same objects, and equal atoms. False where that is not known."""
    take = taker(kind)
    if take is _container_parts:
        (items, made_with, attributes), (items_now, made_with_now, attributes_now) = was, now
        if issubclass(kind, (set, frozenset)):  # in any order
            same = set(map(_token, items)) == set(map(_token, items_now))
        else:
            same = _are_the_same(items, items_now)
        same = same and _is_the_same(made_with, made_with_now)
        return same and _has_the_same_state(kind, attributes, attributes_now)
    if take is _state:
        return _has_the_same_state(kind, was, now)
    if take is _reduced:
        return all(map(_are_the_same, was, now))
    return _are_the_same(was, now)


def _token(value: Any) -> Any:
    return (type(value), repr(value)) if type(value) in ATOMS else id(value)


def _has_the_same_state(kind: type, was: Any, now: Any) -> bool:
    """For what :func:`_state` took: a dict of the attributes, or one item that holds the slots."""
    if type(was) is tuple and type(now) is tuple and kind.__getstate__ is object.__getstate__:
        (was,), (now,) = was, now
        if type(was) is tuple and type(now) is tuple:  # the attributes, and the slots
            return all(map(_are_the_same, was, now))
    return _are_the_same(was, now)


def _are_the_same(was: Any, now: Any) -> bool:
    kind = type(was)
    if kind is not type(now) or kind not in (list, dict):
        return _is_the_same(was, now)
    if len(was) != len(now) or not _each_is_the_same(was, now):
        return False
    return kind is list or _each_is_the_same(was.values(), now.values())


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
