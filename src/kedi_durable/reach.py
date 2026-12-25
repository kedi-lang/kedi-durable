"""What code can reach of the values the preludes define.

A Python line, a tool or a handler changes a value through a name in its code, or through an
object it holds: a function's globals, its closure and defaults, the object of a bound method, what
an instance keeps, the methods of its class. :class:`Values` follows all of these from the code on.

The answer is generous: a name counts for whatever it stands for, also where the code only reads
it, and code that names ``globals``, ``eval`` or ``exec`` reaches everything. What it misses is a
value that only a Python module holds (a registry in a library), and what a closure or a module
keeps to itself.
"""

from __future__ import annotations

import dis
import gc
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import (
    CellType,
    CodeType,
    FrameType,
    FunctionType,
    MappingProxyType,
    MethodType,
    ModuleType,
    TracebackType,
)
from typing import Any

from . import codec
from .objects import ATOMS, importable, inside, levels

Name = tuple[str, str]
"""A value of a prelude: its module, and its name there. What a class or a function of the prelude
keeps in an attribute is a value too: ``Registry.items``. And so is what a binding holds, while
lines that run at the same time change it (:func:`adopted_name`)."""


def adopted_name(module: str, binding: str, record: int) -> Name:
    """For what a binding of the program held as the line began whose start is that record."""
    return module, f"{binding}#{record}"


def is_adopted(name: Name) -> bool:
    return "#" in name[1]


GONE: Any = type("_Gone", (), {"__repr__": lambda _: "<no value>"})()
"""What a name stands for that the prelude no longer has."""


@dataclass(frozen=True)
class Line:
    """The code of a Python line: the names in it, and what the program binds for it."""

    runtime: Any
    names: frozenset[str]
    bindings: dict[str, Any]


class Values:
    """The preludes' values at one moment. ``modules``: the runtime of each Kedi module (the main
    program is one) by its name. ``known``: names that had a value before. ``shown``: the values
    that hold an object, by its id: code that reaches the object reaches all of them. ``adopted``:
    the values of bindings among them."""

    def __init__(
        self,
        modules: Mapping[str, Any],
        known: Iterable[Name] = (),
        shown: Mapping[int, tuple[Name, ...]] = MappingProxyType({}),
        adopted: Mapping[Name, Any] = MappingProxyType({}),
    ) -> None:
        # A module that is being imported has no prelude yet.
        modules = {m: owner for m, owner in modules.items() if isinstance(owner._prelude_env, dict)}
        self.modules = modules
        self.shown = shown
        self.now: dict[Name, Any] = {}
        self.spaces = {id(owner._prelude_env): module for module, owner in modules.items()}
        self.named: dict[int, set[Name]] = {}  # the names of an object that code can change
        self.kept: dict[int, set[Name]] = {}  # the values a class or a function keeps, by its id
        for module, owner in modules.items():
            for name, value in list(dict.items(owner._prelude_env)):
                if not name.startswith("__"):
                    self._add((module, name), value)
                    self._keep(module, (name,), (value,))
        for name, value in adopted.items():
            self._add(name, value)
        self.names = {*self.now, *known}
        for module, name in self.names - self.now.keys():
            owner, *path = name.split(".")
            keeper = dict.get(modules[module]._prelude_env, owner)
            for attribute in path:  # deleted from its class or function
                self.kept.setdefault(id(keeper), set()).add((module, name))
                keeper = getattr(keeper, attribute, None)

    def _add(self, name: Name, value: Any) -> None:
        self.now[name] = value
        if type(value) not in ATOMS:
            self.named.setdefault(id(value), set()).add(name)

    def _keep(self, module: str, path: tuple[str, ...], owners: tuple[Any, ...]) -> None:
        """What the last of ``owners`` keeps in its attributes, if the prelude defines it: a
        function, a class, or a class inside that one."""
        owner = owners[-1]
        if not isinstance(owner, (type, FunctionType)) or importable(owner):
            return
        for attribute, value in list(vars(owner).items()):
            if _is_inside(value, owner, attribute):
                self._keep(module, (*path, attribute), (*owners, value))
        for attribute, value in attributes(owner).items():
            kept = (module, ".".join((*path, attribute)))
            self._add(kept, value)
            for keeper in owners:
                self.kept.setdefault(id(keeper), set()).add(kept)

    def reach(self, code: Any) -> set[Name]:
        """The values ``code`` can reach: a function or another callable, several of them, or a
        :class:`Line`. Kedi's own objects are not followed: a Kedi procedure's lines are units of
        their own."""
        found: set[Name] = set()
        if code is None or not self.names:
            return found
        walk = _Walk(self, found)
        if isinstance(code, Line):
            roots = walk.line(code)
        else:
            roots = code if isinstance(code, (list, tuple)) else [code]
        for level in levels(roots, skip=_holds_nothing, held=walk.held):
            for ident in level.keys() & self.named.keys():
                found |= self.named[ident]
            found.update(*map(self.shown.__getitem__, level.keys() & self.shown.keys()))
        return found


def _is_inside(value: Any, owner: Any, name: str) -> bool:
    """Whether ``value`` is a class that the class ``owner`` defines."""
    nested = isinstance(value, type) and isinstance(owner, type)
    return nested and value.__qualname__ == f"{owner.__qualname__}.{name}"


def attributes(owner: Any) -> dict[str, Any]:
    """The data a class or a function keeps in its attributes: without its methods and
    descriptors, and what Python and its libraries keep there."""
    return {
        name: value
        for name, value in list(vars(owner).items())
        if not name.startswith("__")
        and not (name.startswith("_") and name.endswith("_"))
        and name != "_abc_impl"
        and not isinstance(value, (type, ModuleType))
        and not hasattr(type(value), "__get__")
    }


@lru_cache(maxsize=1024)
def _holds_nothing(kind: type) -> bool:
    """Whether objects of that type hold nothing of a program's: plain data, and Kedi's own."""
    return (
        kind in ATOMS
        or issubclass(kind, (ModuleType, CodeType, FrameType, TracebackType))
        or codec.of_kedi(kind.__module__)
    )


_EVERYTHING = frozenset({"globals", "eval", "exec"})
"""Functions that reach a value by a name the code makes up. In a line of the program, ``vars`` and
``locals`` give its names too."""


@lru_cache(maxsize=4096)
def _names_in(code: CodeType) -> frozenset[str]:
    """The names that code looks up as globals, also in the functions and classes inside it.
    (`model.eval` is no `eval`.)"""
    names = {i.argval for i in dis.get_instructions(code) if i.opcode in _LOOKS_UP}
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            names |= _names_in(constant)
    return frozenset(names)


_LOOKS_UP = frozenset(
    opcode
    for opcode in dis.hasname
    if not any(other in dis.opname[opcode] for other in ("ATTR", "METHOD", "IMPORT"))
)


_EMPTY = CellType()


class _Walk:
    """One walk over what code reaches."""

    def __init__(self, values: Values, found: set[Name]) -> None:
        self._values = values
        self._found = found
        self._followed: set[tuple[int, str]] = set()
        self._bindings: dict[str, Any] = {}

    def line(self, line: Line) -> list[Any]:
        self._bindings = line.bindings
        every = {"globals"} if line.names & {"vars", "locals"} else set()
        return self._named(line.runtime._prelude_env, line.names | every, line.runtime)

    def held(self, level: dict[int, Any]) -> list[Any]:
        """What the objects of a level hold, and what the code among them names."""
        kinds = {k for k in set(map(type, level.values())) if issubclass(k, (type, FunctionType))}
        if not kinds:
            return inside(level)
        held = gc.get_referents(*[i for i in level.values() if type(i) not in kinds])
        for item in level.values():
            if type(item) in kinds:
                held += self._in_class(item) if isinstance(item, type) else self._in_function(item)
        return held

    def _in_function(self, function: FunctionType) -> list[Any]:
        cells = [cell.cell_contents for cell in function.__closure__ or () if cell != _EMPTY]
        held = [value for name, value in vars(function).items() if name == "__wrapped__"]
        library = _library(function.__globals__)
        if library is not None:
            # Its names are its module's own. What it closes over can be the program's (the
            # function it decorates); of what Kedi's functions close over, only code: the rest
            # is Kedi's hold on the whole program.
            if codec.of_kedi(library):
                cells = [cell for cell in cells if isinstance(cell, (FunctionType, MethodType))]
            return held + cells
        self._found |= self._values.kept.get(id(function), set())
        return [
            *held,
            *cells,
            *(function.__defaults__ or ()),
            *(function.__kwdefaults__ or {}).values(),
            *attributes(function).values(),
            *self._named(function.__globals__, _names_in(function.__code__)),
        ]

    def _in_class(self, item: type) -> list[Any]:
        held: list[Any] = []
        for base in item.__mro__:
            if base is not object and not importable(base):
                self._found |= self._values.kept.get(id(base), set())
                held += [m for n, m in list(vars(base).items()) if not n.startswith("__pydantic")]
        return [member for member in held if not isinstance(member, type)]

    def _named(self, space: Any, names: Iterable[str], owner: Any = None) -> list[Any]:
        """What names stand for in the globals of a function: a prelude (None: ``owner``, the
        program, has none), or the environment of a program's Python. A name a prelude does not
        have is looked up in the program."""
        module = self._values.spaces.get(id(space), "")
        owner = owner or self._values.modules.get(module)
        scopes = [space, owner and owner._import_env, self._bindings]
        held = []
        for name in names:
            if (id(space), name) in self._followed:
                continue
            self._followed.add((id(space), name))
            if name in _EVERYTHING:
                self._found |= self._values.names
                held += self._values.now.values()
            if (module, name) in self._values.names:
                self._found.add((module, name))
            held += [
                codec.settled(dict.__getitem__(scope, name))
                for scope in scopes
                if scope and dict.__contains__(scope, name)
            ]
        return held


def _library(space: Any) -> str | None:
    """The Python module these globals are, by name (None: a prelude, or a program's Python)."""
    name = dict.get(space, "__name__")
    module = sys.modules.get(name) if isinstance(name, str) else None
    return name if module is not None and vars(module) is space else None
