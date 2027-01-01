"""What the values that a program's Python defines are made from, told by the lines that make them.

The preludes, and the program's own Python files, run on every start, and what they make is put back
as it was at the first one (:mod:`kedi_durable.first`). That needs to know three things:

- **What an edit made new.** A line gives names their values, or changes what they hold: what it
  assigns a part of, the object of a method, what it hands to a call. It makes that from the names
  that it reads, also in the functions it calls. So a value is new if a line that was edited made
  it, or one that reads a new value.
- **What comes from the environment,** and from which of its variables. A key can be another one on
  each start, and is in no record.
- **Which lines have to run again** once the values that they read were put back: those that make
  what no record holds, such as a connection to a file whose name holds the time.

It is read from the code, and nothing runs. A name counts for all that it can stand for, so this
rather takes a value for new that is not.
"""

from __future__ import annotations

import ast
import copy
import re
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Set
from contextlib import contextmanager
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import cached_property, partial
from importlib.util import resolve_name
from typing import Any

from .reach import Name

UNKNOWN = ""
"""In the place of a variable's name: the code reads the environment, and does not say what."""

_READS_ONE = frozenset({"os.getenv", "os.getenvb", "os.environ.get", "os.environ.pop"})
_READS_ANY = re.compile(
    r"os\.environb?|dotenv\.(main\.)?dotenv_values|getpass\.getpass"
    r"|keyring\.get_(password|credential)|(pydantic_settings|pydantic(\.v1)?)\.BaseSettings"
    r"|decouple\.(auto)?config|environs?\.Env"
)

_changes_it = re.compile(
    "add|append|appendleft|clear|discard|extend|extendleft|insert|pop|popitem|popleft|remove"
    "|reverse|rotate|setdefault|sort|update"
).fullmatch
"""Methods that change their object, also where their value is used."""
_takes_from_it = re.compile("next|heappop|heappushpop|heapreplace").fullmatch
"""Functions that change what they are given first."""
_only_says = re.compile("print|pprint|log|debug|info|warning|error|exception|critical").fullmatch
"""Calls that change nothing, though their value is not used."""

_is_plain_call = re.compile(
    "bool|bytes|dict|float|frozenset|int|len|list|max|min|set|sorted|str|sum|tuple"
).fullmatch
_is_plain_method = re.compile(
    "capitalize|casefold|copy|decode|encode|endswith|format|get|items|join|keys|lower|lstrip"
    "|partition|removeprefix|removesuffix|replace|rpartition|rsplit|rstrip|split|splitlines"
    "|startswith|strip|title|upper|values"
).fullmatch
"""What gives the same again for the same: see :meth:`Origins.is_plain`."""


@dataclass(frozen=True)
class Source:
    """The Python that runs first in a module. ``package``: what its relative imports start from."""

    text: str
    package: str = ""


@dataclass(eq=False)
class Line:
    """A statement at the top of a module, and the names of values that it deals with."""

    module: str
    node: ast.stmt
    said: str  # what it says, without where it stands
    binds: set[Name] = field(default_factory=set)
    changes: set[Name] = field(default_factory=set)  # in place
    reads: set[Name] = field(default_factory=set)
    variables: set[str] = field(default_factory=set)  # of the environment
    acts: set[Name] = field(default_factory=set)  # what a call of what it defines changes

    @property
    def makes(self) -> set[Name]:
        return self.binds | self.changes

    @property
    def defines(self) -> bool:
        """Whether it only makes functions, classes or modules, or says something."""
        return isinstance(self.node, _DEFINITIONS)


_DEFINITIONS = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Import,
    ast.ImportFrom,
)


class Origins:
    """``sources``: the modules by their names, in the order that they run in. ``own``: those among
    them that are Python files, by the names that Python has for them."""

    def __init__(self, sources: Mapping[str, Source], own: Mapping[str, str]) -> None:
        self._modules = {name: _Module(name, source, self) for name, source in sources.items()}
        self.own = own
        self.lines = [line for module in self._modules.values() for line in module.lines()]
        self._spread_acts()

    def names_of(self, module: str) -> set[Name]:
        return {(module, name) for name in self._modules[module].bound}

    def elsewhere(self, name: str) -> set[Name]:
        """The values of Kedi modules that code can have by this name, which its own module does not
        have: what a module exports."""
        own = self.own.values()
        return {
            (module.name, name)
            for module in self._modules.values()
            if name in module.bound and module.name not in own
        }

    def _spread_acts(self) -> None:
        """A line that calls a function changes what that does, and so does what it makes of it."""
        acts: dict[Name, set[Name]] = {}
        for line in self.lines:
            for name in line.binds:
                acts.setdefault(name, set()).update(line.acts)
        grows = True
        while grows:
            grows = False
            for line in self.lines:
                done = set().union(*(acts.get(name, ()) for name in line.reads))
                for name in line.binds if done else ():
                    grows = grows or not done <= acts[name]
                    acts[name] |= done
        for line in self.lines:
            if not line.defines:
                line.changes.update(*(acts.get(name, ()) for name in line.reads))

    # What is new ------------------------------------------------------------------------------

    def changed_since(self, before: Origins) -> list[Line]:
        """The lines that were not in the program before, and those that are in it no more."""
        lines = []
        for name in {**self._modules, **before._modules}:
            then, now = (
                [line for line in origins.lines if line.module == name]
                for origins in (before, self)
            )
            same = SequenceMatcher(None, [x.said for x in then], [x.said for x in now], False)
            for kind, a, b, c, d in same.get_opcodes():
                if kind != "equal":
                    lines += [*then[a:b], *now[c:d]]
        return lines

    def made_from(self, names: Set[Name], lines: Iterable[Line] = ()) -> set[Name]:
        """All values that are made from these, and those that these lines make."""
        found = set(names).union(*(line.makes for line in lines))
        grows = True
        while grows:
            new = set().union(*(x.makes for x in self.lines if not x.reads.isdisjoint(found)))
            grows = not new <= found
            found |= new
        return found

    def again(self, changed: Set[Name], unkept: Callable[[Name], bool]) -> list[Line]:
        """The lines that have to run again now that these values are others, for what they make
        and no record holds (``unkept``). Such a value is made from its first line on."""
        others, lines = set(changed), set()
        grows = True
        while grows:
            new = {
                line
                for line in self.lines
                if not (line.defines or line in lines)
                and any(
                    map(
                        unkept, line.makes & others if line.reads.isdisjoint(others) else line.makes
                    )
                )
            }
            grows = bool(new)
            lines |= new
            others.update(name for line in new for name in line.makes if unkept(name))
        return [line for line in self.lines if line in lines]

    # The environment ----------------------------------------------------------------------------

    def variables(self, name: Name) -> set[str]:
        """The variables of the environment that the value is made from."""
        return self._variables.get(name, set())

    @cached_property
    def _variables(self) -> dict[Name, set[str]]:
        found: dict[Name, set[str]] = {}
        grows = True
        while grows:
            grows = False
            for line in self.lines:
                read = line.variables.union(*(found.get(name, ()) for name in line.reads))
                for name in line.makes if read else ():
                    known = found.setdefault(name, set())
                    grows = grows or not read <= known
                    known |= read
        return found

    def is_plain(self, name: Name, _asked: frozenset[Name] = frozenset()) -> bool:
        """Whether the value is made of the environment and of what the code says, and of nothing
        else: with the same environment every start makes the same."""
        if name in _asked:
            return True
        lines = [line for line in self.lines if name in line.makes]
        plain = partial(self.is_plain, _asked=_asked | {name})
        return bool(lines) and all(self._modules[x.module].is_plain(x.node, plain) for x in lines)


class _Module:
    def __init__(self, name: str, source: Source, origins: Origins) -> None:
        self.name = name
        self._origins = origins
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._tree = ast.parse(source.text)
        # What its imports give a name, by where that comes from: ``os.environ``.
        self._imports = {
            local: origin
            for node in ast.walk(self._tree)
            for local, origin in _imported(node, source.package)
        }
        plain = [node for node in ast.walk(self._tree) if isinstance(node, ast.Import)]
        self._libraries = {origin for node in plain for _, origin in _imported(node, "")}
        self.bound = {*_bound(*self._tree.body)}

    def lines(self) -> Iterator[Line]:
        for node in _each_alone(self._tree.body):
            binds = {(self.name, name) for name in _bound(node)}
            yield _Reader(self, Line(self.name, node, ast.dump(node), binds)).line

    def origin(self, chain: tuple[str, ...]) -> tuple[str, ...]:
        """Where a dotted name comes from, if an import gives it."""
        origin = self._imports.get(chain[0])
        return chain if origin is None else (*origin.split("."), *chain[1:])

    def is_library(self, name: str) -> bool:
        """Whether that is a Python module which is not the program's own."""
        found = self._imports.get(name)
        return found in self._libraries and found not in self._origins.own

    def stands_for(self, chain: tuple[str, ...]) -> set[Name]:
        """The values that a dotted name can stand for."""
        first = chain[0]
        if first not in self.bound:
            return self._origins.elsewhere(first)
        found = {(self.name, first)}
        if first in self._imports:
            parts, own = self.origin(chain), self._origins.own
            if module := own.get(".".join(parts)):  # the module itself
                return found | self._origins.names_of(module)
            for end in range(len(parts) - 1, 0, -1):
                if module := own.get(".".join(parts[:end])):
                    return {*found, (module, parts[end])}
        return found

    def is_plain(self, node: ast.AST | None, plain: Callable[[Name], bool]) -> bool:
        """Whether a line, or an expression in it, gives the same on every start with the same
        environment. ``plain`` tells it of a value."""

        def all_of(*nodes: ast.AST | None) -> bool:
            return all(self.is_plain(each, plain) for each in nodes)

        match node:
            case None | ast.Constant():
                return True
            case ast.Assign(targets=targets, value=value):
                return all_of(value, *targets)
            case (
                ast.AnnAssign(target=target, value=value)
                | ast.AugAssign(target=target, value=value)
            ):
                return all_of(value, target)
            case ast.Expr(value=ast.Call(func=ast.Attribute(value=of, attr=attr)) as call):
                return _changes_it(attr) is not None and all_of(
                    of, *call.args, *map(_value, call.keywords)
                )
            case ast.ClassDef(bases=bases):
                return any(map(self.reads_any, bases)) or (bool(bases) and all_of(*bases))
            case ast.ImportFrom():  # from a file of the program
                found = {x for name in _bound(node) for x in self.stands_for((name,))}
                return any(x[0] != self.name for x in found) and all(map(plain, found))
            case ast.Name(id=name, ctx=ast.Load()):
                return all(map(plain, self.stands_for((name,))))
            case ast.Name():
                return True
            case ast.Call(func=func, args=args, keywords=keywords):
                given = all_of(*args, *map(_value, keywords))
                return given and self._calls_plain(func, plain)
            case ast.Attribute(value=value):
                return self.reads_any(node) or all_of(value)
            case ast.JoinedStr(values=parts) | ast.BoolOp(values=parts):
                return all_of(*parts)
            case ast.Tuple(elts=parts) | ast.List(elts=parts) | ast.Set(elts=parts):
                return all_of(*parts)
            case ast.Dict(keys=keys, values=parts):
                return all_of(*keys, *parts)
            case ast.Compare(left=left, comparators=rest):
                return all_of(left, *rest)
            case (
                ast.FormattedValue()
                | ast.BinOp()
                | ast.UnaryOp()
                | ast.IfExp()
                | ast.Subscript()
                | ast.Slice()
                | ast.Starred()
            ):
                return all_of(*(x for x in ast.iter_child_nodes(node) if isinstance(x, ast.expr)))
        return False

    def _calls_plain(self, func: ast.expr, plain: Callable[[Name], bool]) -> bool:
        chain = _chain(func)
        if chain and (self.reads_any(func) or ".".join(self.origin(chain)) == "pathlib.Path"):
            return True
        if isinstance(func, ast.Attribute):
            return _is_plain_method(func.attr) is not None and self.is_plain(func.value, plain)
        if not isinstance(func, ast.Name):
            return False
        names = self.stands_for((func.id,))
        return all(map(plain, names)) if names else _is_plain_call(func.id) is not None

    def reads_any(self, node: ast.expr) -> bool:
        """Whether it stands for the environment, or for what reads it."""
        chain = _chain(node)
        origin = ".".join(self.origin(chain)) if chain else ""
        return origin in _READS_ONE or _READS_ANY.match(origin) is not None


class _Reader(ast.NodeVisitor):
    """Reads one line."""

    def __init__(self, module: _Module, line: Line) -> None:
        self._module = module
        self.line = line
        self._own: list[set[str]] = []  # the names that the functions around have for themselves
        # What a name of the line's own was given from (a loop's, a function's): what changes the
        # one changes the other.
        self._given: dict[str, set[Name]] = {}
        self.visit(line.node)

    # Names ------------------------------------------------------------------------------------

    def _is_own(self, name: str) -> bool:
        return any(name in names for names in self._own)

    def _stands_for(self, chain: tuple[str, ...]) -> set[Name]:
        given = self._given.get(chain[0], set())
        return given if self._is_own(chain[0]) else given | self._module.stands_for(chain)

    def _names_in(self, node: ast.AST) -> set[Name]:
        names = (each.id for each in ast.walk(node) if isinstance(each, ast.Name))
        return set().union(*(self._stands_for((name,)) for name in names))

    def _changed(self, node: ast.expr) -> None:
        """The line changes what this stands for."""
        while isinstance(node, (ast.Subscript, ast.Starred)):
            node = node.value
        chain = _chain(node)
        if chain is None and isinstance(node, ast.Attribute):
            return self._changed(node.value)
        if chain is None or not self._module.is_library(chain[0]):
            changed = self.line.acts if self._own else self.line.changes
            changed |= self._stands_for(chain) if chain else self._names_in(node)
        return None

    def _gives(self, target: ast.expr, value: ast.expr) -> None:
        names = self._names_in(value)
        for each in ast.walk(target):
            if isinstance(each, ast.Name) and isinstance(each.ctx, ast.Store):
                self._given.setdefault(each.id, set()).update(names)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self._reads((node.id,), node)
        elif self._own and not self._is_own(node.id):
            self.line.acts.add((self._module.name, node.id))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain = _chain(node)
        if chain is None:
            return self.visit(node.value)
        if not isinstance(node.ctx, ast.Load):
            self._changed(node.value)
        return self._reads(chain, node)

    def _reads(self, chain: tuple[str, ...], node: ast.expr) -> None:
        if self._module.reads_any(node) and not self._is_own(chain[0]):
            self.line.variables.add(UNKNOWN)
        self.line.reads |= self._stands_for(chain)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if not isinstance(node.ctx, ast.Load):
            self._changed(node.value)
            self._visit_all(node.value if _chain(node.value) is None else None, node.slice)
            self.line.reads |= self._names_in(node.value)
        elif not self._reads_variable(node.value, node.slice):
            self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if not self._reads_variable(node.comparators[0], node.left):
            self.generic_visit(node)

    def _reads_variable(self, asked: ast.expr, name: ast.expr) -> bool:
        """Whether this is ``os.environ``, or one of its functions, asked for that name."""
        chain = _chain(asked)
        if not chain or self._is_own(chain[0]):
            return False
        origin = ".".join(self._module.origin(chain))
        if origin not in ("os.environ", *_READS_ONE) or not isinstance(name, ast.Constant):
            return False
        self.line.variables.add(str(name.value))
        return True

    # Calls ------------------------------------------------------------------------------------

    def visit_Call(self, node: ast.Call) -> None:
        func, given = node.func, [*node.args, *map(_value, node.keywords)]
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if isinstance(func, ast.Attribute) and _changes_it(name):
            self._changed(func.value)
        elif _takes_from_it(name) and node.args:
            self._changed(node.args[0])
        if node.args and self._reads_variable(func, node.args[0]):
            self._visit_all(*given[1:])
        else:
            self._visit_all(func, *given)

    def visit_Expr(self, node: ast.Expr) -> None:
        """Its value is not used, so what it calls is called for what that does."""
        call = node.value.value if isinstance(node.value, ast.Await) else node.value
        if isinstance(call, ast.Call):
            func = call.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if not _only_says(name):
                given = [*call.args, *map(_value, call.keywords)]
                given += [func.value] if isinstance(func, ast.Attribute) else []
                for each in given:
                    if isinstance(each, (ast.Name, ast.Attribute, ast.Subscript, ast.Starred)):
                        self._changed(each)
        self.visit(node.value)

    # Values -----------------------------------------------------------------------------------

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._gives(target, node.value)
        self._visit_all(node.value, *node.targets)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._changed(node.target)
        self.line.reads |= self._names_in(node.target)
        self._visit_all(node.value, node.target)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._gives(node.target, node.value)
        self._visit_all(node.value, node.target)

    def visit_For(self, node: ast.For | ast.AsyncFor | ast.comprehension) -> None:
        self._gives(node.target, node.iter)
        self.generic_visit(node)

    visit_AsyncFor = visit_For
    visit_comprehension = visit_For

    def visit_withitem(self, node: ast.withitem) -> None:
        if node.optional_vars is not None:
            self._gives(node.optional_vars, node.context_expr)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.line.reads.update(*(self._stands_for((local,)) for local in _bound(node)))

    # Definitions --------------------------------------------------------------------------------

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._visit_all(*node.decorator_list, *node.args.defaults, *node.args.kw_defaults)
        self._visit_all(node.returns)
        with self._inside(_own_names(node.args, *node.body)):
            self._visit_all(*node.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_all(*node.args.defaults, *node.args.kw_defaults)
        with self._inside(_own_names(node.args, node.body)):
            self.visit(node.body)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_all(*node.decorator_list, *node.bases, *map(_value, node.keywords))
        with self._inside(_own_names(None, *node.body)):
            self._visit_all(*node.body)

    def _comprehends(self, node: Any) -> None:
        names = {
            each.id
            for part in node.generators
            for each in ast.walk(part.target)
            if isinstance(each, ast.Name)
        }
        self._own.append(names)  # (it runs here, so what it changes is changed now)
        changed, self.line.acts = self.line.acts, set()
        self._visit_all(*node.generators)
        self._visit_all(*(x for x in ast.iter_child_nodes(node) if isinstance(x, ast.expr)))
        self._own.pop()
        done, self.line.acts = self.line.acts, changed
        (self.line.acts if self._own else self.line.changes).update(done)

    visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = _comprehends

    @contextmanager
    def _inside(self, names: set[str]) -> Iterator[None]:
        self._own.append(names)
        yield
        self._own.pop()

    def _visit_all(self, *nodes: ast.AST | None) -> None:
        for node in nodes:
            if node is not None:
                self.visit(node)


def _value(keyword: ast.keyword) -> ast.expr:
    return keyword.value


def _chain(node: ast.AST) -> tuple[str, ...] | None:
    """``a.b.c`` as its names. None for anything else."""
    names: list[str] = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    return (node.id, *reversed(names)) if isinstance(node, ast.Name) else None


def _each_alone(nodes: Iterable[ast.stmt]) -> Iterator[ast.stmt]:
    """The statements, and an import of several names as one of each."""
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                alone = copy.copy(node)
                alone.names = [alias]
                yield alone
        else:
            yield node


def _imported(node: ast.AST, package: str) -> Iterator[tuple[str, str]]:
    """The names an import gives, each with where it comes from."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            origin = alias.name if alias.asname else alias.name.partition(".")[0]
            yield alias.asname or origin, origin
    elif isinstance(node, ast.ImportFrom):
        try:
            module = resolve_name("." * node.level + (node.module or ""), package)
        except ImportError:
            return  # no package to be relative to
        for alias in node.names:
            yield alias.asname or alias.name, f"{module}.{alias.name}"


def _here(nodes: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """These nodes, and what is in them, but for the bodies of functions and classes."""
    pending = [*nodes]
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, ast.comprehension):  # it has its names for itself
            pending += [node.iter, *node.ifs]
        elif not isinstance(node, (*_DEFINITIONS[:3], ast.Lambda)):
            pending += ast.iter_child_nodes(node)


def _bound(*nodes: ast.AST) -> Iterator[str]:
    """The names that code gives a value where it stands."""
    for node in _here(nodes):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            yield node.id
        elif isinstance(node, _DEFINITIONS[:3]):
            yield node.name
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            yield from (local for local, _ in _imported(node, "_"))
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            yield node.name


def _own_names(args: ast.arguments | None, *body: ast.AST) -> set[str]:
    """The names that a function, or a class, has for itself."""
    every = {name for node in _here(body) if isinstance(node, ast.Global) for name in node.names}
    given = [node.arg for node in ast.walk(args) if isinstance(node, ast.arg)] if args else []
    return {*given, *_bound(*body)} - every
