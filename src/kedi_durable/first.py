"""What the preludes made at the first start of a run, and how the starts after it have that again.

A prelude runs on every start, and can make something else each time: it reads a file that the run
has changed since, the clock, or picks at random. So can a Python file of the program, which runs
when it is imported. A run goes on with the data that it began with. So the journal holds the values
of both as the first start made them, and a later one gives them back, in the objects that it has
(:mod:`kedi_durable.tables`). These are not put back:

- **What an edit made new,** by the lines that were changed and by those that read what these make
  (:mod:`kedi_durable.origins`).
- **What comes from the environment** is in no record: every start has the new one. Data that was
  loaded with a key is kept, and the key is not: nor is any value that holds its text. What was
  made from another variable is new once that has another text.
- **What pickle cannot write:** a connection, a lock. The line that makes such a value runs again if
  something that it reads was put back.
- **Values of more than** :data:`LARGE` bytes. The journal knows them by their fingerprints, and a
  run stops if it does not get the same again.

So a value can be another one than it was when a step ran that reads it. The journal knows which
ones: it keeps the fingerprints of all, but for secrets, and with which ones each record was made
(:meth:`First.others_at`).
"""

from __future__ import annotations

import ast
import hashlib
import os
import pickle
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Set
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from typing import Any

from .codec import Own
from .contents import Look, lasting, taken_apart
from .errors import Unrecordable
from .origins import UNKNOWN, Line, Origins, Source
from .own_files import PYTHON, OwnModule
from .reach import Name, said
from .tables import Table, table

LARGE = 16 << 20

_SECRET = re.compile(
    r"(?:^|_)(?:pass|pwd|pat|creds?|credentials?|auth|authorization|cookie|dsn|private)(?:_|$)"
    r"|(?:key|token|secret|password|passwd)s?(?:_|$)",
    re.IGNORECASE,
)
_CREDENTIALS = re.compile(r"://[^/\s:@]*:[^/\s@]+@")
_SHORTEST = 8  # characters of a secret, for looking for its text in other values


def is_secret(variable: str) -> bool:
    """Whether the variable of the environment holds a secret, by its name or by what it says."""
    if variable == UNKNOWN or _SECRET.search(variable):
        return True
    return _CREDENTIALS.search(os.environ.get(variable, "")) is not None


@dataclass(frozen=True)
class Made:
    """What the prelude of a module made, in that version of the program. ``marks``: what tells each
    value from another one; ``tables``: those that can be made from it again; ``variables``: what
    the environment said, as a digest, and ``given``: the marks of the values that come from there,
    both without the secrets. ``since``: the first record that was made with these values, and
    ``before``: the marks of those that the earlier ones were made with, each time with the first
    record that was not."""

    version: int
    late: bool  # a line of the program imported it
    marks: dict[Name, bytes]
    tables: dict[Name, Table]
    variables: dict[str, str]
    given: dict[Name, bytes]
    since: int
    before: tuple[tuple[int, dict[Name, bytes]], ...]

    @property
    def all_marks(self) -> dict[Name, bytes]:
        return self.marks | self.given


@dataclass(frozen=True)
class Start:
    """What the preludes made in this start, with a look at each value. ``own``: the names of their
    objects."""

    now: Mapping[Name, Any]
    looks: Mapping[Name, Look]
    own: Own
    owner: Callable[[str], Any]


Sharing = Callable[[Set[Name]], Set[Name]]
"""The values that hold an object together with one of these."""


class First:
    """``files``: those of each version of the program, by their paths in its ``folder``, and
    ``now``: this version. ``made``: what the journal holds, by module. ``lenient``: the run goes on
    with data that is not what it was."""

    def __init__(
        self,
        folder: Path,
        files: Mapping[int, Mapping[str, str]],
        now: int,
        made: Mapping[str, bytes],
        *,
        lenient: bool = False,
    ) -> None:
        self._folder = folder
        self._files = files
        self._now = now
        self._made: dict[str, Made] = {name: pickle.loads(each) for name, each in made.items()}
        self.lenient = lenient
        self._modules: Mapping[str, Any] = {}
        self._starting: Set[str] = frozenset()
        self._late = False
        self._origins = Origins({}, {})
        self._new: set[Name] = set()  # what is not as it was, and not put back

    @property
    def python(self) -> set[str]:
        """The program's own Python files."""
        files = (self._folder / name for name in self._files.get(self._now, {}))
        return {os.path.realpath(file) for file in files if file.suffix == ".py"}

    def late(self) -> list[str]:
        """The Python modules that lines of the program imported first, in earlier attempts."""
        return [name.removeprefix(PYTHON) for name, made in self._made.items() if made.late]

    def starts(
        self, modules: Mapping[str, Any], starting: Set[str], sharing: Sharing, *, late: bool
    ) -> None:
        """The preludes of ``modules`` have run, those of the ``starting`` ones just now. ``late``:
        while a line of the program did."""
        self._modules, self._starting, self._late = modules, starting, late
        self._origins = self._origins_in(self._now)
        self._new = set()
        for module in starting & self._made.keys():
            made = self._made[module]
            new = self._edited(made.version, sharing) | self._of_others(made.variables)
            self._new |= {name for name in new if name[0] == module}

    # The program's lines ------------------------------------------------------------------------

    def _origins_in(self, version: int) -> Origins:
        files = self._files.get(version, {})
        sources = {name: self._source(owner, files) for name, owner in self._modules.items()}
        own = {name.removeprefix(PYTHON): name for name in sources if name.startswith(PYTHON)}
        return Origins(sources, own)

    def _source(self, owner: Any, files: Mapping[str, str]) -> Source:
        from kedi.lang.compiler.module_loader import _program_source_path
        from kedi.lang.parser import parse_program

        own = owner.module if isinstance(owner, OwnModule) else None
        path = own.__file__ if own else _program_source_path(owner._program)
        text = files.get(os.path.relpath(os.path.realpath(path), self._folder), "") if path else ""
        if own:
            return Source(text, own.__package__ or "")
        return Source(parse_program(text, source_path=str(path)).prelude or "")

    def _edited(self, before: int, sharing: Sharing) -> set[Name]:
        """What the lines make that are not as they were in that version."""
        if before == self._now:
            return set()
        lines = self._origins.changed_since(self._origins_in(before))
        found = self._origins.made_from(set(), lines)
        changes = (line.changes for line in {*lines, *self._origins.lines})
        together = sharing(found & set().union(*changes))
        return self._origins.made_from(found | {*map(_owner, together)})

    def _of_others(self, before: Mapping[str, str]) -> set[Name]:
        """What is made from variables of the environment that say something else now."""
        now = self._variables()
        others = {name for name in {**before, **now} if before.get(name) != now.get(name)}
        names = {name for line in self._origins.lines for name in line.makes}
        return {name for name in names if not others.isdisjoint(self._origins.variables(name))}

    def _variables(self) -> dict[str, str]:
        asked = {name for line in self._origins.lines for name in line.variables}
        return {
            name: hashlib.sha256(os.environ[name].encode()).hexdigest()
            for name in asked
            if name in os.environ and not is_secret(name)
        }

    # What the journal gets ------------------------------------------------------------------------

    def record(self, values: Start, since: int) -> dict[str, bytes]:
        """What the preludes made that the journal does not have. ``since``: the next record."""
        modules = {
            module
            for module in self._starting
            if module not in self._made
            or self._made[module].version != self._now
            or any(name[0] == module for name in self._new)
        }
        if not modules:
            return {}
        variables = self._variables()
        made = {}
        for module in modules:
            was, before = self._made.get(module), ()
            if was is not None:
                before = was.before
                if was.since < since:
                    before = (*before, (since, was.all_marks))
            made[module] = Made(self._now, self._late, {}, {}, variables, {}, since, before)
        kept_out = dict(self._from_environment(values))
        for name, found in values.looks.items():
            mark = lasting(found.mark)
            if name[0] not in modules or mark is None:
                continue
            owner, of = values.owner(name[0]), made[name[0]]
            if name in kept_out:
                if not kept_out[name]:
                    of.given[name] = mark
                continue
            try:
                if found.written is None:
                    found = taken_apart(values.now[name], owner, Own(defined=values.own.defined))
                if sum(map(len, found.written or ())) <= LARGE:
                    of.tables[name] = table(found, owner, values.own.defined, values.own.names)
            except Unrecordable:
                continue  # pickle writes it, and does not load it again
            of.marks[name] = mark
        self._made |= made
        return {module: pickle.dumps(each) for module, each in made.items()}

    def others_at(self, record: int) -> set[Name]:
        """The values that were something else when that record was made."""
        found = set()
        for made in self._made.values():
            was = next((marks for until, marks in made.before if record < until), {})
            now = made.all_marks if was else {}
            found |= {name for name, mark in was.items() if now.get(name, mark) != mark}
        return found

    # What a later start puts back -----------------------------------------------------------------

    def differing(self, values: Start) -> set[Name]:
        """What the preludes made otherwise this time, and is put back."""
        return {
            name
            for name, mark in self._recorded("marks").items()
            if name not in values.looks or lasting(values.looks[name].mark) != mark
        }

    def tables(self) -> dict[Name, Table]:
        return self._recorded("tables")

    def _recorded(self, what: str) -> dict[Name, Any]:
        return {
            name: kept
            for module in self._starting & self._made.keys()
            for name, kept in getattr(self._made[module], what).items()
            if _owner(name) not in self._new
        }

    def too_large(self, names: Set[Name]) -> list[str]:
        """Those among the names that cannot be put back. From here on they are new."""
        large = names - self.tables().keys()
        if large:
            self._new |= self._origins.made_from({*map(_owner, large)})
        return sorted(name for _, name in large)

    def tell(self, back: Set[Name]) -> None:
        """Say so, where somebody can see why the program does not have its new data."""
        for module in {module: None for module, _ in back}:
            whose = "the prelude"
            if module.startswith(PYTHON):
                whose = f"the module {module.removeprefix(PYTHON)}"
            names = sorted({said(_owner(name)[1]) for name in back if name[0] == module})
            print(
                f"kedi-durable: {whose} made another {listed(names)} than at the first start; the "
                "run goes on with what it began with",
                file=sys.stderr,
                flush=True,
            )

    def again(self, back: Set[Name]) -> list[Line]:
        """The lines to run again now that these values were put back: what they make is in no
        record, and they read one of these."""
        kept = self.tables()
        return self._origins.again(
            {*map(_owner, back)}, lambda name: name[0] in self._starting and name not in kept
        )

    def run(self, lines: Iterable[Line]) -> None:
        for module, some in groupby(lines, attrgetter("module")):
            _run(self._modules[module], [*some])

    # The environment ------------------------------------------------------------------------------

    @cached_property
    def _secrets(self) -> set[str]:
        return {text for name, text in os.environ.items() if is_secret(name)}

    def is_secret(self, value: Any) -> bool:
        """Whether a value that the program has is a text with a secret of the environment in it."""
        texts = (text for text in self._secrets if len(text) >= _SHORTEST)
        return isinstance(value, str) and any(text in value for text in texts)

    def _from_environment(self, values: Start) -> Iterator[tuple[Name, bool]]:
        """The values that no record keeps, each with whether it can hold a secret."""
        secrets, rest = {*self._secrets}, []
        for name, value in values.now.items():
            variables = self._origins.variables(_owner(name))
            hidden = any(map(is_secret, variables)) and _SECRET.search(name[1]) is not None
            if variables and (hidden or self._origins.is_plain(_owner(name))):
                secrets |= {*_secrets_in(value, hidden)}
                yield name, any(map(is_secret, variables))
            else:
                rest.append((name, value))
        texts = [text.encode() for text in secrets if len(text) >= _SHORTEST]
        for name, value in rest if texts else ():
            written = values.looks[name].written if name in values.looks else None
            said = (repr(value).encode(),) if written is None else written
            if any(text in part for text in texts for part in said):
                yield name, True


def _run(owner: Any, lines: list[Line]) -> None:
    """Run these lines of a prelude, or of a Python file, each where it stands."""
    from kedi.errors import KediTraceFrame

    if isinstance(owner, OwnModule):
        tree = ast.Module([line.node for line in lines], [])
        space = vars(owner.module)
        flags = getattr(space.get("annotations"), "compiler_flag", 0)  # of its `__future__`
        exec(compile(tree, owner.module.__file__ or "", "exec", flags), space)
        return
    program = owner._program
    stands = {n for x in lines for n in range(x.node.lineno, (x.node.end_lineno or 0) + 1)}
    text = program.prelude.splitlines()
    code = "\n".join(line if n in stands else "" for n, line in enumerate(text, 1))
    frame = KediTraceFrame(kind="prelude", label="prelude", span=program.prelude_loc)
    with owner.trace_frame(frame):
        owner.executor.execute_prelude_incremental(owner, code, owner._prelude_env)


def _secrets_in(value: Any, hidden: bool) -> Iterator[str]:
    """The texts in a value from the environment that are secrets: all of it (``hidden``), or what
    its entries or attributes call so."""
    if isinstance(value, str):
        if hidden:
            yield value
        return
    entries = value if isinstance(value, Mapping) else getattr(value, "__dict__", {})
    for name, entry in [*entries.items()]:
        if isinstance(entry, str) and (hidden or _SECRET.search(str(name))):
            yield entry


def _owner(name: Name) -> Name:
    """The name that a line gives the value, or the class or function that keeps it."""
    return name[0], name[1].partition(".")[0]


def listed(names: Iterable[str]) -> str:
    *rest, last = names
    return f"{', '.join(rest)} and {last}" if rest else last
