"""The statements of a program, each named by its text.

A step's key says which statement made it. The place of a statement in its file changes with every
line that is added above it, so a statement is named by what it says: by its own text, by what it
stands in (a procedure, a loop with its header), and, among those there that say the same, by which
of them it is. An edit elsewhere leaves the name as it is, so the step keeps its record. An edited
statement has another name: none of its steps ran yet.

A procedure, a judge and an agent profile are named by the name that they define: an edit of one
statement in them leaves the others as they were. What is a part of a statement, such as the Python
in a prompt, is named by its text too, after the statement's name. What stands in no file that is
known here (a form given to ``--forms``) is named by its offset.
"""

from __future__ import annotations

import hashlib
import os
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass
from math import inf
from pathlib import Path
from typing import Any

from .naming import INSIDE

_BODIES = frozenset({"body", "else_body", "map_body", "arms"})
"""The fields in which a statement holds others: those have names of their own."""

_OFFSET = "+"


@dataclass(frozen=True)
class _Statement:
    start: int
    end: int
    name: str
    after: str | None  # the one before it, in the same body
    inside: tuple[tuple[int, int], ...]  # where the statements in it stand
    parts: tuple[tuple[int, int], ...] | None  # of a definition: where the parts of it stand


class Sites:
    """The statements of a program's Kedi files. ``files``: the text of each, by its path from the
    program's folder; the first is the program, and the names of its statements do not say where
    they are from."""

    def __init__(self, files: Mapping[str, str]) -> None:
        self._texts: dict[str, bytes] = {}
        self._statements: dict[str, list[_Statement]] = {}
        self._starts: dict[str, int] = {}  # where each name is
        self._after: dict[str, str | None] = {}  # the statement before it, in the same body
        self._defined: dict[str, set[str]] = {}  # the names of the parts of each definition
        for number, (file, text) in enumerate(files.items()):
            raw = self._texts[file] = text.encode()
            found = sorted(
                _statements(raw, _parsed(text, file), _hash(file) if number else ""),
                key=lambda statement: statement.start,
            )
            self._statements[file] = found
            self._starts.update((statement.name, statement.start) for statement in found)
            self._after.update((statement.name, statement.after) for statement in found)
            for statement in found:
                if statement.parts is not None:
                    self._defined[statement.name] = {
                        self.name(file, *part) for part in statement.parts
                    }

    def name(self, file: str, start: int, end: int) -> str:
        """The name of what stands there."""
        raw = self._texts.get(file, b"")
        end = start + len(raw[start:end].rstrip())
        around = self._around(file, start, end)
        if around is None:
            return f"{_OFFSET}{start}"
        if (around.start, around.end) == (start, end):
            return around.name
        part = raw[start:end]
        same = sum(piece.count(part) for piece in _own(raw, around, start)) if part else 0
        return f"{around.name}.{_hash(part)[:6]}{f'-{same}' if same else ''}"

    def _around(self, file: str, start: int, end: int) -> _Statement | None:
        found = self._statements.get(file, [])
        last = bisect_right(found, start, key=lambda statement: statement.start)
        return next((each for each in reversed(found[:last]) if each.end >= end), None)

    def has(self, name: str) -> bool:
        """Whether that stands in the program. (Of a place in no known file it cannot be told.)"""
        statement, _, part = name.partition(".")
        if part and statement in self._defined:
            return name in self._defined[statement]
        return not statement or statement.startswith(_OFFSET) or statement in self._starts

    def place(self, name: str, now: Sites) -> float:
        """Where the statement stands in its file: of two in one body, which comes first. One that
        only the program ``now`` has comes right after those that stand before it there."""
        if name.startswith(_OFFSET):
            return int(name.removeprefix(_OFFSET))
        before: str | None = name.partition(".")[0]
        if before in self._starts:
            return self._starts[before]
        while before is not None and before not in self._starts:
            before = now._after.get(before)
        return -1 if before is None else self._starts[before] + 0.5


def _hash(text: str | bytes) -> str:
    raw = text.encode() if isinstance(text, str) else text
    return hashlib.sha256(raw).hexdigest()[:10]


def _parsed(text: str, file: str) -> Any:
    from kedi.lang.parser import parse_program
    from kedi.lang.parser.diagnostics import KediParseError

    try:
        return parse_program(text, source_path=file)
    except KediParseError:  # an earlier program, of another version of Kedi: all of it is new
        return None


def _own(raw: bytes, statement: _Statement, until: int) -> Iterator[bytes]:
    """The text of the statement up to there, without the statements in it."""
    at = statement.start
    for start, end in statement.inside:
        if start >= until:
            break
        yield raw[at:start]
        at = end
    yield raw[at:until]


def _statements(raw: bytes, program: Any, top: str) -> Iterator[_Statement]:
    """Every statement of a parsed file, with its name."""
    from kedi.lang.ast import JudgeDefStmt, ProcedureDef, ProfileDefStmt

    def span(loc: Any) -> tuple[int, int]:
        return loc.start_byte, loc.start_byte + len(raw[loc.start_byte : loc.end_byte].rstrip())

    block = getattr(program, "prelude_loc", None)
    if block is not None:
        yield _Statement(*span(block), _hash(f"{top}\0block"), None, (), ())
    pending = [(top, _held(getattr(program, "ordered_toplevel", ())))]
    while pending:
        outer, held = pending.pop()
        alike: Counter[str] = Counter()
        before = None
        for field, node in held:
            (start, end), inside = span(node.loc), _inside(node)
            spans = tuple(sorted(span(each.loc) for _, each in inside))
            defines = isinstance(node, (JudgeDefStmt, ProcedureDef, ProfileDefStmt))
            if defines:
                said = f"{type(node).__name__} {node.name}"
            else:
                text = raw[start : spans[0][0] if spans else end].decode(errors="replace")
                said = " ".join(text.split())
            name = _hash(f"{outer}\0{field}\0{said}")
            alike[name] += 1
            if alike[name] > 1:
                name = _hash(f"{name}\0{alike[name]}")
            parts = tuple({span(part) for part in _parts(node)}) if defines else None
            yield _Statement(start, end, name, before, spans, parts)
            before = name
            pending.append((name, inside))


def _held(nodes: Iterable[Any], field: str = "") -> list[tuple[str, Any]]:
    """The statements among the nodes. One that only holds a definition is that definition."""
    found = [getattr(node, "proc", None) or node for node in nodes]
    return [(field, node) for node in found if getattr(node, "loc", None) is not None]


def _inside(node: Any) -> list[tuple[str, Any]]:
    """The statements that stand in this one, with no other between."""
    return [
        found
        for field in fields(node)
        if field.name in _BODIES
        for found in _held(getattr(node, field.name) or (), field.name)
    ]


def _parts(node: Any) -> Iterator[Any]:
    """The places of all that a definition is made of, but for the statements in it."""
    from kedi.lang.ast import Span

    if isinstance(node, Span):
        yield node
    elif isinstance(node, Mapping):
        for value in node.values():
            yield from _parts(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _parts(value)
    elif is_dataclass(node):
        for field in fields(node):
            if field.name not in _BODIES:
                yield from _parts(getattr(node, field.name))


# What is where now --------------------------------------------------------------------------------

_FRAME = re.compile(
    r"([^:]*):[^:]*:(.*?)@((?:[0-9a-f]{10}(?:\.[0-9a-f]{6}(?:-\d+)?)?|\+\d+)?)([#:].*)?",
    re.DOTALL,
)
"""A frame of a call path, as :func:`~kedi_durable.naming.call_path` writes it: its kind, label and
name; and what a unit's key adds to the last one."""


class Versions:
    """The program of a run as it is now, and as it was when its steps were recorded. ``files``:
    the Kedi files of each version; ``now``: the one that runs. A step names its version."""

    def __init__(self, folder: Path, files: Mapping[int, Mapping[str, str]], now: int = 1) -> None:
        self._folder = folder
        self._files: dict[str | None, str] = {}  # the names of the files that Kedi told of
        self._all = {version: Sites(texts) for version, texts in files.items()}
        self._now = self._all[now]
        self.now = now

    def name(self, span: Any) -> str:
        """The name of the statement, or of the part of one, that stands there."""
        if span is None:
            return ""
        path = span.source_path
        if path is not None and path not in self._files:
            self._files[path] = os.path.relpath(Path(path).resolve(), self._folder)
        return self._now.name(self._files.get(path, ""), span.start_byte, span.end_byte)

    def is_gone(self, key: str, version: int) -> bool:
        """Whether a statement that the unit was recorded under is in the program no more."""
        return version != self.now and self._differs(key, self._all.get(version), self._now)

    def is_new(self, key: str, version: int) -> bool:
        """Whether a statement that the unit stands in was not in the program of that version."""
        return version != self.now and self._differs(key, self._now, self._all.get(version))

    @staticmethod
    def _differs(key: str, one: Sites | None, other: Sites | None) -> bool:
        if one is None or other is None:
            return False
        names = [name for _, _, name, _ in _frames(key)]
        return any(one.has(name) and not other.has(name) for name in names)

    def comes_before(self, key: str, version: int, other: str) -> bool | None:
        """Whether the program of that version, which made the record ``key``, came to that before
        it came to where ``other`` stands now. None: the two are in calls made at one place."""
        then = self._all.get(version, self._now)
        for one, two in zip(self._way(key, then), self._way(other, then), strict=False):
            if isinstance(one, str) or isinstance(two, str):
                if one != two:
                    return None
            elif one != two:
                return one < two
        return False

    def _way(self, key: str, then: Sites) -> Iterator[tuple[float, float] | str]:
        """Where the program is as it comes to the unit: a place for each thing it is in by then.
        A loop's condition is asked before each of its iterations, and its map stage is the last."""
        frames = _frames(key)
        for kind, label, name, end in frames:
            if kind == "iteration":
                yield float(label.rpartition(" ")[2]), 0.0
            elif kind == "map":
                yield inf, 0.0
            elif label == "loop condition":
                asked = frames[-1][3].removeprefix("#")
                yield (int(asked) if asked.isdigit() else 0) + 0.5, 0.0
            elif name and kind != "if":  # (the condition of an `if` stands beside that, not in it)
                yield 0.0, then.place(name, self._now)
            if end.startswith(":"):
                yield end


def _frames(key: str) -> list[tuple[str, str, str, str]]:
    first, *rest = key.split(INSIDE)
    *_, first = first.split(":", len(rest) + 1)
    found = [_FRAME.fullmatch(frame) for site in (first, *rest) for frame in site.split(">")]
    return [match.groups("") for match in found if match]  # type: ignore[misc]


def kedi_files(files: Mapping[str, str]) -> dict[str, str]:
    """Those of a program's files that have statements."""
    return {
        name: text
        for name, text in files.items()
        if name.endswith(".kedi") and not name.endswith(".val.kedi")
    }
