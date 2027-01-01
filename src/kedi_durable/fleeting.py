"""Values that are used up while a program runs, and that no record can hold.

Every start makes the values again that pickle cannot write. That is right for a connection, and
wrong for a generator: the run would draw from it what it had drawn before. So a run does not begin
with one. The list is closed. What a library has of this kind (a consumer of a message queue) is
taken for a connection: the other side knows how far it came.
"""

from __future__ import annotations

import gc
import os
import sqlite3
import sys
from collections import deque
from collections.abc import Callable, Iterator
from io import IOBase
from types import AsyncGeneratorType, CoroutineType, GeneratorType
from typing import Any

from .objects import ATOMS, inside, levels

_CONTAINERS = (list, tuple, dict, set, frozenset, deque)
_QUEUES = ("queue", "_queue", "asyncio.queues", "multiprocessing.queues")
_ITERATORS = ("builtins", "itertools")


def fleeting(
    value: Any, can_be_written: Callable[[Any], bool], is_own: Callable[[type], bool]
) -> str | None:
    """What there is in the value, in words, or None. ``is_own``: whether the program defines the
    class."""

    def held(level: dict[int, Any]) -> list[Any]:
        return inside({i: v for i, v in level.items() if _holds(type(v))})

    def _holds(kind: type) -> bool:
        return issubclass(kind, _CONTAINERS) or is_own(kind)

    for level in levels([value], skip=lambda kind: kind in ATOMS or kind is type, held=held):
        for item in level.values():
            if what := _is_used_up(item, can_be_written):
                return what
    return None


def _is_used_up(value: Any, can_be_written: Callable[[Any], bool]) -> str | None:
    kind, module = type(value), type(value).__module__
    match value:
        case (
            GeneratorType(gi_frame=frame)
            | CoroutineType(cr_frame=frame)
            | AsyncGeneratorType(ag_frame=frame)
        ):
            return frame and f"a {kind.__name__.replace('_', ' ')}"
        case IOBase():
            return "an open file" if _has_more(value) else None
        case sqlite3.Connection():
            return "a database in memory" if _is_in_memory(value) else None
    if module in _QUEUES and hasattr(value, "get"):
        return "a queue"
    if module == "_csv" and isinstance(value, Iterator):  # the source is what it holds
        held = gc.get_referents(value)
        return "a csv.reader" if any(map(_has_more, held)) else None
    if module in _ITERATORS and _has_more(value) and not can_be_written(value):
        return f"an iterator ({kind.__name__})"
    return None


def _has_more(value: Any) -> bool:
    """Whether something can still be read from a file, or taken from an iterator."""
    if not isinstance(value, IOBase):
        return isinstance(value, Iterator) and getattr(value, "__length_hint__", lambda: 1)() > 0
    try:
        if value.closed or not value.readable() or value.fileno() == sys.__stdin__.fileno():
            return False
        return value.tell() < os.fstat(value.fileno()).st_size
    except (OSError, ValueError, AttributeError):
        # One in memory is data. Of a text file, Python does not tell the place in a loop over it.
        return hasattr(value, "buffer")


def _is_in_memory(database: sqlite3.Connection) -> bool:
    try:
        return not any(file for *_, file in database.execute("PRAGMA database_list"))
    except sqlite3.Error:  # closed, or of another thread
        return False
