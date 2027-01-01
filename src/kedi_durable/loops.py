"""What a loop goes over, as its header's record has it.

A later start runs the loop from its first iteration again, and replays what had ended. So it has to
meet the same items in the same order:

- **A set, or a view of a dict** (``stock.items()``) gives its items in an order that another process
  need not have. The record has them as a list, in the order that the loop takes them.
- **An iterator** (``enumerate(rows)``, ``zip(names, ages)``) is over once it was used. The record
  has how to make it again, over the same lists: what the body adds to one is met by the loop too.

Of anything else the record has the value itself.
"""

from __future__ import annotations

from collections.abc import Callable, ItemsView, Iterator, KeysView, Set, ValuesView
from dataclasses import dataclass
from typing import Any

_ITERATORS = (enumerate, filter, map, reversed, zip)


@dataclass(eq=False)
class Again:
    """Makes an iterator: that of ``make(*args)``, at the place that ``state`` tells."""

    make: Callable[..., Any]
    args: tuple[Any, ...]
    state: Any

    def __iter__(self) -> Iterator[Any]:
        made = self.make(*(iter(arg) if isinstance(arg, Again) else arg for arg in self.args))
        if self.state is not None:
            made.__setstate__(self.state)
        return made


def items_of(frames: tuple[Any, ...], value: Any) -> Any:
    """The value of a line that gives a loop its items, for the record and for the loop. (That of
    another line is what it is.)"""
    if [frame.kind for frame in frames[-2:]] != ["loop", "python_inline"]:
        return value
    if isinstance(value, (Set, KeysView, ValuesView, ItemsView)):
        return list(value)
    return _again(value)


def _again(value: Any) -> Any:
    kind = type(value)
    if kind not in _ITERATORS and not (
        isinstance(value, Iterator)
        and kind.__module__ == "builtins"
        and hasattr(value, "__reduce__")
    ):
        return value
    try:
        make, args, *state = value.__reduce__()
    except TypeError:
        return value  # a generator: pickle cannot write it, and the record says so
    return Again(make, tuple(map(_again, args)), state[0] if state else None)
