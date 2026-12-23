"""What a Python line of the program does to the program's bindings, and how its record does it
again on a resume, without running the line.

A binding can hold an answer (``[w: Weather] << ...``): what counts is the answer, once it has
come, and not the promise the program was given for it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, cast

from kedi.promise import KediPromise, force

from . import codec
from .engine import Divergence, DurableRun
from .writes import Target

_inner: ContextVar[dict[int, tuple[Any, str]] | None] = ContextVar(
    "kedi_durable_inner_changes", default=None
)
"""Objects that lines inside a running line changed in place, with the fingerprint of the state they
changed them from. The outer line records the bindings that hold them: when it replays, the lines
inside it do not run."""


def settle_inputs(python: Any) -> None:
    """Wait for the pending answers the code names before it starts. A crash while Python only
    waits then leaves no started marker, and a resume does not warn about, or ask before, running
    it. A failed answer is left for the code: it raises only if the code reads it. A run that
    stopped (a divergence) stops here too."""
    bindings = python.bindings()
    _wait(bindings[name] for name in python.names() & bindings.keys())


def _wait(values: Iterator[Any]) -> None:
    for value in values:
        if isinstance(value, KediPromise):
            try:
                force(value)
            except Exception:  # noqa: BLE001, S110 - the code meets it again if it reads it
                pass


class Watch:
    """The bindings one Python line can change, as they were before it ran."""

    def __init__(self, python: Any) -> None:
        self._python = python
        self._runtime = python.runtime
        self._before: dict[str, Any] = python.bindings()
        self._named = {
            name: codec.settled(self._before[name]) for name in python.names() & self._before.keys()
        }
        self._found = {
            name: codec.snapshot(value, self._runtime) for name, value in self._named.items()
        }
        self._left: dict[int, Any] = {}
        self._inner: dict[int, tuple[Any, str]] = {}

    def found(self) -> dict[Target, tuple[Any, Any]]:
        """The objects the line names, each with its mark, as they were."""
        return {
            ("object", id(value)): (value, self._found[name])
            for name, value in self._named.items()
            if self._found[name] is not codec.SKIP
        }

    def left(self) -> dict[Target, Any]:
        """The line is over: the marks of the objects it names, as it left them."""
        for name, value in self._named.items():
            if self._found[name] is not codec.SKIP and id(value) not in self._left:
                self._left[id(value)] = codec.snapshot(value, self._runtime)
        return {("object", ident): snap for ident, snap in self._left.items()}

    @contextmanager
    def running(self) -> Iterator[None]:
        token = _inner.set(self._inner)
        try:
            yield
        finally:
            _inner.reset(token)

    def record(self, result: Any) -> dict[str, Any]:
        """What the line did to the bindings, and what it returned.

        - ``rebound``: bindings it assigned a new object, and ``rebound_from`` the fingerprint of
          what each held before, where that can be told.
        - ``shared``: bindings it assigned an object another binding already held (``b = a``),
          by that binding's name, so they stay one object on replay.
        - ``changed``: bindings it changed in place, with their new contents, and
          ``changed_from`` the fingerprint of the state each was changed from. What lines inside
          it (Python in a procedure it called) changed in place is there too.
        - ``result`` or ``result_alias``: the value, or the binding that holds it.
        """
        raw = self._python.bindings()
        after = {name: codec.settled(value) for name, value in raw.items()}
        rebound = {
            name: after[name]
            for name, value in raw.items()
            if name not in self._before or self._before[name] is not value
        }
        rebound_from: dict[str, str] = {}
        for name in rebound.keys() & self._before.keys():
            # A value the code changed in place before assigning over it is told by its snapshot;
            # one it never named can only be told when it cannot change (it holds what it held).
            snap = self._found.get(name)
            before = codec.settled(self._before[name])
            if isinstance(snap, bytes):
                rebound_from[name] = codec.fingerprint(snap)
            elif isinstance(before, codec.IMMUTABLE):
                rebound_from[name] = cast("str", codec.state(before, self._runtime))
        changed: dict[str, Any] = {}
        changed_from: dict[str, str] = {}
        for name, value in self._named.items():
            snap = self._found[name]
            if name not in after or name in rebound or not isinstance(snap, bytes):
                continue
            if self._left[id(value)] != snap:
                changed[name] = value
                changed_from[name] = codec.fingerprint(snap)
        for name, value in after.items():
            held = self._inner.get(id(value))
            if held is not None and name not in rebound and name not in changed:
                changed[name] = value
                changed_from[name] = held[1]

        def holder(value: Any) -> str | None:
            if isinstance(value, codec.IMMUTABLE):
                return None
            return next(
                (name for name, held in after.items() if held is value and name not in rebound),
                None,
            )

        shared = {name: held for name, value in rebound.items() if (held := holder(value))}
        result_alias = holder(result)
        _report(changed, changed_from)
        return {
            "rebound": {name: value for name, value in rebound.items() if name not in shared},
            "rebound_from": rebound_from,
            "shared": shared,
            "changed": changed,
            "changed_from": changed_from,
            "result": None if result_alias is not None else result,
            "result_alias": result_alias,
        }


def _report(changed: dict[str, Any], changed_from: dict[str, str]) -> None:
    outer = _inner.get()
    if outer is not None:
        for name, value in changed.items():
            outer.setdefault(id(value), (value, changed_from[name]))


class Replay:
    """A line's record, done to the program's bindings again. What the code changed in place is
    changed in place, so whatever else holds the object (an outer list holding a loop's value)
    sees it, as it did the first time."""

    def __init__(self, python: Any, record: dict[str, Any]) -> None:
        self._python = python
        self._runtime = python.runtime
        self._record = record
        raw = python.bindings()
        changes = record["changed_from"].keys() | record["rebound_from"].keys()
        _wait(raw[name] for name in changes & raw.keys())  # answers that had come by then
        self._current = {name: codec.settled(value) for name, value in raw.items()}

    def found(self) -> dict[Target, tuple[Any, Any]]:
        return {
            ("object", id(value)): (value, codec.mark(value, self._runtime))
            for value in self._changing()
        }

    def left(self) -> dict[Target, Any]:
        return {
            ("object", id(value)): codec.mark(value, self._runtime) for value in self._changing()
        }

    def _changing(self) -> list[Any]:
        return [self._current[n] for n in self._record["changed"] if n in self._current]

    def check(self, run: DurableRun, label: str) -> None:
        """Before a write, its value must be in the state the write found it in."""
        for did, start in (("changed", "changed_from"), ("assigned", "rebound_from")):
            for name, expected in self._record[start].items():
                held = name in self._current
                if not held or codec.state(self._current[name], self._runtime) != expected:
                    raise run.stop(
                        Divergence(
                            f"{label} {did} {name!r}, and on resume {name!r} is not in the state "
                            f"it {did} it from: units that write one value replayed in another "
                            "order than they ran, or the value comes from something that is not "
                            "recorded (the prelude) and differs now. The run stops rather than "
                            "lose a write."
                        )
                    )

    def apply(self) -> Any:
        """Make the writes; the line's result."""
        record = self._record
        replaced = {
            name: value
            for name, value in record["changed"].items()
            if not change_in_place(self._current.get(name), value)
        }
        _report(
            {name: self._current[name] for name in record["changed"] if name not in replaced},
            record["changed_from"],
        )
        self._python.rebind(record["rebound"], replaced)
        if record["shared"] or record["result_alias"] is not None:
            current = {n: codec.settled(value) for n, value in self._python.bindings().items()}
            self._python.rebind({n: current[held] for n, held in record["shared"].items()}, {})
            if record["result_alias"] is not None:
                return current[record["result_alias"]]
        return record["result"]


def change_in_place(target: Any, value: Any) -> bool:
    """Give ``target`` the contents of ``value``, keeping its identity. False if it cannot."""
    if target is None or type(target) is not type(value):
        return False
    if isinstance(target, (list, bytearray)):
        target[:] = value
        return True
    if isinstance(target, (dict, set)):
        target.clear()
        target.update(value)
        return True
    try:
        state = vars(target)
    except TypeError:
        return False
    state.clear()
    state.update(vars(value))
    for name in ("__pydantic_fields_set__", "__pydantic_extra__", "__pydantic_private__"):
        if hasattr(value, name):
            object.__setattr__(target, name, getattr(value, name))
    return True
