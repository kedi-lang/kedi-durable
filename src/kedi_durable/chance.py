"""What Python's module ``random`` draws next.

Its functions share one generator. The record of a step that runs code holds the state of that as the
step ended, if somebody drew from it since the record before. A later start goes on from the state in the last record that
it replays, so a program that set a seed draws the numbers that it would have drawn without the
crash. Libraries draw from it too, at any time (to wait a little before they try again), so a state
belongs to no step, and two steps that drew at the same time are no conflict.
"""

from __future__ import annotations

import pickle
import random
import re
import threading
from collections.abc import Iterable

_named = re.compile(r"\brandom\b").search


class Chance:
    """``texts``: the program's files. One that does not name the module has no use for this."""

    def __init__(self, texts: Iterable[str]) -> None:
        self._is_used = any(map(_named, texts))
        self._lock = threading.Lock()
        self._known = random.getstate() if self._is_used else None
        self._from = 0  # the record that the state is from

    def drawn(self) -> bytes | None:
        """The state for a record. None: it is that of the record before."""
        if not self._is_used:
            return None
        with self._lock:
            now = random.getstate()
            if now == self._known:
                return None
            self._known = now
            return pickle.dumps(now)

    def goes_on(self, record: int, state: bytes | None) -> None:
        """That record was replayed."""
        if state is None or not self._is_used:
            return
        with self._lock:
            if record > self._from:
                self._from, self._known = record, pickle.loads(state)
                random.setstate(self._known)
