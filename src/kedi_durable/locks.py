"""Who goes on with a run: the process that holds a lock on the run's file. The system takes the
lock back when that process ends, in whatever way. (Its number can be another one's by then, and a
machine can have another name: a container that was made again, a laptop on another network.)
Windows has no such lock here: nothing keeps two processes from one run there."""

from __future__ import annotations

import os
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

_held: set[int] = set()


def take(path: Path) -> int | None:
    """Lock the file, for as long as this process lives. None: it is locked already."""
    if fcntl is None:
        return os.open(os.devnull, os.O_RDONLY)
    while True:
        lock = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(lock)
            return None
        if os.fstat(lock).st_nlink:
            _held.add(lock)
            return lock
        os.close(lock)  # the one before removed the file while this one opened it


def give_back(path: Path, lock: int) -> None:
    path.unlink(missing_ok=True)
    _held.discard(lock)
    os.close(lock)


def _forget() -> None:
    """A forked process does not go on with the run, and must not keep it when this one dies."""
    for lock in _held:
        os.close(lock)
    _held.clear()


if fcntl is not None:
    os.register_at_fork(after_in_child=_forget)
