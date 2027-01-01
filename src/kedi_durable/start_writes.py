"""What runs on every start may not write.

The preludes and the program's own Python files run again when a run goes on. A line of them that
opens a file for writing would empty what the run has put there since, or put the same there again,
and one that removes a file would take away the run's work. It is refused before it does that, at
the first start: in a line of the program it runs once.

Folders may be made, which does no harm twice, and a library may write what it wants: a log, a
cache, a database. So it counts who opens the file, past the modules that only do it for others.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator, Set
from contextlib import contextmanager
from types import FrameType
from typing import Any

_PRELUDE = "<kedi-python:prelude:"  # how Kedi calls the code of one
_FOR_OTHERS = frozenset(
    ["pathlib", "io", "_pyio", "codecs", "os", "shutil"]
    + ["gzip", "bz2", "lzma", "zipfile", "tarfile"]
)
_WRITES = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_DOES = {
    "open": "opens {} for writing",
    "os.remove": "removes {}",
    "os.rmdir": "removes the folder {}",
    "os.rename": "renames {}",
    "os.truncate": "cuts {}",
}

Refuse = Callable[[str, int, str], BaseException]
"""Makes the error for a file ("" for a prelude), a line in it, and what that does."""

_now: tuple[Set[str], Refuse] | None = None
_hooked = False


@contextmanager
def refused(files: Set[str], refuse: Refuse) -> Iterator[None]:
    """While preludes, or these Python files, run, they write nothing."""
    global _now, _hooked
    if not _hooked:
        sys.addaudithook(_audit)  # (it stays for good: Python takes none back)
        _hooked = True
    _now = files, refuse
    try:
        yield
    finally:
        _now = None


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if _now is None or event not in _DOES:
        return
    path = args[0]
    if isinstance(path, int) or (event == "open" and not (args[2] or 0) & _WRITES):
        return
    path = os.fsdecode(path)
    files, refuse = _now
    frame = _who(sys._getframe(1))
    if frame is None or path.startswith("/dev/") or not _runs_first(frame, files):
        return
    file = frame.f_code.co_filename
    does = _DOES[event].format(repr(path))
    raise refuse("" if file.startswith(_PRELUDE) else file, frame.f_lineno, does)


def _who(frame: FrameType | None) -> FrameType | None:
    """The code that asked for it."""
    while frame is not None:
        if str(frame.f_globals.get("__name__")).partition(".")[0] not in _FOR_OTHERS:
            break
        frame = frame.f_back
    return frame


def _runs_first(frame: FrameType | None, files: Set[str]) -> bool:
    """Whether this is the program's own code, called as a prelude or one of its files runs."""

    def is_own(code: FrameType) -> bool:
        file = code.f_code.co_filename
        return file.startswith(_PRELUDE) or os.path.realpath(file) in files

    if frame is None or not is_own(frame):
        return False
    while frame is not None:
        if frame.f_code.co_name == "<module>" and is_own(frame):
            return True
        frame = frame.f_back
    return False
