"""The program's own Python files, as the modules that they are.

What such a file defines is the program's, as what a prelude defines is: a list that a function of
it fills, a counter. Python runs the file once in a process, where it is imported first: by a
prelude, by another file, or by a line of the program that runs. A run is told of each as soon as
that is over (:func:`told`), before the code that imports it takes anything out of it.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator, Sequence, Set
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any

PYTHON = "py:"
"""Before the name of a Python module, where the names of Kedi modules are."""


class OwnModule:
    """A Python file of the program, as the owner of what its names stand for: that is what the
    runtime of a Kedi module is for the values of its prelude."""

    def __init__(self, module: ModuleType) -> None:
        self.module = module
        self.module_name = f"{PYTHON}{module.__name__}"
        self._prelude_env = vars(module)
        self._import_env: dict[str, Any] = {}
        self._module_runtimes: dict[str, Any] = {}


@contextmanager
def told(files: Set[str], tell: Callable[[ModuleType], None]) -> Iterator[None]:
    """``tell`` of each module that comes from one of these files: of those that are there already,
    and of the others once they were imported."""
    if not files:
        yield
        return
    for module in list(sys.modules.values()):
        if _is_from(getattr(module, "__spec__", None), files):
            tell(module)
    finder = _Finder(files, tell)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)


class _Finder:
    def __init__(self, files: Set[str], tell: Callable[[ModuleType], None]) -> None:
        self._files = files
        self._tell = tell

    def find_spec(
        self, name: str, path: Sequence[str] | None = None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        """What the other finders find, with a loader that tells when it is done."""
        others = (finder for finder in list(sys.meta_path) if finder is not self)
        found = (finder.find_spec(name, path, target) for finder in others)
        spec = next((spec for spec in found if spec is not None), None)
        if spec is not None and _is_from(spec, self._files):
            loader: Any = spec.loader
            runs = loader.exec_module

            def exec_module(module: ModuleType) -> None:
                runs(module)
                self._tell(module)

            loader.exec_module = exec_module
        return spec


def _is_from(spec: ModuleSpec | None, files: Set[str]) -> bool:
    """Whether the module comes from one of these files, which are given by their real paths."""
    if spec is None or not spec.has_location or spec.origin is None:
        return False
    name = os.path.basename(spec.origin)  # (most modules are not worth a look at the disk)
    return any(file.endswith(name) for file in files) and os.path.realpath(spec.origin) in files
