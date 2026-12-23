"""What a program is made of: the files whose text decides what a run does. An edit to one of them
between two attempts of a run is a change of the program.

- the program, its ``.val.kedi``, its ``.cache.kedi`` (the procedures ``> auto:`` generated) and its
  optimized prompts;
- every `.kedi` module it imports, directly or through another module, with its ``.cache.kedi``;
- every Python module its code imports, directly or through another, that is not an installed
  package: a file beside the program, on ``PYTHONPATH``, or of an editable install.

What a run cannot record yet is refused here, before its first request.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import re
import site
import sysconfig
import textwrap
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import fields, is_dataclass
from importlib.machinery import ModuleSpec, PathFinder
from itertools import accumulate
from pathlib import Path
from typing import Any, cast

from .errors import DurableError


def program_files(path: Path) -> dict[str, str]:
    """Each file the program is made of, by its path from the program's folder, with the digest of
    what it holds. A run stops here when a Kedi file uses something that is not durable yet."""
    programs = _programs(path)
    kedi = _beside(path, programs)
    for file in kedi:
        refuse_unsupported(file, file.read_text(encoding="utf-8"))
    for file, program in programs.items():
        _refuse_generation(file, program)
    code = [text for program in programs.values() for text in _code(program)]
    return {
        os.path.relpath(file, path.parent): hashlib.sha256(file.read_bytes()).hexdigest()[:24]
        for file in [*kedi, *_python_files(code, path.parent)]
    }


# Kedi files --------------------------------------------------------------------------------------


def _programs(path: Path) -> dict[Path, Any]:
    """The program and the `.kedi` modules it imports, parsed, found the way Kedi finds them. A
    module that cannot be found stops the run here: what it uses could not be checked."""
    from kedi.lang.parser import parse_program
    from kedi.packages.modules import resolve_module_path

    found: dict[Path, Any] = {}
    pending = [path]
    while pending:
        current = pending.pop()
        if current in found:
            continue
        text = current.read_text(encoding="utf-8")
        program = found[current] = parse_program(text, source_path=str(current))
        for module_import in program.imports:
            try:
                module = resolve_module_path(module_import.module, source_path=current)
            except (FileNotFoundError, ValueError) as error:
                raise DurableError(
                    f"{current.name} imports {module_import.module!r}, which a durable run cannot "
                    f"find to check what it uses: {error}"
                ) from error
            pending.append(module.resolve())
    return found


def _beside(path: Path, programs: Iterable[Path]) -> list[Path]:
    """The Kedi files: ``programs``, and what Kedi keeps beside each."""
    files = [
        *programs,
        path.with_suffix(".val.kedi"),
        path.with_suffix(path.suffix + ".optimized.json"),
        *(program.with_suffix(".cache.kedi") for program in programs),
    ]
    return [file for file in files if file.exists()]


# What is not durable yet -------------------------------------------------------------------------

_NOT_DURABLE_SOURCE = (
    (re.compile(r"^[ \t]*> session\b", re.MULTILINE), "a `> session`"),
    (re.compile(r"\bStream\["), "a streamed output (`Stream[...]`)"),
    (re.compile(r"^[ \t]*early_fields:[ \t]*enabled\b", re.MULTILINE), "`early_fields: enabled`"),
    (re.compile(r"^[ \t]*realtime:[ \t]*enabled\b", re.MULTILINE), "`realtime: enabled`"),
    (re.compile(r"^[ \t]*> subagent:", re.MULTILINE), "a `> subagent:`"),
    (re.compile(r"^[ \t]*> task\b", re.MULTILINE), "a `> task`"),
    (re.compile(r"\[[A-Za-z_]\w*[ \t]+@[A-Za-z_]"), "a tool capture (`[x @tool]`)"),
    (re.compile(r":[ \t]*Audio[ \t]*\]"), "an `Audio` output"),
    (
        re.compile(r"^[ \t]*> codemode:(?![ \t]*disabled[ \t]*$)", re.MULTILINE),
        "code mode (`> codemode:`), whose cells keep variables a resume cannot restore",
    ),
    (
        # Any value but `disabled`, a computed one too: native is the only other public mode.
        re.compile(r"^[ \t]*compaction_mode:(?![ \t]*disabled[ \t]*$)", re.MULTILINE),
        "native compaction (`compaction_mode:`), whose provider requests no record holds",
    ),
)


def refuse_unsupported(path: Path, text: str) -> None:
    """Stop before the first request when the program uses something that is not durable yet."""
    for pattern, what in _NOT_DURABLE_SOURCE:
        match = pattern.search(text)
        if match:
            line = text.count("\n", 0, match.start()) + 1
            raise DurableError(
                f"{path.name}:{line} uses {what}, which is not durable yet; "
                "run the program without durability"
            )


def _refuse_generation(path: Path, program: Any) -> None:
    """Stop before the first request when a `> auto:` procedure is not generated yet: Kedi
    generates it, and runs its generated tests, outside the run's records. A generated and
    validated procedure is ordinary Kedi code, read from the program's ``.cache.kedi``."""
    from kedi.codegen.manager import CodegenManager

    cache = CodegenManager(cast(Any, None))  # reads the cache only; no agent asked
    for procedure in program.procedures:
        if (procedure.auto_spec or procedure.ai_prompt) and not cache.is_cached(
            path, procedure.name
        ):
            raise DurableError(
                f"{path.name}: the `> auto:` procedure {procedure.name} is not generated yet, "
                "and a durable run cannot record its generation; run the program once without "
                "durability to generate it, then run it durably"
            )


# Python modules ----------------------------------------------------------------------------------

_KEDI = frozenset({"kedi", "kedi_durable"})
"""A run records their versions (``runner.versions``), also when they run from a checkout."""

_INSTALLED = tuple(
    Path(folder).resolve()
    for folder in {
        *(sysconfig.get_path(name) for name in ("stdlib", "platstdlib", "purelib", "platlib")),
        *site.getsitepackages(),
        site.getusersitepackages(),
    }
)
"""Where the interpreter keeps its own modules and the installed packages."""


def _code(node: Any) -> Iterator[str]:
    """The Python in a parsed program: its prelude, blocks and lines, wherever they stand."""
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _code(item)
    elif isinstance(node, dict):
        yield from _code(list(node.values()))
    elif is_dataclass(node):
        for field in fields(node):
            value = getattr(node, field.name)
            if isinstance(value, str) and field.name in ("prelude", "code"):
                yield value
            else:
                yield from _code(value)


def _python_files(code: Iterable[str], folder: Path) -> list[Path]:
    """The files of the Python modules ``code`` imports, and of those they import. Nothing is
    imported here: each name is looked up, and the text of its file read for more."""
    specs: dict[str, ModuleSpec | None] = {}
    files: dict[str, Path] = {}
    pending = [name for text in code for name in _imported(textwrap.dedent(text), "")]
    while pending:
        for name in accumulate(pending.pop().split("."), "{}.{}".format):
            if name not in specs:
                specs[name] = _found(name, specs, folder)
            spec = specs[name]
            if spec is None:
                break  # installed, or no module: a name some module holds
            if name in files or spec.origin is None or not spec.origin.endswith(".py"):
                continue
            files[name] = Path(spec.origin).resolve()
            package = name if spec.submodule_search_locations else name.rpartition(".")[0]
            pending += _imported(files[name].read_bytes(), package)
    return sorted(set(files.values()))


def _found(name: str, specs: dict[str, ModuleSpec | None], folder: Path) -> ModuleSpec | None:
    """The module ``name``, unless it is installed. ``specs`` has its package."""
    package = specs.get(name.rpartition(".")[0])
    if package is not None:
        spec = PathFinder.find_spec(name, package.submodule_search_locations or [])
    elif name in _KEDI:
        return None
    else:
        try:
            spec = importlib.util.find_spec(name)
        except ValueError:  # loaded with no spec, as ``__main__`` is
            spec = None
        # A prelude can put its own folder on the path, which it is not on yet.
        spec = spec or PathFinder.find_spec(name, [str(folder)])
    if spec is None or spec.origin in ("built-in", "frozen"):
        return None
    installed = spec.origin is not None and any(
        Path(spec.origin).resolve().is_relative_to(root) for root in _INSTALLED
    )
    return None if installed else spec


def _imported(code: str | bytes, package: str) -> Iterator[str]:
    """The dotted names ``code``, a module of ``package``, imports: modules, and what it takes out
    of them, which can be modules too."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return  # reported where the code is compiled
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            try:
                module = importlib.util.resolve_name(module, package)
            except ImportError:
                continue  # no package to be relative to
            yield from (f"{module}.{alias.name}" for alias in node.names)
