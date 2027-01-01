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
import importlib.util
import os
import textwrap
import warnings
from collections.abc import Iterable, Iterator
from contextlib import suppress
from dataclasses import fields, is_dataclass
from importlib.machinery import ModuleSpec, PathFinder
from importlib.util import decode_source
from itertools import accumulate
from pathlib import Path
from typing import Any, cast

from .errors import DurableError
from .objects import is_installed


def program_files(path: Path) -> dict[str, str]:
    """Each file the program is made of, by its path from the program's folder, with its text; the
    program is the first. A run stops here when a Kedi file uses something that is not durable
    yet."""
    programs = _programs(path)
    kedi = _beside(path, programs)
    for file, program in programs.items():
        _refuse_generation(file, program)
    parsed = {**programs, **_generated(programs)}
    for file, program in parsed.items():
        refuse_unsupported(file, program)
    code = [text for program in parsed.values() for text in _code(program)]
    files = [*kedi, *_python_files(code, path.parent)]
    return {os.path.relpath(file, path.parent): _text(file) for file in files}


def _text(file: Path) -> str:
    """What the file says, as Kedi and Python read it."""
    raw = file.read_bytes()
    try:
        return decode_source(raw) if file.suffix == ".py" else file.read_text(encoding="utf-8")
    except (SyntaxError, UnicodeDecodeError):
        return raw.decode("latin-1")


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


def _generated(programs: Iterable[Path]) -> dict[Path, Any]:
    """What ``> auto:`` made for them, parsed."""
    from kedi.lang.parser import parse_program

    files = [program.with_suffix(".cache.kedi") for program in programs]
    return {
        file: parse_program(file.read_text(encoding="utf-8"), source_path=str(file))
        for file in files
        if file.exists()
    }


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

_OFF = "disabled"
_SETTINGS = {"early_fields": "`early_fields: enabled`", "realtime": "`realtime: enabled`"}


def refuse_unsupported(path: Path, program: Any) -> None:
    """Stop before the first request when the program uses something that is not durable yet. That
    is told from the parsed program: a prompt, a comment or a string can name anything."""
    found = [
        (node.loc.start_line, what) for node in _nodes(program) if (what := _not_durable(node))
    ]
    if found:
        line, what = min(found)
        raise DurableError(
            f"{path.name}:{line} uses {what}, which is not durable yet; run the program without "
            "durability"
        )


def _not_durable(node: Any) -> str | None:
    from kedi.lang import ast as kedi

    match node:
        case kedi.SessionStmt():
            return "a `> session`"
        case kedi.TaskStmt() | kedi.TaskGroupStmt():
            return "a `> task`"
        case kedi.ProfileSubagentEntry():
            return "a `> subagent:`"
        case kedi.CodeModeDirectiveStmt(enabled=True) | kedi.ProfileCodeModeEntry(enabled=True):
            return "code mode (`> codemode:`), whose cells keep variables a resume cannot restore"
        case kedi.SettingsField(name=name, plain_value="enabled") if name in _SETTINGS:
            return _SETTINGS[name]
        case kedi.SettingsField(name="compaction_mode", plain_value=mode) if mode != _OFF:
            # A computed one too: native is the only other public mode.
            return "native compaction (`compaction_mode:`), whose provider requests no record holds"
        case kedi.OutputSegment(tools=[_, *_]) | kedi.RawInvokeStmt(tools=[_, *_]):
            return "a tool capture (`[x @tool]`)"
        case kedi.OutputSegment() | kedi.RawInvokeStmt() if "Audio" in _type_names(node.type_expr):
            return "an `Audio` output"
    types = (getattr(node, name, None) for name in ("type_expr", "return_type_expr"))
    if any("Stream" in _type_names(expr) for expr in types):
        return "a streamed output (`Stream[...]`)"
    return None


def _type_names(expr: Any) -> set[str]:
    """The names in a type: those of Kedi's own syntax, and of a Python one in backticks."""
    names = set()
    for node in _nodes(expr):
        names.add(getattr(node, "name", ""))
        code = getattr(node, "code", None)
        if code:
            with suppress(SyntaxError):
                tree = ast.parse(code, mode="eval")
                names |= {found.id for found in ast.walk(tree) if isinstance(found, ast.Name)}
    return names


def _nodes(tree: Any) -> Iterator[Any]:
    """The parts of a parsed program, each once, from its top down."""
    seen: set[int] = set()
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, (list, tuple)):
            pending += reversed(node)
        elif isinstance(node, dict):
            pending += reversed(node.values())
        elif is_dataclass(node) and id(node) not in seen:
            seen.add(id(node))
            yield node
            pending += [getattr(node, field.name) for field in reversed(fields(node))]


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


def _code(program: Any) -> Iterator[str]:
    """The Python in a parsed program: its prelude, blocks and lines, wherever they stand."""
    for node in _nodes(program):
        for name in ("prelude", "code"):
            if isinstance(code := getattr(node, name, None), str):
                yield code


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
    return None if spec is None or is_installed(spec.origin) else spec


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
