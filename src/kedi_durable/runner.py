"""Run a Kedi program file durably.

``run(path, run_id=...)`` runs the program with Kedi's own CLI path (optimized prompts, profiles,
lazy adapters, telemetry) and records every model request, tool call and Python execution in the
journal. Running again with the same ``run_id`` resumes: recorded units are replayed without
running, and the program continues live from the first unit that has no record.

What finished does not run again. The exception is what rebuilds the program in memory: the
prelude, type expressions, defaults and directive values run on every attempt, so their effects
outside the program must be safe to repeat.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast

from ._version import __version__
from .engine import DivergenceMode, DurableError, DurableRun, InterruptedTools, UnitCounts
from .inventories import Inventories, run_directory
from .naming import digest_of, program_digest
from .seam import activate, attach, deactivate, detach, install
from .store import Journal, RunInfo

DEFAULT_JOURNAL = Path(".kedi") / "durable.sqlite"

_RECORDED_PACKAGES = ("kedi", "pydantic", "pydantic-ai-slim", "langchain-core", "claude-agent-sdk")
"""The packages whose objects a run's records hold: Kedi's (decisions, harness turns), Pydantic's
(typed values), each framework's messages (a program can select either in its source), and the
Claude Agent SDK's result of a turn."""


class ProgramChanged(DurableError):
    """The program file changed since the run started, and divergence is strict."""


class RunChanged(DurableError):
    """A resume asked for another adapter, model, mode or arguments than the run started with,
    or runs with other versions of the packages its records hold objects of."""


@dataclass(frozen=True)
class Outcome:
    run_id: str
    result: str
    resumed: bool
    counts: UnitCounts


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


def refuse_unsupported(path: Path, texts: list[str]) -> None:
    """Stop before the first request when the program uses something that is not durable yet."""
    for text in texts:
        for pattern, what in _NOT_DURABLE_SOURCE:
            match = pattern.search(text)
            if match:
                line = text.count("\n", 0, match.start()) + 1
                raise DurableError(
                    f"{path.name}:{line} uses {what}, which is not durable yet; "
                    "run the program without durability"
                )


def _release(store: Journal, before: RunInfo) -> None:
    """Leave the run as it was: a resume that stops before it runs changes nothing."""
    store.release_run(
        before.run_id, status=before.status, result=before.result, error=before.error
    ).result()


def artifact_lifetime(keep: bool, expiry: str | float | None) -> str | None:
    """The run's artifact setting as the journal holds it: ``"keep"``, seconds, or None (the
    durable default)."""
    if keep and expiry is not None:
        raise ValueError("pass keep_artifacts or artifact_expiry, not both")
    if keep:
        return "keep"
    if expiry is None:
        return None
    from kedi.artifacts.policy import ArtifactPolicyError, parse_duration

    try:
        seconds = parse_duration(expiry, field_name="artifact_expiry")
    except ArtifactPolicyError as error:
        raise ValueError(str(error)) from error
    if seconds is None or seconds <= 0:
        raise ValueError("artifact_expiry must be a positive duration, such as '24h'")
    return repr(float(seconds))


def refuse_generation(path: Path) -> None:
    """Stop before the first request when a `> auto:` procedure is not generated yet: Kedi
    generates it, and runs its generated tests, outside the run's records. A generated and
    validated procedure is ordinary Kedi code, read from the program's ``.cache.kedi``."""
    from kedi.codegen.manager import CodegenManager
    from kedi.lang.parser import parse_program

    program = parse_program(path.read_text(encoding="utf-8"), source_path=str(path))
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


def versions() -> dict[str, str]:
    """The versions of the installed packages a run's records hold objects of, and of this
    package's record shapes. Records pickled by one version may not load, or may load with
    another meaning, in another."""
    found: dict[str, str] = {}
    for name in _RECORDED_PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue  # a framework not installed: no program can use it
    found["kedi-durable"] = __version__
    return found


def program_files(path: Path) -> list[Path]:
    """The files whose text decides what a run does: the program, its `.val.kedi`, its
    ``.cache.kedi`` (the procedures ``> auto:`` generated, which a durable run requires before it
    starts) and optimized prompts, and every `.kedi` module it imports, directly or through
    another module, with its ``.cache.kedi``."""
    candidates = [
        path,
        path.with_suffix(".val.kedi"),
        path.with_suffix(".cache.kedi"),
        path.with_suffix(path.suffix + ".optimized.json"),
    ]
    modules = _imported_modules(path)
    caches = [module.with_suffix(".cache.kedi") for module in modules]
    return [p for p in [*candidates, *modules, *caches] if p.exists()]


def _imported_modules(path: Path) -> list[Path]:
    """The `.kedi` modules a program imports, found the way Kedi finds them. A module that
    cannot be found stops the run here: what it uses could not be checked."""
    from kedi.lang.parser import parse_program
    from kedi.packages.modules import resolve_module_path

    found: list[Path] = []
    seen = {path.resolve()}
    pending = [path]
    while pending:
        current = pending.pop()
        program = parse_program(current.read_text(encoding="utf-8"), source_path=str(current))
        for module_import in program.imports:
            try:
                module = resolve_module_path(module_import.module, source_path=current).resolve()
            except (FileNotFoundError, ValueError) as error:
                raise DurableError(
                    f"{current.name} imports {module_import.module!r}, which a durable run cannot "
                    f"find to check what it uses: {error}"
                ) from error
            if module not in seen:
                seen.add(module)
                found.append(module)
                pending.append(module)
    return found


def run(
    source: str | os.PathLike[str],
    *,
    run_id: str,
    journal: Journal | str | os.PathLike[str] | None = None,
    interrupted_tools: InterruptedTools | None = None,
    divergence: DivergenceMode = "strict",
    adapter: str = "pydantic",
    model: str | None = None,
    mode: str = "direct",
    args: Mapping[str, Any] | None = None,
    confirm: Callable[[str], bool] | None = None,
    keep_artifacts: bool = False,
    artifact_expiry: str | float | None = None,
) -> Outcome:
    """Run ``source`` under ``run_id``, resuming it if the journal already has that run.

    ``interrupted_tools`` defaults to the policy the run recorded when it started (``rerun`` for a
    new run); passing it on a resume replaces the recorded policy.

    How long artifacts live (see the README's "Artifact lifetime"): by default only a ``ttl`` or
    ``idle_ttl`` the program sets ends one. ``keep_artifacts`` keeps every artifact for the whole
    run; ``artifact_expiry`` (``"24h"``, or seconds) ends each that long after it was made,
    whatever the program set. Like ``interrupted_tools``, the run records the setting, and one
    passed on a resume replaces it.
    """
    if interrupted_tools not in (None, "rerun", "ask"):
        raise ValueError("interrupted_tools must be 'rerun' or 'ask'")
    if adapter not in ("pydantic", "langchain"):
        # A harness the program selects is durable turn by turn; as the run's default it is not.
        selected = adapter in ("codex", "claude", "acp", "a2a", "rpc")
        raise DurableError(
            f"the {adapter} adapter is not durable yet as a run's default adapter; use pydantic "
            "or langchain" + (f", and select {adapter} in the program with `> agent:`" * selected)
        )
    if divergence not in ("strict", "lenient"):
        raise ValueError("divergence must be 'strict' or 'lenient'")
    lifetime = artifact_lifetime(keep_artifacts, artifact_expiry)
    path = Path(source).resolve()
    owns_journal = not isinstance(journal, Journal)
    store = (
        journal
        if isinstance(journal, Journal)
        else Journal(journal or Path.cwd() / DEFAULT_JOURNAL)
    )
    try:
        return _run(
            store,
            path,
            run_id,
            interrupted_tools,
            divergence,
            adapter,
            model,
            mode,
            args,
            confirm,
            lifetime,
        )
    finally:
        if owns_journal:
            store.close()


def _run(
    store: Journal,
    path: Path,
    run_id: str,
    interrupted_tools: InterruptedTools | None,
    divergence: DivergenceMode,
    adapter: str,
    model: str | None,
    mode: str,
    args: Mapping[str, Any] | None,
    confirm: Callable[[str], bool] | None,
    lifetime: str | None,
) -> Outcome:
    files = program_files(path)
    for file in files:
        refuse_unsupported(file, [file.read_text(encoding="utf-8")])
        if file.suffix == ".kedi" and not file.name.endswith((".val.kedi", ".cache.kedi")):
            refuse_generation(file)
    texts = [p.read_text(encoding="utf-8") for p in files]
    digest = program_digest(*texts)
    settings = {
        "adapter": adapter,
        "model": model,
        "mode": mode,
        "args": digest_of(dict(args or {})),
    }
    packages = versions()
    before, recorded = store.claim_run(
        run_id,
        program=str(path),
        program_digest=digest,
        identity=json.dumps({**settings, "versions": packages}, sort_keys=True),
        policy=interrupted_tools or "rerun",
        artifact_lifetime=lifetime,
    )

    if before is not None:
        started_with = json.loads(before.identity)
        changed = [name for name in settings if started_with.get(name) != settings[name]]
        if changed:
            _release(store, before)
            what = ", ".join(
                f"{name} {started_with.get(name)!r} (now {settings[name]!r})" for name in changed
            )
            raise RunChanged(
                f"run {run_id!r} started with {what}. Its records answer that run only: resume "
                "it with the settings it started with, or start a new run id."
            )
        wrote = started_with.get("versions", {})
        moved = [name for name in packages if wrote.get(name) != packages[name]]
        if moved:
            what = ", ".join(
                f"{name} {wrote.get(name, 'unknown')} (now {packages[name]})" for name in moved
            )
            if divergence == "strict":
                _release(store, before)
                raise RunChanged(
                    f"run {run_id!r} started with {what}. Its records hold objects those "
                    "versions wrote: resume it with them, or pass divergence='lenient' to read "
                    "them with these."
                )
            print(
                f"kedi-durable: warning: run {run_id!r} started with {what}; reading its "
                "records with these",
                file=sys.stderr,
                flush=True,
            )
    if before is None:
        policy: InterruptedTools = interrupted_tools or "rerun"
    elif interrupted_tools is None:
        policy = before.policy  # type: ignore[assignment]
    else:
        policy = interrupted_tools
        if policy != before.policy:
            store.update_policy(run_id, policy=policy).result()
    if before is not None and before.program_digest != digest:
        if divergence == "strict":
            _release(store, before)
            raise ProgramChanged(
                f"{path.name} changed since run {run_id!r} started. Resume it with the program "
                "it started with, or pass divergence='lenient' to run changed parts live."
            )
        store.update_program(run_id, program_digest=digest).result()

    if before is not None:
        if lifetime is None:
            lifetime = before.artifact_lifetime
        elif lifetime != before.artifact_lifetime:
            store.update_artifact_lifetime(run_id, lifetime=lifetime).result()
    install()
    from kedi import app

    durable = DurableRun(
        store,
        run_id,
        recorded,
        lambda: "",  # sites come from the trace frames Kedi hands the hook
        interrupted_tools=policy,
        divergence=divergence,
        confirm=confirm,
        artifacts=Inventories(
            run_directory(store.path, run_id),
            store.inventories(run_id),
            "default" if lifetime is None else "keep" if lifetime == "keep" else float(lifetime),
        ),
    )
    activate(durable)
    attach()
    status, result, error = "failed", None, None
    try:
        from kedi.utils import AttrDict

        _, result = app.run_program_cli(
            str(path),
            adapter=adapter,
            model=model,
            mode=mode,  # type: ignore[arg-type]
            runtime_args=AttrDict(dict(args or {}), default=None),
        )
        durable.raise_write_failure()
        status = "finished"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    except BaseException as exc:  # Ctrl-C, SystemExit: the run can resume
        status, error = "interrupted", type(exc).__name__
        raise
    finally:
        detach()
        deactivate(durable)
        store.release_run(run_id, status=status, result=result, error=error).result()
    return Outcome(run_id, result or "", before is not None, durable.counts)
