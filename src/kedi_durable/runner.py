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
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast

from ._version import __version__
from .engine import DivergenceMode, DurableRun, InterruptedTools, UnitCounts
from .errors import DurableError
from .inventories import Inventories, run_directory
from .naming import digest_of
from .program import program_files
from .seam import activate, attach, deactivate, detach, install
from .store import Journal, RunInfo

DEFAULT_JOURNAL = Path(".kedi") / "durable.sqlite"

_RECORDED_PACKAGES = ("kedi", "pydantic", "pydantic-ai-slim", "langchain-core", "claude-agent-sdk")
"""The packages whose objects a run's records hold: Kedi's (decisions, harness turns), Pydantic's
(typed values), each framework's messages (a program can select either in its source), and the
Claude Agent SDK's result of a turn."""


class ProgramChanged(DurableError):
    """A file the program is made of changed since the run started, and divergence is strict."""


class RunChanged(DurableError):
    """A resume asked for another adapter, model, mode or arguments than the run started with,
    or runs with other versions of the packages its records hold objects of."""


@dataclass(frozen=True)
class Outcome:
    run_id: str
    result: str
    resumed: bool
    counts: UnitCounts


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


def _identity(
    adapter: str,
    model: str | None,
    mode: str,
    args: Mapping[str, Any] | None,
    forms: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """What a run starts with besides its program: a resume must have the same."""
    return {
        "adapter": adapter,
        "model": model,
        "mode": mode,
        "arguments": digest_of(dict(args or {})),
        "forms": digest_of({name: form.text for name, form in (forms or {}).items()}),
        "versions": versions(),
    }


def _check_resume(
    before: RunInfo, files: dict[str, str], identity: dict[str, Any], divergence: DivergenceMode
) -> None:
    """A run's records answer the run it started as. A lenient resume reads them with other
    package versions, and runs what changed in the program live."""
    wrote = json.loads(before.identity)
    changed = [
        f"other {name}"
        if name in ("arguments", "forms")
        else f"{name} {wrote.get(name)!r} (now {now!r})"
        for name, now in identity.items()
        if name != "versions" and wrote.get(name) != now
    ]
    if changed:
        raise RunChanged(
            f"run {before.run_id!r} started with {', '.join(changed)}. Its records answer that run "
            "only: resume it with the settings it started with, or start a new run id."
        )
    wrote_with = wrote.get("versions", {})
    moved = ", ".join(
        f"{name} {wrote_with.get(name, 'unknown')} (now {now})"
        for name, now in identity["versions"].items()
        if wrote_with.get(name) != now
    )
    if moved and divergence == "strict":
        raise RunChanged(
            f"run {before.run_id!r} started with {moved}. Its records hold objects those versions "
            "wrote: resume it with them, or pass --lenient (divergence='lenient') to read them with "
            "these."
        )
    if moved:
        print(
            f"kedi-durable: warning: run {before.run_id!r} started with {moved}; reading its "
            "records with these",
            file=sys.stderr,
            flush=True,
        )
    ran = json.loads(before.files)
    edited = sorted(name for name in ran.keys() | files.keys() if ran.get(name) != files.get(name))
    if edited and divergence == "strict":
        raise ProgramChanged(
            f"{', '.join(edited)} changed since run {before.run_id!r} started. Resume it with the "
            "program it started with, or pass --lenient (divergence='lenient') to run changed "
            "parts live."
        )


def _open(
    store: Journal,
    run_id: str,
    path: Path,
    files: dict[str, str],
    identity: dict[str, Any],
    interrupted_tools: InterruptedTools | None,
    divergence: DivergenceMode,
    lifetime: str | None,
    confirm: Callable[[str], bool] | None,
) -> tuple[DurableRun, bool]:
    """Claim the run in the journal, with what it recorded; and whether it is resumed."""
    policy = interrupted_tools or "rerun"
    before, recorded = store.claim_run(
        run_id,
        program=str(path),
        files=json.dumps(files, sort_keys=True),
        identity=json.dumps(identity, sort_keys=True),
        policy=policy,
        artifact_lifetime=lifetime,
    )
    if before is not None:
        try:
            _check_resume(before, files, identity, divergence)
        except DurableError:
            # A resume that stops before it runs changes nothing.
            store.release_run(
                run_id, status=before.status, result=before.result, error=before.error
            ).result()
            raise
        if json.loads(before.files) != files:
            store.update_files(run_id, files=json.dumps(files, sort_keys=True)).result()
        if interrupted_tools is None:
            policy = cast(InterruptedTools, before.policy)
        elif policy != before.policy:
            store.update_policy(run_id, policy=policy).result()
        if lifetime is None:
            lifetime = before.artifact_lifetime
        elif lifetime != before.artifact_lifetime:
            store.update_artifact_lifetime(run_id, lifetime=lifetime).result()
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
    return durable, before is not None


def _recorded(store: Journal, durable: DurableRun, program: Callable[[], str]) -> str:
    """Run the program while Kedi hands its units to ``durable``, and record how it ended."""
    activate(durable)
    attach()
    status, result, error = "failed", None, None
    try:
        result = program()
        durable.raise_write_failure()
        status = "finished"
        return result
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    except BaseException as exc:  # Ctrl-C, SystemExit: the run can resume
        status, error = "interrupted", type(exc).__name__
        raise
    finally:
        detach()
        deactivate(durable)
        store.release_run(durable.run_id, status=status, result=result, error=error).result()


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
    forms: Mapping[str, Any] | None = None,
    confirm: Callable[[str], bool] | None = None,
    keep_artifacts: bool = False,
    artifact_expiry: str | float | None = None,
    started: Callable[[bool], None] | None = None,
) -> Outcome:
    """Run ``source`` under ``run_id``, resuming it if the journal already has that run.

    ``interrupted_tools`` defaults to the policy the run recorded when it started (``rerun`` for a
    new run); passing it on a resume replaces the recorded policy.

    How long artifacts live (see the README's "Artifact lifetime"): by default only a ``ttl`` or
    ``idle_ttl`` the program sets ends one. ``keep_artifacts`` keeps every artifact for the whole
    run; ``artifact_expiry`` (``"24h"``, or seconds) ends each that long after it was made,
    whatever the program set. Like ``interrupted_tools``, the run records the setting, and one
    passed on a resume replaces it.

    ``forms`` are the forms the program's groups run in (``kedi --forms``). ``started`` is called
    once, just before the program runs, with whether the run is resumed.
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
    install()
    from kedi.app import run_program_cli
    from kedi.utils import AttrDict

    def program() -> str:
        _, result = run_program_cli(
            str(path),
            adapter=adapter,
            model=model,
            mode=cast(Any, mode),
            runtime_args=AttrDict(dict(args or {}), default=None),
            forms=forms,
        )
        return result

    files = program_files(path)
    identity = _identity(adapter, model, mode, args, forms)
    owned = None if isinstance(journal, Journal) else Journal(journal or DEFAULT_JOURNAL)
    store = owned or cast(Journal, journal)
    try:
        durable, resumed = _open(
            store,
            run_id,
            path,
            files,
            identity,
            interrupted_tools,
            divergence,
            lifetime,
            confirm,
        )
        if started is not None:
            started(resumed)
        result = _recorded(store, durable, program)
        return Outcome(run_id, result, resumed, durable.counts)
    finally:
        if owned is not None:
            owned.close()
