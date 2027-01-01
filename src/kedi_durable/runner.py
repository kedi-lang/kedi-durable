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
from typing import Any, Literal, cast

from ._version import __version__
from .chance import Chance
from .engine import DivergenceMode, DurableRun, InterruptedTools, UnitCounts
from .errors import DurableError, RequestFailed
from .first import First
from .inventories import Inventories, run_directory
from .naming import digest_of
from .own_files import told
from .program import program_files
from .seam import activate, attach, deactivate, detach, install
from .sites import Versions, kedi_files
from .start_writes import refused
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
class Begun:
    """What a start found in the journal."""

    status: Literal["new", "goes on", "finished"]
    journal: Path
    steps: int  # that had ended by then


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
    from kedi.artifacts.policy import parse_duration

    return repr(parse_duration(expiry, field_name="artifact_expiry"))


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
    before: RunInfo,
    ran: dict[str, str],
    files: dict[str, str],
    identity: dict[str, Any],
    divergence: DivergenceMode,
) -> None:
    """A run's records answer the run it started as. A lenient resume reads them with other
    package versions, and goes on with a program that was edited (``ran``: its files as they were).
    The result of a run that has finished is read by any version."""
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
    if before.status == "finished" and ran == files:
        return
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
    edited = sorted(name for name in ran.keys() | files.keys() if ran.get(name) != files.get(name))
    if edited and divergence == "strict":
        raise ProgramChanged(
            f"{', '.join(edited)} changed since run {before.run_id!r} last ran. Resume it with "
            "the program as it was, or pass --lenient (divergence='lenient') to go on with this "
            "one: what comes before the first statement that changed stays done, and Kedi asks "
            "before it runs a finished step again."
        )


def _open(
    store: Journal,
    run_id: str,
    path: Path,
    files: dict[str, str],
    identity: dict[str, Any],
    interrupted_tools: InterruptedTools | None,
    divergence: DivergenceMode,
    go_back: bool,
    lifetime: str | None,
    confirm: Callable[[str], bool] | None,
) -> tuple[DurableRun | None, RunInfo | None]:
    """Claim the run in the journal, with what it recorded (None: it has finished); and the run as
    it was before. A start that does not run the program changes nothing there."""
    policy = interrupted_tools or "rerun"
    before = store.take(run_id)
    programs, finished = {1: files}, False
    if before is not None:
        try:
            programs = {n: json.loads(text) for n, text in store.programs(run_id).items()}
            finished = before.status == "finished"
            last = before.version if finished else store.last_version(run_id)
            ran = files if last is None else programs[last]
            _check_resume(before, ran, files, identity, divergence)
            finished = finished and ran == files
        except DurableError:
            store.leave(run_id)
            raise
        if finished:
            store.leave(run_id)
            return None, before
    now = json.dumps(files, ensure_ascii=False)
    _, recorded = store.claim_run(
        run_id,
        program=str(path),
        files=now,
        identity=json.dumps(identity, sort_keys=True),
        policy=policy,
        artifact_lifetime=lifetime,
    )
    version = next((n for n, was in programs.items() if was == files), max(programs) + 1)
    if version not in programs:
        store.add_program(run_id, version, now).result()
    programs[version] = files
    if before is not None:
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
        versions=Versions(
            path.parent, {n: kedi_files(was) for n, was in programs.items()}, version
        ),
        first=First(
            path.parent,
            programs,
            version,
            store.made(run_id),
            lenient=divergence == "lenient",
        ),
        chance=Chance(programs[version].values()),
        interrupted_tools=policy,
        divergence=divergence,
        go_back=go_back,
        confirm=confirm,
        artifacts=Inventories(
            run_directory(store.path, run_id),
            store.inventories(run_id),
            "default" if lifetime is None else "keep" if lifetime == "keep" else float(lifetime),
        ),
    )
    return durable, before


def _recorded(store: Journal, durable: DurableRun, program: Callable[[], str]) -> str | None:
    """Run the program while Kedi hands its units to ``durable``, and record how it ended. None: it
    did not, and starts over from an earlier point."""
    activate(durable)
    attach()
    status, result, error = "failed", None, None
    files = durable.first.python if durable.first else set()
    try:
        with refused(files, durable.refuses), told(files, durable.imported):
            result = program()
        durable.ended()
        status = "finished"
        return result
    except Exception as raised:
        if durable.goes_back():
            status = "running"
            return None
        stop = durable.stopped
        exc = (stop.error if isinstance(stop, RequestFailed) else None) or raised
        error = f"{type(exc).__name__}: {exc}"
        raise exc
    except BaseException as exc:  # Ctrl-C, SystemExit: the run can resume
        status, error = "interrupted", type(exc).__name__
        raise
    finally:
        detach()
        deactivate(durable)
        if status != "running":
            store.release_run(
                durable.run_id,
                status=status,
                result=result,
                error=error,
                version=durable.versions.now,
            )


def _begun(store: Journal, durable: DurableRun | None, before: RunInfo | None) -> Begun:
    if durable is None:
        return Begun("finished", store.path, 0)
    ended = sum(unit.status == "done" for unit in durable.recorded.values())
    return Begun("new" if before is None else "goes on", store.path, ended)


def run(
    source: str | os.PathLike[str],
    *,
    run_id: str,
    journal: Journal | str | os.PathLike[str] | None = None,
    interrupted_tools: InterruptedTools | None = None,
    divergence: DivergenceMode = "strict",
    go_back: bool = False,
    adapter: str = "pydantic",
    model: str | None = None,
    mode: str = "direct",
    args: Mapping[str, Any] | None = None,
    forms: Mapping[str, Any] | None = None,
    confirm: Callable[[str], bool] | None = None,
    keep_artifacts: bool = False,
    artifact_expiry: str | float | None = None,
    started: Callable[[Begun], None] | None = None,
) -> Outcome:
    """Run ``source`` under ``run_id``, resuming it if the journal already has that run. One that
    has finished does not run again: its result is in the journal.

    ``interrupted_tools`` defaults to the policy the run recorded when it started (``rerun`` for a
    new run); passing it on a resume replaces the recorded policy.

    How long artifacts live (see the README's "Artifact lifetime"): by default only a ``ttl`` or
    ``idle_ttl`` the program sets ends one. ``keep_artifacts`` keeps every artifact for the whole
    run; ``artifact_expiry`` (``"24h"``, or seconds) ends each that long after it was made,
    whatever the program set. Like ``interrupted_tools``, the run records the setting, and one
    passed on a resume replaces it.

    ``divergence="lenient"`` goes on with a program that was edited, and with other versions of the
    packages. Finished steps that come after a change run again, once ``confirm`` (or whoever sits at
    the terminal) says yes to the question that names them. ``go_back`` says so beforehand.

    ``forms`` are the forms the program's groups run in (``kedi --forms``). ``started`` is called
    once, before the program runs, with what the journal has of the run.
    """
    if interrupted_tools not in (None, "rerun", "ask"):
        raise ValueError("interrupted_tools must be 'rerun' or 'ask'")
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
        while True:
            durable, before = _open(
                store,
                run_id,
                path,
                files,
                identity,
                interrupted_tools,
                divergence,
                go_back,
                lifetime,
                confirm,
            )
            if started is not None:
                started(_begun(store, durable, before))
                started = None
            if durable is None:
                return Outcome(run_id, (before and before.result) or "", True, UnitCounts())
            result = _recorded(store, durable, program)
            if result is not None:
                return Outcome(run_id, result, before is not None, durable.counts)
    finally:
        if owned is not None:
            owned.close()
