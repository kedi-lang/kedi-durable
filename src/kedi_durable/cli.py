"""Kedi's command line for durable runs: ``kedi PROGRAM --durable`` and ``kedi durable``.

Kedi declares the options and hands over here. Standard output carries the program's result, or
what was asked of the journal; everything else goes to standard error.
"""

from __future__ import annotations

import json
import secrets
import shlex
import shutil
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import click

from .errors import DurableError
from .inventories import run_directory
from .runner import DEFAULT_JOURNAL, Begun, run
from .store import Journal, JournalError, RunInfo


def run_cli(
    source: str,
    *,
    typed: Sequence[str],
    run_id: str | None,
    lenient: bool = False,
    quiet: bool = False,
    **options: Any,
) -> str:
    """Run or continue ``source``; its result. ``typed`` is what follows ``kedi`` in the command,
    ``options`` are :func:`kedi_durable.run`'s."""
    name = run_id or _new_run_id(source)
    again = shlex.join(["kedi", *_to_continue(typed, None if run_id else name)])
    running = finished = False

    def started(begun: Begun) -> None:
        nonlocal running
        if not quiet:
            click.echo(_says(name, begun), err=True)
        if begun.status == "finished":
            return
        running = True
        if run_id is None:
            click.echo(f"If it stops, continue it with:\n  {again}", err=True)
        # Once Kedi has said what went wrong.
        click.get_current_context().call_on_close(
            lambda: finished or click.echo(f"Continue the run with:\n  {again}", err=True)
        )

    try:
        outcome = run(
            source,
            run_id=name,
            divergence="lenient" if lenient else "strict",
            started=started,
            **options,
        )
    except (DurableError, JournalError, ValueError) as error:
        if running:
            raise  # the program's: Kedi shows where
        raise click.ClickException(str(error)) from error
    finished = True
    if outcome.resumed and running and not quiet:
        counts = outcome.counts
        line = f"Continued {name}: {counts.replayed} steps replayed, {counts.live} live"
        if counts.rerun_interrupted:
            line += f" ({counts.rerun_interrupted} interrupted before)"
        click.echo(line, err=True)
    return outcome.result


def _says(name: str, begun: Begun) -> str:
    """Whether the name was the right one, before anything runs: a typo in it makes a new run."""
    state = {
        "new": "is new",
        "goes on": f"goes on after {begun.steps} finished step{'s' * (begun.steps != 1)}",
        "finished": "has finished already, and this is its result",
    }[begun.status]
    return f"Durable run {name} {state}. Journal: {begun.journal}"


def _new_run_id(source: str) -> str:
    """The program's name, the time and a random part: found by eye in a list, and no other's."""
    now = datetime.now().astimezone()
    return f"{Path(source).stem}-{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def _to_continue(typed: Sequence[str], run_id: str | None) -> list[str]:
    """The command as typed, for the next start: with the run's id, if none was typed, where Kedi
    reads its options (what follows a ``--`` is the program's), and without ``--go-back``, which was
    said of this start."""
    ends = typed.index("--") if "--" in typed else len(typed)
    options = [each for each in typed[:ends] if each != "--go-back"]
    if run_id is not None:
        at = options.index("--durable") + 1
        options[at:at] = ["--run-id", run_id]
    return [*options, *typed[ends:]]


@click.command("kedi durable")
@click.option("--list", "list_runs", is_flag=True, help="List the runs in the journal.")
@click.option("--show", metavar="RUN-ID", help="Show one run and its steps.")
@click.option("--forget", metavar="RUN-ID", help="Delete one run, its steps and its artifacts.")
@click.pass_obj
def _inspect(journal: Path, *, list_runs: bool, show: str | None, forget: str | None) -> None:
    """Look at the journal of durable runs."""
    if [list_runs, show is not None, forget is not None].count(True) != 1:
        raise click.UsageError("Give one of --list, --show RUN-ID and --forget RUN-ID.")
    if not journal.is_file():
        raise click.ClickException(f"There is no journal at {journal}.")
    try:
        with Journal(journal) as store:
            runs, run_id = store.runs(), show or forget
            if list_runs:
                _table(
                    ("RUN", "STATUS", "UPDATED", "PROGRAM"),
                    [(r.run_id, store.state(r), _time(r.updated_at), r.program) for r in runs],
                )
                return
            info = next((r for r in runs if r.run_id == run_id), None)
            if info is None:
                raise click.ClickException(f"{journal} has no run {run_id!r}.")
            if forget is not None:
                steps = store.forget(info.run_id)
                shutil.rmtree(run_directory(store.path, info.run_id), ignore_errors=True)
                click.echo(f"Deleted the run {info.run_id} and its {steps} steps.")
                return
            _show(info, store.state(info))
            _table(
                ("STATUS", "STEP", "WHAT"),
                [(u.status, u.kind, u.label) for u in store.units(info.run_id).values()],
            )
    except JournalError as error:
        raise click.ClickException(str(error)) from error


def inspect_cli(arguments: Sequence[str], *, journal: Path | None) -> None:
    """``kedi durable``: ``arguments`` follow it, except ``--journal``, which Kedi reads."""
    _inspect.main(
        list(arguments),
        prog_name="kedi durable",
        standalone_mode=False,
        obj=journal or Path.cwd() / DEFAULT_JOURNAL,
    )


def _show(info: RunInfo, state: str) -> None:
    started_with = json.loads(info.identity)
    rows = [
        ("run", info.run_id),
        ("status", state),
        ("program", info.program),
        ("started", _time(info.created_at)),
        ("updated", _time(info.updated_at)),
        ("mode", f"{started_with['mode']} ({started_with['adapter']})"),
        ("model", str(started_with["model"])),
        ("interrupted tools", info.policy),
    ]
    if info.error:
        rows.append(("error", info.error))
    width = max(len(name) for name, _ in rows)
    for name, value in rows:
        click.echo(f"{name:<{width}}  {value}")
    click.echo()


def _table(head: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> None:
    widths = [max(len(row[i]) for row in (head, *rows)) for i in range(len(head) - 1)]
    for row in (head, *rows):
        cells = [cell.ljust(width) for cell, width in zip(row, widths, strict=False)]
        click.echo("  ".join([*cells, row[-1]]))


def _time(moment: float) -> str:
    return datetime.fromtimestamp(moment).astimezone().isoformat(sep=" ", timespec="seconds")
