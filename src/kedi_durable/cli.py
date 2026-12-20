"""``kedi-durable``: run a Kedi program durably, and inspect the journal.

kedi-durable run PROGRAM --run-id ID [--interrupted-tools rerun|ask] [--lenient]
kedi-durable list
kedi-durable show ID
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from .engine import DurableError
from .runner import DEFAULT_JOURNAL, run
from .store import Journal


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kedi-durable", description="Run a Kedi program durably, and inspect the journal."
    )
    parser.add_argument("--journal", type=Path, help=f"journal file (default: ./{DEFAULT_JOURNAL})")
    commands = parser.add_subparsers(dest="command", required=True)

    run_cmd = commands.add_parser("run", help="run or resume a program")
    run_cmd.add_argument("program", type=Path)
    run_cmd.add_argument("--run-id", required=True)
    run_cmd.add_argument(
        "--interrupted-tools",
        choices=("rerun", "ask"),
        help="policy for a tool that started and never finished (default: the run's recorded one)",
    )
    run_cmd.add_argument(
        "--lenient", action="store_true", help="run changed requests live instead of stopping"
    )
    run_cmd.add_argument("--adapter", default="pydantic")
    run_cmd.add_argument("--model")
    run_cmd.add_argument("--agent", action="store_true", help="agent mode")

    commands.add_parser("list", help="list runs")
    show = commands.add_parser("show", help="show a run's units")
    show.add_argument("run_id")

    ns = parser.parse_args(argv)
    if ns.command == "run":
        journal = ns.journal or Path.cwd() / DEFAULT_JOURNAL
        try:
            outcome = run(
                ns.program,
                run_id=ns.run_id,
                journal=journal,
                interrupted_tools=ns.interrupted_tools,
                divergence="lenient" if ns.lenient else "strict",
                adapter=ns.adapter,
                model=ns.model,
                mode="agent" if ns.agent else "direct",
            )
        except DurableError as error:
            print(f"kedi-durable: {error}", file=sys.stderr)
            return 1
        if outcome.result:
            print(outcome.result)
        counts = outcome.counts
        print(
            f"kedi-durable: run {outcome.run_id}: {counts.replayed} replayed, {counts.live} live"
            + (
                f", {counts.rerun_interrupted} interrupted tools run again"
                if counts.rerun_interrupted
                else ""
            ),
            file=sys.stderr,
        )
        return 0

    with Journal(ns.journal or DEFAULT_JOURNAL) as journal:
        if ns.command == "list":
            for info in journal.runs():
                when = datetime.fromtimestamp(info.updated_at).isoformat(timespec="seconds")
                print(f"{info.run_id}\t{info.status}\t{when}\t{info.program}")
            return 0
        units = journal.units(ns.run_id)
        if not units:
            print(f"kedi-durable: no units recorded for {ns.run_id!r}", file=sys.stderr)
            return 1
        for key, unit in units.items():
            print(f"{unit.status}\t{unit.kind}\t{unit.label}\t{key}")
        return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
