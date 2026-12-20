from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

HARNESS = Path(__file__).with_name("harness_program.py")
SRC = Path(__file__).resolve().parents[1] / "src"


@dataclass
class Attempt:
    outcome: dict[str, Any]
    stderr: str
    returncode: int


@dataclass
class Harness:
    state: Path

    def run(self, adapter: str, variant: str, run_id: str = "r1", **env: str) -> Attempt:
        full_env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                filter(None, [str(SRC), os.environ.get("PYTHONPATH", "")])
            ),
        }
        full_env.update(env)
        proc = subprocess.run(
            [sys.executable, str(HARNESS), adapter, variant, str(self.state), run_id],
            env=full_env,
            capture_output=True,
            text=True,
            timeout=120,
            stdin=subprocess.DEVNULL,
        )
        outcome: dict[str, Any] = {}
        for line in proc.stdout.splitlines():
            if line.startswith("OUTCOME "):
                outcome = json.loads(line[len("OUTCOME ") :])
        return Attempt(outcome, proc.stderr, proc.returncode)

    def events(self, phase: str | None = None, kind: str | None = None) -> list[dict[str, Any]]:
        path = self.state / "events.jsonl"
        if not path.exists():
            return []
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        return [
            row
            for row in rows
            if (phase is None or row["phase"] == phase) and (kind is None or row["kind"] == kind)
        ]

    def requests(self, phase: str) -> list[str]:
        return [row["reply"] for row in self.events(phase, "request")]

    def effects(self) -> list[dict[str, Any]]:
        return self.events(kind="effect")


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    return Harness(tmp_path / "state")
