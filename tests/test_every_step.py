"""Every program of ``programs/`` is cut after each of its steps, and started again in a process
with another order of sets. It gives what it gives when nothing cuts it."""

from __future__ import annotations

from pathlib import Path

import pytest
from starts import Folder, goes_on, in_its_order

pytestmark = pytest.mark.skipif("sys.platform == 'win32'", reason="a start is a fork")

PROGRAMS = sorted((Path(__file__).parent / "programs").glob("*.kedi"))
AT_ONCE = [path for path in PROGRAMS if path.stem.startswith("tools_")]
"""Their model calls tools that run at the same time. What a cut leaves of those runs in an order
of its own afterwards, and a few of them show that order."""


def folder(path: Path, tmp_path: Path) -> tuple[Folder, str]:
    source = path.read_text()
    if "numpy" in source:
        pytest.importorskip("numpy")
    return Folder(tmp_path / "program", source), "agent" if "> use:" in source else "direct"


@pytest.mark.parametrize(
    "path", [path for path in PROGRAMS if path not in AT_ONCE], ids=lambda path: path.stem
)
def test_a_program_goes_on_from_each_of_its_steps(path: Path, tmp_path: Path) -> None:
    made, mode = folder(path, tmp_path)
    goes_on(made, mode=mode, script="programs")


@pytest.mark.parametrize("path", AT_ONCE, ids=lambda path: path.stem)
def test_tools_that_run_at_once_come_to_an_end_or_stop_the_run(path: Path, tmp_path: Path) -> None:
    def check(path: Path, tmp_path: Path) -> None:
        made, mode = folder(path, tmp_path)
        whole = made.copy("whole").start(mode=mode, script="programs")
        for step in range(1, whole.records + 1):
            cut = made.copy(f"cut-{step}")
            assert cut.start(dies_at=step, mode=mode, script="programs").died
            again = cut.start(seed=2, mode=mode, script="programs")
            ended = again.result is not None and again.result.endswith((whole.result or "")[-5:])
            assert ended or "Divergence" in (again.error or ""), again.error

    in_its_order(check, path, tmp_path)
