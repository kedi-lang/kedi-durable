"""Something in the engine itself goes wrong, in the middle of the program's work.

A tool's LookupError goes to its model, which reads it and goes on. So these fail with one: it must
stop the run, and never pass for an error of the tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from kedi.errors import KediExecutionError
from test_programs import Script, script
from test_requests_left_behind import SHAPES, model

import kedi_durable
from kedi_durable import bindings, hooks
from kedi_durable.engine import DurableRun

__all__ = ["model", "script"]  # the fixtures

SENDS = """```
import kedi

SENT = []

@kedi.tool(risk="mutating")
def send(x: str) -> str:
    \"\"\"Send it.\"\"\"
    print("sent", x)
    return x
```
> approval: allow
> use: send
[r] << Call send(1)
= <r>
"""


def fails(*args: Any, **more: Any) -> Any:
    raise LookupError("not the program's")


@pytest.mark.parametrize(
    "owner, name, shape",
    [
        (bindings, "Watch", "line_in_a_tool"),
        (bindings, "settled_inputs", "line_in_a_tool"),
        (DurableRun, "name", "tool"),
        (hooks, "_tool_record", "tool"),
        (hooks, "_decision_record", "approval"),
        (hooks, "_hook_subject", "hook"),
    ],
)
def test_an_error_of_the_engine_stops_the_run(
    owner: Any,
    name: str,
    shape: str,
    tmp_path: Path,
    model: Script,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = tmp_path / "p.kedi"
    program.write_text(SHAPES[shape])

    def start() -> str:
        journal = tmp_path / "journal.sqlite"
        return str(kedi_durable.run(program, run_id="r", journal=journal, mode="agent").result)

    with monkeypatch.context() as patched:
        patched.setattr(owner, name, fails)
        with pytest.raises(KediExecutionError, match=r"not the program's") as stopped:
            start()
    assert "kedi-durable itself failed here" in str(stopped.value) or (
        "cannot be recorded" in str(stopped.value)
    )
    assert "" not in model.answered  # no model read what came of a tool
    assert start() == ("fig / fig" if "<b>" in SHAPES[shape] else "fig")


def test_a_tool_that_ran_then_keeps_its_start(
    tmp_path: Path, script: Script, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """It did its work, and no record tells what it gave: nobody runs it again unasked."""
    program = tmp_path / "p.kedi"
    program.write_text(SENDS)

    def start(**options: Any) -> Any:
        journal = tmp_path / "journal.sqlite"
        return kedi_durable.run(program, run_id="r", journal=journal, mode="agent", **options)

    with monkeypatch.context() as patched:
        patched.setattr(hooks, "_tool_record", fails)
        with pytest.raises(KediExecutionError, match="cannot be recorded"):
            start()
    with pytest.raises(KediExecutionError, match="started in an earlier attempt and never"):
        start(interrupted_tools="ask")
    assert capsys.readouterr().out.count("sent 1") == 1
