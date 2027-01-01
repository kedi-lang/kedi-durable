"""A tool, a hook's handler or an approval handler that changes a value of the program: its record
does not hold the change, so the run stops rather than lose it on a resume."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import Harness
from kedi.errors import KediExecutionError
from test_programs import Script, script

import kedi_durable

__all__ = ["script"]

ADAPTERS = ["pydantic", "langchain"]

HANDLERS = [
    "hook_changes_list",
    "approval_changes_list",
    "hook_counts",
    "hook_assigns",
    "prompt_hook_changes_list",
    "tool_changes_object",
    "hook_changes_answer",
    "procedure_handlers",
]


@pytest.mark.parametrize("variant", HANDLERS)
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_handler_or_a_tool_that_changes_a_program_value_stops_the_run(
    harness: Harness, adapter: str, variant: str
) -> None:
    """A probe saw a resumed run end with ``[]`` where the whole run ended with the entry a hook
    appended, and no error: also through a procedure the handler calls, whose own lines are
    recorded and never reached on a resume."""
    for phase in ("run", "resume"):
        stopped = harness.run(adapter, variant, PHASE=phase)
        error = stopped.outcome.get("error", "")
        # A method of a program object: a resume makes the method again with an object of its own.
        name = "note" if variant == "tool_changes_object" else "seen"
        assert "does not record that yet" in error and f"'{name}'" in error, stopped.outcome


def test_a_handler_a_harness_runs_for_its_own_tool_stops_the_run(harness: Harness) -> None:
    """The hooks and approvals of a harness's own tools run inside its turn, which replays whole:
    what they changed was lost the same way."""
    for phase in ("run", "resume"):
        stopped = harness.run("native", "native_binding", PHASE=phase)
        error = stopped.outcome.get("error", "")
        assert "does not record that yet" in error and "'seen'" in error, stopped.outcome
        assert "pre_tool_use hooks of the rpc turn" in error, stopped.outcome


@pytest.mark.parametrize("mode", ["strict", "lenient"])
@pytest.mark.parametrize("event", ["pre_tool_use", "post_tool_use"])
def test_a_hook_in_a_turn_claude_goes_on_with_stops_the_run(
    harness: Harness, event: str, mode: str
) -> None:
    """After a crash Claude goes on with the turn, and does not make its finished steps again: what
    a hook did to a value of the prelude would be lost then, also one of a Kedi tool."""
    stopped = harness.run("claude", f"claude_{event}", DIVERGENCE=mode)
    error = stopped.outcome.get("error", "")
    assert f"'LOG' changed while {event} hooks of the claude turn ran" in error, stopped.outcome


@pytest.mark.parametrize("variant", ["procedure_beside_tool", "line_beside_tool"])
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_value_a_line_changes_beside_a_tool_does_not_stop_the_run(
    harness: Harness, adapter: str, variant: str
) -> None:
    """The line's record holds the change, and the tool that runs meanwhile did not make it."""
    crashed = harness.run(adapter, variant, CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, variant, PHASE="resume")
    word = "line" if variant == "line_beside_tool" else "a"
    assert resumed.outcome.get("result") == f'["{word}"] / fig-Oslo-resume', resumed.outcome


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_an_answer_a_line_changes_is_changed_again(harness: Harness, adapter: str) -> None:
    """A binding holds the promise of an answer, and the line changes the answer: a probe saw the
    change lost on a resume. Another binding given the same answer stays the same object."""
    crashed = harness.run(adapter, "line_changes_answer", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "line_changes_answer", PHASE="resume")
    assert resumed.outcome.get("result") == "sunny! / fig-Oslo-resume", resumed.outcome


@pytest.mark.parametrize("last", ["[b] << Name a fruit for Oslo\n= <v> / <b>\n", "= <v>\n"])
def test_a_program_that_catches_what_stops_the_run_does_not_go_on(
    harness: Harness, last: str
) -> None:
    """The line's ``try`` turned the error that stopped the run into an answer of its own. The
    line was recorded with that, and the next start ended with it as if nothing had happened; a
    program with nothing after the line ended so at once."""
    program = (
        "```\nimport threading\ndef value(x):\n    return threading.Lock()\n"
        "def safe(ask):\n    try:\n        return ask('a')\n    except Exception:\n"
        "        return 'unknown'\n```\n"
        "@ask(x: str) -> str:\n  [y: Any] = `value(x)`\n  = <x>\n[v] = `safe(ask)`\n" + last
    )
    for phase in ("run", "resume", "again"):
        stopped = harness.run("pydantic", "text", PHASE=phase, MODE="direct", PROGRAM=program)
        assert "Unrecordable" in stopped.outcome.get("error", ""), stopped.outcome


SPOILS = """```
class Row:
    closed = False
    def __getstate__(self):
        if self.closed:
            raise TypeError("closed")
        return {}
    def close(self, x: str = "") -> str:
        '''Close it.'''
        self.closed = True
        return x
```
[rows: Any] = `[Row()]`
[close: Callable] = `rows[0].close`
LINE
> approval: allow
> use: close
[a] << Call close(1)
= <a>
"""


@pytest.mark.parametrize(
    "line, says",
    [
        ("`rows[0].close()`", r"Python at line \d+ .*a durable run cannot record \(closed\)"),
        ("`rows.pop().close()`", r"Python at line \d+ .*a durable run cannot record \(closed\)"),
        ("`len(rows)`", "'close' and the program's 'rows' changed while tool close"),
    ],
    ids=["a line", "a line that takes it out", "a tool"],
)
def test_a_value_that_cannot_be_written_any_more_stops_the_run(
    line: str, says: str, tmp_path: Path, script: Script
) -> None:
    program = tmp_path / "p.kedi"
    program.write_text(SPOILS.replace("LINE", line))
    with pytest.raises(KediExecutionError, match=says):
        kedi_durable.run(program, run_id="r", journal=tmp_path / "journal.sqlite", mode="agent")
