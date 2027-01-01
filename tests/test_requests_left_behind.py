"""Requests whose answers nobody reads where they are made.

A tool, a handler or a Python line of a plain program is over without them, and Kedi waits for them
when the program ends. In a durable run the unit that made one ends after it: a record made before
would pass for the whole of what the unit does, and a run that was cut in between would never make
the request again."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import Harness
from kedi.agent_adapter.adapters.langchain.adapter import LangChainAdapter
from kedi.errors import KediExecutionError
from test_programs import LangChainScript, Script, answers_with, durable, script

import kedi_durable
from kedi_durable.store import Journal

__all__ = ["script"]  # the fixture

CALLS = """> approval: allow
> use: note
[r] << Call note(1)
[b] << Name a fruit for Oslo, after <r>
= <r> / <b>
"""
NOTE = "@note(x: str) -> str:\n  = noted <x>\n"
SAVE = "@save(x: str) -> str:\n  [f] << Name a fruit for <x>\n  = saved <x>\n"
LINE = "[r: str] = `str(save('1'))`\n[b] << Name a fruit for Oslo, after <r>\n= <r> / <b>\n"

SHAPES = {
    "tool": "@note(x: str) -> str:\n  [f] << Name a fruit for <x>\n  = noted <x>\n" + CALLS,
    "two_in_a_tool": "@note(x: str) -> str:\n  [f] << Name a fruit for <x>\n"
    "  [g] << Name a fruit beside <f>\n  = noted <x>\n" + CALLS,
    "tool_in_a_map": "@note(x: str) -> str:\n  > loop [i]: `range(3)`:\n    [z] = <i>\n"
    "  > map:\n    [f] << Name a fruit for <x> and <z>\n  = noted <x>\n" + CALLS,
    "hook": NOTE + "@seen(event: Any) -> Any:\n  [f] << Name a fruit for the hook\n  = `None`\n"
    "> hooks:\n    post_tool_use: `seen`\n" + CALLS,
    "approval": "```\nimport kedi\n```\n" + NOTE + "@allowed(request: Any) -> Any:\n"
    "  [f] << Name a fruit for the approval\n  = `kedi.ApprovalDecision.allow()`\n"
    + CALLS.replace("allow", "`allowed`"),
    "line": SAVE + LINE,
    "line_in_a_tool": SAVE
    + "@note(x: str) -> str:\n  [y: str] = `str(save(x))`\n  = <y>\n"
    + CALLS,
    "text": SAVE + LINE.replace("[r: str] = `str(save('1'))`", "[r] = <save(1)> and <`save('2')`>"),
}


@pytest.fixture(params=["pydantic", "langchain"])
def model(
    request: pytest.FixtureRequest, script: Script, monkeypatch: pytest.MonkeyPatch
) -> Script:
    script.cuts_with = ConnectionError  # LangChain takes a BaseException for an answer
    if request.param == "langchain":
        answers_with(monkeypatch, LangChainAdapter(LangChainScript(script=script)))
    return script


@pytest.mark.parametrize("shape", SHAPES)
def test_every_request_gets_its_answer_once(shape: str, tmp_path: Path, model: Script) -> None:
    """Whichever of them fails, the next start makes that one, and those that were not made yet."""
    program = tmp_path / f"{shape}.kedi"
    program.write_text(SHAPES[shape])
    run = durable(program, tmp_path, model)
    expected = run()
    answered = sorted(model.answered)
    for cut in range(1, len(answered) + 1):
        model.answered.clear()
        assert [run(f"cut-{cut}", cut), run(f"cut-{cut}")] == ["cut", expected]
        assert sorted(model.answered) == answered, f"cut at request {cut}"
        assert run(f"cut-{cut}") == expected and model.asked == 0


@pytest.mark.parametrize("shape", SHAPES)
def test_a_run_that_ends_for_one_shows_the_error_a_plain_run_does(
    shape: str, tmp_path: Path, model: Script
) -> None:
    program = tmp_path / f"{shape}.kedi"
    program.write_text(SHAPES[shape])
    left = next(line for line in SHAPES[shape].splitlines() if "[f] <<" in line)
    left = left.partition("<< ")[2].replace("<x>", "1").replace("<z>", "1")
    run = durable(program, tmp_path, model)
    with pytest.raises(KediExecutionError, match="in raw invoke f\n") as plain:
        run(None, left)
    model.asked = 0
    journal, mode = tmp_path / "errors.sqlite", "agent" if "> use:" in SHAPES[shape] else "direct"
    with pytest.raises(KediExecutionError) as ended:
        kedi_durable.run(program, run_id="r", journal=journal, mode=mode)
    assert str(ended.value) == str(plain.value)
    with Journal(journal) as store:
        [info] = store.runs()
    assert (info.status, info.error) == ("failed", f"KediExecutionError: {plain.value}")


def test_a_failure_that_the_tool_of_a_call_left_behind_ends_the_run_too(
    tmp_path: Path, model: Script
) -> None:
    """A plain run goes on, to fail for it at its end. This one ends where the next start can make
    the request again: a record of the tool would keep the failure for good."""
    program = tmp_path / "tool.kedi"
    program.write_text("@note(x: str) -> str:\n  [f] << Name a fruit for <x>\n  = <f>\n" + CALLS)
    run = durable(program, tmp_path, model)
    with pytest.raises(KediExecutionError, match="in raw invoke f\n"):
        run(None, "Name a fruit for 1")
    assert run("handled", "Name a fruit for 1") == "cut"
    assert run("handled") == "fig / fig"


CATCHES = """\
@ask(x: str) -> str:
  [f] << Name a fruit for <x>
  = <f>
[r: str] = ```
try:
    return ask('1')
except Exception as error:
    return 'unknown'
```
[b] << Name a fruit for Oslo
= <r> / <b>
"""


def test_a_failure_that_the_program_catches_is_none_of_the_run(
    tmp_path: Path, model: Script
) -> None:
    program = tmp_path / "line.kedi"
    program.write_text(CATCHES)
    run = durable(program, tmp_path, model)
    for name in (None, "caught"):
        assert run(name, "Name a fruit for 1") == "unknown / fig"
    assert run("caught") == "unknown / fig" and model.asked == 0  # what the line made of it stays


def test_a_request_that_needs_the_answer_it_is_a_part_of_stops_the_run(
    tmp_path: Path, model: Script
) -> None:
    """The tool leaves a request behind that needs what is asked after the tool's own request. In
    a plain run the tool is over without it."""
    program = tmp_path / "circle.kedi"
    program.write_text(
        "```\nimport threading\nASKED = threading.Event()\n```\n@note(x: str) -> str:\n"
        "  `ASKED.wait(20)`\n  [f] << Name a fruit beside <late>\n  = noted <x>\n"
        + CALLS.replace("[b] <<", "[late] <<").replace(
            "= <r> / <b>", "`ASKED.set()`\n= <r> / <late>"
        )
    )
    run = durable(program, tmp_path, model)
    assert run() == "fig / fig"
    for _ in range(2):
        with pytest.raises(KediExecutionError, match="needs the answer it is itself a part of"):
            run("circle")


def test_more_of_them_at_once_than_there_are_threads(tmp_path: Path, model: Script) -> None:
    calls = "".join(f"[r{n}] << Call note({n})\n" for n in range(30))
    answers = "".join(f"<r{n}>" for n in range(30))
    program = tmp_path / "many.kedi"
    program.write_text(SHAPES["line_in_a_tool"].partition("[r] <<")[0] + calls + f"= {answers}\n")
    run = durable(program, tmp_path, model)
    assert run("many") == run("many") == "fig" * 30
    assert len(model.answered) == 90


def test_a_tool_that_a_harness_calls_ends_after_them_too(harness: Harness) -> None:
    """The bridge has the tool's answer and could end its turn, and the power goes at the request
    the tool left behind."""
    cut = harness.run("native", "native_left_behind", CRASH="fruit")
    assert cut.returncode < 0 and harness.requests("run") == ["fruit"]
    resumed = harness.run("native", "native_left_behind", PHASE="resume")
    assert resumed.outcome.get("result") == "fig / fig-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"] * 2  # the tool's, and the one after the turn
