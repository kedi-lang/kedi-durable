"""The values of the preludes when units run at the same time, run again, or run inside another (#119).

A recorded state of a value holds the work of every unit before it, so what counts is that a unit
that runs again finds the work of the others, and none of its own.
"""

from __future__ import annotations

import json

import pytest
from conftest import Attempt, Harness

ADAPTERS = ["pydantic", "langchain"]

TOOLS = """
import os, time
from harness_tools import crash_at
LOG = []
def add(word):
    LOG.append(word)
def note(x: str) -> str:
    '''Note a word.'''
    {note}
    return x
def slow(x: str) -> str:
    '''Take a while.'''
    {slow}
    return x
"""


def tools(note: str = "add(x)", slow: str = "time.sleep(0.4)", more: str = "") -> str:
    return TOOLS.format(note=note, slow=slow) + more


def program(prelude: str, asks: str, values: str = "LOG", *, directives: str = "") -> str:
    """The model makes the calls of ``asks`` ("note a, slow b") from one answer. The values are
    shown after a second request, where the tests can cut the run too."""
    return (
        f"```\n{prelude.strip()}\n```\n~Weather(summary: str, temp: int)\n"
        f"{directives or '> approval: allow'}\n> use:\n    note\n    slow\n[w: Weather] << Use {asks}\n"
        f"[b] << Name a fruit for Oslo, after <`w.temp`>\n= <`(b, {values})[1]`> / <b>\n"
    )


def cut(
    harness: Harness, adapter: str, source: str, point: str, phase: str = "run", **env: str
) -> Attempt:
    attempt = harness.run(adapter, "tools", PROGRAM=source, CRASH=point, PHASE=phase, **env)
    assert attempt.returncode == 17, (point, attempt.outcome, attempt.stderr[-2000:])
    return attempt


def whole(harness: Harness, adapter: str, source: str, **env: str) -> object:
    done = harness.run(adapter, "tools", "whole", PROGRAM=source, **env)
    return shown(done, "run")


def shown(attempt: Attempt, phase: str) -> object:
    result = attempt.outcome.get("result", "")
    assert result.endswith(f" / fig-Oslo-{phase}"), (attempt.outcome, attempt.stderr[-2000:])
    return json.loads(result.rpartition(" / ")[0])


def resumed(
    harness: Harness, adapter: str, source: str, phase: str = "resume", **env: str
) -> object:
    """What a resumed run shows, and one more attempt that replays all of it but the end."""
    cut(harness, adapter, source, "fruit", phase, **env)
    return shown(harness.run(adapter, "tools", PROGRAM=source, PHASE=phase, **env), phase)


@pytest.mark.parametrize("asks", ["note a, slow b", "slow b, note a"])
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_tool_that_leaves_a_value_alone_runs_again_beside_one_that_changed_it(
    harness: Harness, adapter: str, asks: str
) -> None:
    source = program(tools(slow="time.sleep(0.4); crash_at('slow')"), asks)
    cut(harness, adapter, source, "slow")
    assert resumed(harness, adapter, source) == ["a"]


TWO = "note a, slow b"
TWICE = tools(note="time.sleep(0.2); add(x)", slow="add(x); time.sleep(0.6); crash_at('slow')")
"""``slow`` changes the value and is cut, after ``note`` ended: what that left holds both."""


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_change_that_would_be_made_twice_stops_the_run(harness: Harness, adapter: str) -> None:
    source = program(TWICE, TWO)
    cut(harness, adapter, source, "slow")
    for _ in range(2):
        stopped = harness.run(adapter, "tools", PROGRAM=source, PHASE="resume")
        error = stopped.outcome.get("error", "")
        assert "Divergence" in error and "'LOG'" in error and "twice" in error, stopped.outcome
    goes_on = harness.run(adapter, "tools", PROGRAM=source, PHASE="resume", DIVERGENCE="lenient")
    assert "warning" in goes_on.stderr and "'LOG'" in goes_on.stderr
    assert shown(goes_on, "resume") == ["b", "a", "b"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_what_a_library_keeps_to_itself_is_no_value_of_the_prelude(
    harness: Harness, adapter: str
) -> None:
    """``randint`` is a method of an object of the module ``random``: two tools that draw a number
    leave nothing that a resume would do twice."""
    draws = tools(note="time.sleep(0.2); dice()", slow="dice(); time.sleep(0.6); crash_at('slow')")
    source = program(f"from random import randint\ndice = lambda: randint(1, 6)\n{draws}", TWO)
    cut(harness, adapter, source, "slow")
    assert resumed(harness, adapter, source) == []


@pytest.mark.parametrize("asks", ["note a, slow b", "slow b, note a"])
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_tool_that_changes_a_value_before_and_after_another_ended(
    harness: Harness, adapter: str, asks: str
) -> None:
    """What ``note`` left holds a half of what ``slow`` did. Both replay, in either order."""
    halves = "add(x + '1'); time.sleep(0.5); add(x + '2')"
    source = program(tools(note="time.sleep(0.2); add(x)", slow=halves), asks)
    expected = ["b1", "a", "b2"]
    assert whole(harness, adapter, source) == expected
    cut(harness, adapter, source, "fruit")
    assert resumed(harness, adapter, source) == expected


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_change_no_name_leads_to_is_found_too(harness: Harness, adapter: str) -> None:
    """``slow`` names no value. It runs alone, and the change is its."""
    source = program(tools(slow="globals()['LOG'].append(x)"), "slow b")
    assert whole(harness, adapter, source) == ["b"]
    cut(harness, adapter, source, "fruit")
    assert resumed(harness, adapter, source) == ["b"]


HIDDEN = """
import sys, types
box = sys.modules.setdefault("box", types.ModuleType("box"))
box.log = LOG
def hidden(word):
    import box
    box.log.append(word)
"""


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_change_through_a_python_module_is_the_tools_that_ends(
    harness: Harness, adapter: str
) -> None:
    """Nothing in the tool's code leads to the value, and no other unit runs."""
    source = program(tools(slow="hidden(x)", more=HIDDEN), "slow b")
    cut(harness, adapter, source, "fruit")
    assert resumed(harness, adapter, source) == ["b"]


ASKED = """
from kedi.agent_adapter.approvals.policy import ApprovalDecision
def approve(request):
    add(f"{os.environ.get('PHASE', 'run')} {request.arguments['x']}")
    return ApprovalDecision.allow(reason='checked')
"""


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_an_approval_asked_again_leaves_the_second_answers_change(
    harness: Harness, adapter: str
) -> None:
    """The cut call's approval is asked again, and the first answer's change is gone. The third
    attempt replays the second answer, whose call it had not come to begin again."""
    source = program(
        tools(slow="crash_at('slow')", more=ASKED), "slow b", directives="> approval: `approve`"
    )
    cut(harness, adapter, source, "slow")
    cut(harness, adapter, source, "after_approval", "second")
    assert resumed(harness, adapter, source, "third") == ["second b"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_two_calls_cut_after_their_approvals_are_both_asked_about_again(
    harness: Harness, adapter: str
) -> None:
    body = "time.sleep(0.5); crash_at('slow')"
    source = program(
        tools(note=body, slow=body, more=ASKED),
        "note a, slow b",
        directives="> approval: `approve`",
    )
    cut(harness, adapter, source, "slow")
    assert sorted(resumed(harness, adapter, source, "again")) == ["again a", "again b"]  # type: ignore[call-overload]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_an_answer_given_again_takes_back_what_another_call_recorded(
    harness: Harness, adapter: str
) -> None:
    """Both approvals logged, and then ``note`` finished: its record holds what the answer for
    ``slow`` did. That call was cut, and is asked about again."""
    source = program(
        tools(
            note="time.sleep(0.3); add(x)",
            slow="time.sleep(0.8); crash_at('slow')",
            more=ASKED,
        ),
        "note a, slow b",
        directives="> approval: `approve`",
    )
    cut(harness, adapter, source, "slow")
    stopped = harness.run(adapter, "tools", PROGRAM=source, PHASE="resume")
    error = stopped.outcome.get("error", "")
    assert "Divergence" in error and "no part of the run any more" in error, stopped.outcome
    goes_on = harness.run(adapter, "tools", PROGRAM=source, PHASE="resume", DIVERGENCE="lenient")
    assert "no part of the run any more" in goes_on.stderr
    assert sorted(shown(goes_on, "resume")) == ["a", "resume b", "run a", "run b"]  # type: ignore[call-overload]


HOOKS = """
from kedi.agent_adapter.hooks.models import PreToolUseDecision
def before(event):
    add('before ' + event.arguments['x'])
def after(event):
    add('after ' + event.arguments['x'])
"""


@pytest.mark.parametrize("point", ["first hook", "tool", "last hook"])
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_tool_and_the_hooks_of_its_call_change_one_value(
    harness: Harness, adapter: str, point: str
) -> None:
    """The hooks' records hold what the tool did so far, which does it again."""
    source = program(
        tools(slow="add(x + '1'); crash_at('tool'); add(x + '2')", more=HOOKS),
        "slow b",
        directives="> approval: allow\n> hooks:\n    pre_tool_use: `before`\n    post_tool_use: `after`",
    )
    expected = ["before b", "b1", "b2", "after b"]
    assert whole(harness, adapter, source) == expected
    crash, at = {"first hook": ("after_hook", "1"), "tool": ("tool", "1")}.get(
        point, ("after_hook", "2")
    )
    cut(harness, adapter, source, crash, AT=at)
    assert resumed(harness, adapter, source) == expected


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_tool_that_fails_for_the_model_keeps_what_it_did(harness: Harness, adapter: str) -> None:
    """The model reads the error, and the run goes on: the call's record is its failure. (On
    Pydantic AI a resume stopped here, whatever the tool changed: the first pass of a call that
    needs an approval took that failure for its own.)"""
    source = program(tools(note="add(x); raise LookupError('no ' + x)"), "note a, slow b")
    expected = whole(harness, adapter, source)
    assert set(expected) == {"a"}  # type: ignore[call-overload]
    cut(harness, adapter, source, "fruit")
    assert resumed(harness, adapter, source) == expected


CAUGHT = """
from harness_tools import crash_at
LOG = []
def fail(x):
    LOG.append(x)
    raise ValueError(x)
def caught(procedure, x):
    try:
        procedure(x)
    except Exception:
        LOG.append('caught')
    crash_at('line')
    return x
"""


def test_a_line_that_fails_inside_one_that_was_cut(harness: Harness) -> None:
    """Python calls a procedure whose line changes a value and fails, and goes on. It was cut: it
    runs again, and so does the line inside it."""
    source = (
        f"```\n{CAUGHT.strip()}\n```\n~Weather(summary: str, temp: int)\n"
        "@inner(x: str) -> str:\n  `fail(x)`\n  = <x>\n"
        "[p: str] = `caught(inner, 'p')`\n"
        "[b] << Name a fruit for Oslo, after <p>\n= <`(b, LOG)[1]`> / <b>\n"
    )
    expected = ["p", "caught"]
    assert whole(harness, "pydantic", source, MODE="direct") == expected
    cut(harness, "pydantic", source, "line", MODE="direct")
    cut(harness, "pydantic", source, "line", "second", MODE="direct")
    assert resumed(harness, "pydantic", source, MODE="direct") == expected
