"""A JSON-RPC bridge's turns, crashed and resumed: Kedi's reference bridge (Node.js) in test
mode, so every model request the bridge makes comes back to the scripted model."""

from __future__ import annotations

import shutil

import pytest
from conftest import Harness

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def test_a_finished_turn_replays_whole_and_the_conversation_goes_on(harness: Harness) -> None:
    """The first turn calls a Kedi tool; the run dies in the second. On resume the first turn
    replays without the bridge, the tool does not run again, and the second turn, run again,
    sees the same conversation. A third attempt replays everything."""
    crashed = harness.run("jsonrpc", "bridge", MODE="agent", CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run("jsonrpc", "bridge", MODE="agent", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert resumed.outcome.get("rerun_interrupted") == 1
    assert [e["phase"] for e in harness.effects() if e["tool"] == "lookup"] == ["run"]
    assert harness.requests("resume") == ["fruit"]
    seen = {e["phase"]: e["messages"] for e in harness.events() if e["kind"] == "seen"}
    assert seen["resume"] == 5  # the first turn's messages, then the second turn's prompt
    again = harness.run("jsonrpc", "bridge", MODE="agent", PHASE="again")
    assert again.outcome.get("result") == "21 / fig-Oslo-resume"
    assert again.outcome.get("live") == 0 and harness.requests("again") == []


def test_a_replayed_turn_counts_its_requests_against_the_budget(harness: Harness) -> None:
    """Three requests are allowed; the program makes four. An uninterrupted run stops at the
    fourth, and so does the resume: the replayed turn counts its two requests again."""
    crashed = harness.run("jsonrpc", "bridge_budget", MODE="agent", CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run("jsonrpc", "bridge_budget", MODE="agent", PHASE="resume")
    assert "RunBudgetExceeded" in resumed.outcome.get("error", ""), resumed.outcome
    assert "raw invoke c" in resumed.outcome["error"] or "Lima" in resumed.outcome["error"]


def test_a_finished_turns_procedure_calls_make_their_writes_again(harness: Harness) -> None:
    """The bridge's turn calls a Kedi procedure twice; each appends to an outer list. The run
    dies after the turn. On resume the turn replays without the bridge, and each call runs again
    with its Python replaying: the appends are made again, and nothing runs twice."""
    crashed = harness.run("jsonrpc", "bridge_notes", MODE="agent", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run("jsonrpc", "bridge_notes", MODE="agent", PHASE="resume")
    assert resumed.outcome.get("result") == '["a","b"] / fig-Oslo-resume', resumed.outcome
    assert [e["tool"] for e in harness.effects()] == ["a", "b"]
    assert harness.requests("resume") == ["fruit"]


def test_a_turn_killed_inside_a_call_is_sent_again_and_its_finished_call_replays(
    harness: Harness,
) -> None:
    """The run dies inside the turn's second call. The bridge sends the turn again from the
    start: the first call replays (its append made again, not run), the second runs again."""
    crashed = harness.run("jsonrpc", "bridge_notes", MODE="agent", CRASH="note_b")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run("jsonrpc", "bridge_notes", MODE="agent", PHASE="resume")
    assert resumed.outcome.get("result") == '["a","b"] / fig-Oslo-resume', resumed.outcome
    assert [e["tool"] for e in harness.effects() if e["tool"] == "a"] == ["a"]


def test_a_call_that_failed_in_a_finished_turn_makes_its_writes_again(harness: Harness) -> None:
    """A procedure appends to an outer list, then fails; the bridge's model reads the error and
    the turn goes on to its answer. A probe saw the append lost on resume, and no error."""
    crashed = harness.run("jsonrpc", "bridge_failing_note", MODE="agent", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run("jsonrpc", "bridge_failing_note", MODE="agent", PHASE="resume")
    assert resumed.outcome.get("result") == '["a"] / fig-Oslo-resume', resumed.outcome
    assert [e["phase"] for e in harness.effects() if e["tool"] in ("a", "step_a")] == ["run"] * 2


def test_an_approval_and_a_hook_inside_a_turn_replay_with_it(harness: Harness) -> None:
    """Inside the first turn Kedi asks an approval handler and runs a pre_tool_use hook before the
    tool files its report. They are part of the turn: on resume none of them runs again."""
    crashed = harness.run("jsonrpc", "bridge_steps", MODE="agent", CRASH="fruit")
    assert crashed.returncode == 17
    first = {e["tool"] for e in harness.effects() if e["phase"] == "run"}
    assert {"approve", "tool_hook", "file_report"} <= first
    resumed = harness.run("jsonrpc", "bridge_steps", MODE="agent", PHASE="resume")
    assert resumed.outcome.get("result") == "fig-Oslo-resume / report saved: true", resumed.outcome
    assert [e for e in harness.effects() if e["phase"] == "resume"] == []
