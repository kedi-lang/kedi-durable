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


def test_a_kedi_procedure_called_inside_a_turn_stops_the_run(harness: Harness) -> None:
    """A replayed turn would lose what the procedure writes to the program: refused until P3."""
    attempt = harness.run("jsonrpc", "bridge_procedure", MODE="agent")
    error = attempt.outcome.get("error", "")
    assert "Kedi procedure 'lookup_city' inside its turn" in error, attempt.outcome
    assert "not durable yet" in error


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
