"""Kedi constructs beyond requests, tools and Python: each one is crash-tested here, or refused
loudly."""

from __future__ import annotations

import pytest
from conftest import Harness


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_code_mode_switched_on_from_python_is_refused_at_its_first_cell(
    harness: Harness, adapter: str
) -> None:
    """A cell's variables live in its sandbox: a resume that replays one cell leaves them unset
    for the next (a probe saw NameError in the second cell, with a run that seemed to succeed).
    The source check refuses `> codemode:`; code mode an adapter turns on stops at its first
    cell, before the cell runs."""
    refused = harness.run(adapter, "codemode_python")
    error = refused.outcome.get("error", "")
    assert "code mode is not durable yet" in error, error
    assert harness.effects() == []


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_an_mcp_tool_replays_and_its_server_does_not_run_it_again(
    harness: Harness, adapter: str
) -> None:
    crashed = harness.run(adapter, "mcp", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    assert [e["tool"] for e in harness.effects()] == ["forecast"]
    resumed = harness.run(adapter, "mcp", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert [e["tool"] for e in harness.effects()] == ["forecast"]
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
@pytest.mark.parametrize("mode", ["direct", "agent"])
def test_an_answer_sent_back_by_retries_replays_with_its_correction(
    harness: Harness, adapter: str, mode: str
) -> None:
    """`> retries: 1`: the first answer misses a field and goes back to the model. Both answers
    are recorded and replay; the correction is not asked again."""
    crashed = harness.run(adapter, "retries", MODE=mode, CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    assert len(harness.events(kind="invalid")) == 1
    resumed = harness.run(adapter, "retries", MODE=mode, PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
@pytest.mark.parametrize("mode", ["direct", "agent"])
def test_a_request_with_an_attached_image_replays(
    harness: Harness, adapter: str, mode: str
) -> None:
    """The image a Python line loaded is recorded with the line, and the request it is attached
    to replays: on resume neither runs."""
    crashed = harness.run(adapter, "media", MODE=mode, CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "media", MODE=mode, PHASE="resume")
    assert resumed.outcome.get("result") == "hi / fig-Oslo-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_a_skill_the_agent_read_replays(harness: Harness, adapter: str) -> None:
    """`read_skill` is a read-only tool: its result is recorded, and on resume it replays with
    the requests around it."""
    crashed = harness.run(adapter, "skills", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, "skills", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]
    assert resumed.outcome.get("replayed", 0) >= 3, resumed.outcome


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_a_subagent_from_a_python_capability_is_refused_before_it_runs(
    harness: Harness, adapter: str
) -> None:
    """No source line names it, so the source check cannot see it: the child's first request
    runs inside the delegate_task call, which is not a Kedi procedure, and stops the run before
    it is sent. (`> workflow:` modes need such children too.)"""
    refused = harness.run(adapter, "capability_subagent")
    error = refused.outcome.get("error", "")
    assert "tool delegate_task(" in error and "ran a model request inside it" in error, error
    assert harness.requests("run") == ["tool_call"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
@pytest.mark.parametrize("variant", ["history_processor", "history_processor_python"])
def test_a_history_processor_runs_again_and_its_requests_replay(
    harness: Harness, adapter: str, variant: str
) -> None:
    """A history processor, a Kedi procedure or a Python function, runs before every request,
    replayed or not: what it returns are the live messages, so its Python is not recorded. The
    requests it shaped replay."""
    crashed = harness.run(adapter, variant, CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run(adapter, variant, PHASE="resume")
    assert resumed.outcome.get("result") == "hi / 21 / fig-Oslo-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
@pytest.mark.parametrize("variant", ["artifact", "artifact_file"])
def test_a_tool_result_kept_as_an_artifact_stops_the_run(
    harness: Harness, adapter: str, variant: str
) -> None:
    """Kedi keeps a long tool result as an artifact in its session. A replayed call would not
    make it again, and a probe saw the model's live read_artifact fail after a resume ("not
    found") in a run that seemed to succeed, in a memory and in a file store. Until a record
    can restore artifacts, the call that makes one stops the run. It keeps its start record: the
    tool did its work, so a resume meets the interrupted-tool policy."""
    stopped = harness.run(adapter, variant, TOOL_RISK="mutating")
    error = stopped.outcome.get("error", "")
    assert "big_lookup" in error and "made the artifact tool_call_result_1" in error, error
    assert harness.requests("run") == ["tool_call"]
    asked = harness.run(adapter, variant, PHASE="ask", POLICY="ask", TOOL_RISK="mutating")
    assert "UnknownOutcome" in asked.outcome.get("error", ""), asked.outcome
    assert [e["tool"] for e in harness.effects()] == ["big_lookup"]


def test_an_artifact_a_bridge_turns_tool_makes_stops_the_run(harness: Harness) -> None:
    """The bridge's Kedi tool returns a long result, kept as an artifact. The turn replays whole
    on resume and would not make it again, so the turn stops the run before it is recorded."""
    stopped = harness.run("jsonrpc", "bridge_artifact")
    error = stopped.outcome.get("error", "")
    assert "turn made the artifact tool_call_result_1" in error, error
    assert [e["tool"] for e in harness.effects()] == ["big_lookup"]
