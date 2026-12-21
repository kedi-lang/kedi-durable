"""Kedi constructs beyond requests, tools and Python: each one is crash-tested here, or refused
loudly."""

from __future__ import annotations

import pytest
from conftest import Harness


def test_a_code_mode_cell_on_langchain_is_one_tool_call(harness: Harness) -> None:
    """LangChain's code mode runs a cell's tool calls inside the execute_code tool: the cell is
    recorded, and replayed, as one call. A run killed inside it meets the interrupted-tool
    policy, as any tool does."""
    crashed = harness.run("langchain", "codemode", CRASH="fruit")
    assert crashed.returncode == 17, crashed.outcome
    resumed = harness.run("langchain", "codemode", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert [e["tool"] for e in harness.effects()] == ["lookup"]
    assert harness.requests("resume") == ["fruit"]

    killed = harness.run("langchain", "codemode", "r2", CRASH="tool_after_effect")
    assert killed.returncode == 17, killed.outcome
    asked = harness.run("langchain", "codemode", "r2", PHASE="ask", POLICY="ask")
    assert "UnknownOutcome" in asked.outcome.get("error", ""), asked.outcome
    assert "tool execute_code(" in asked.outcome["error"]


def test_a_code_mode_cell_on_pydantic_ai_is_refused(harness: Harness) -> None:
    """Pydantic AI's code mode calls a cell's tools through the agent, each with a new id: they
    cannot be recorded inside the cell yet, so the first call stops the run before it runs."""
    refused = harness.run("pydantic", "codemode")
    error = refused.outcome.get("error", "")
    assert "code mode on Pydantic AI is not durable yet: a cell called lookup" in error, error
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
