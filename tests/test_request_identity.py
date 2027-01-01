"""A recorded answer replays only for the request it answered: written for the same model, with
the same settings. A fallback model that served a request does not change what it was written for.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from conftest import Harness

from kedi_durable.hooks import _request_digest

ADAPTERS = ["pydantic", "langchain"]
MODES = ["direct", "agent"]


@pytest.mark.parametrize("mode", MODES)
def test_a_computed_model_is_recorded_so_a_resume_asks_the_same_model(
    harness: Harness, mode: str
) -> None:
    """``> model:`` is computed, and would give another model on resume. Its value is recorded,
    so the resume asks the model the run started with, and its answer replays. That a request
    written for another model does not replay is pinned by the digest tests below."""
    crashed = harness.run("pydantic", "model_changes", MODE=mode, CRASH="after_a")
    assert crashed.returncode == 17
    resumed = harness.run(
        "pydantic", "model_changes", MODE=mode, PHASE="resume", OPENAI_API_KEY="sk-not-a-real-key"
    )
    assert resumed.outcome.get("result") == "success (no tool calls)", resumed.outcome
    assert resumed.outcome.get("live", 0) <= 1  # only the interrupted Python line


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("mode", MODES)
def test_a_computed_setting_is_recorded_so_a_resume_sends_the_same_request(
    harness: Harness, adapter: str, mode: str
) -> None:
    """A computed ``temperature`` would differ on resume. Its value is recorded, so the request
    is the one the run recorded, and its answer replays."""
    crashed = harness.run(adapter, "setting_changes", MODE=mode, CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "setting_changes", MODE=mode, PHASE="resume")
    assert "error" not in resumed.outcome, resumed.outcome
    assert harness.requests("resume") == ["fruit"]


def test_a_pydantic_request_is_told_by_its_model_and_its_settings() -> None:
    def digest(model: str = "openai:gpt-a", settings: Any = None) -> str:
        payload = {"messages": [], "parameters": {}, "settings": settings}
        return _request_digest(
            SimpleNamespace(adapter="pydantic", mode="direct", payload=payload, model=model)
        )

    same = digest()
    assert digest() == same
    assert digest("openai:gpt-b") != same
    assert digest(settings={"temperature": 0.9}) != same


@pytest.mark.parametrize("mode", MODES)
def test_an_answer_a_fallback_model_gave_replays_for_the_first_models_request(
    harness: Harness, mode: str
) -> None:
    """The first model fails ``hi`` and the fallback answers it. On resume the request goes to the
    first model again, and is answered from the record: both were written for one model."""
    crashed = harness.run("pydantic", "fallback", MODE=mode, CRASH="fruit", FAIL_PRIMARY="hi")
    assert crashed.returncode == 17
    resumed = harness.run("pydantic", "fallback", MODE=mode, PHASE="resume", FAIL_PRIMARY="hi")
    assert resumed.outcome.get("result") == "success (no tool calls) / fig-Oslo-resume", (
        resumed.outcome
    )
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize(
    ("crash", "live"),
    [("between_calls", ["tool_call", "final"]), ("after_tool_checkpoint", ["final"])],
)
def test_a_langchain_run_with_a_fallback_goes_on_with_signed_answers(
    harness: Harness, crash: str, live: list[str]
) -> None:
    """With a fallback, an answer with signed reasoning goes only to the model that wrote it, and
    an object of the process tells which one that was. After a cut the history holds such answers
    of the first attempt: that of the finished turn, and that of the turn the run was cut in."""
    env = {"SIGNED_SPARE": "1"}
    crashed = harness.run("langchain", "base", CRASH=crash, **env)
    assert crashed.returncode == 17
    resumed = harness.run("langchain", "base", PHASE="resume", **env)
    assert resumed.outcome.get("result") == "hi / sunny / 21", resumed.outcome
    assert harness.requests("resume") == live


def _langchain(model: str = "openai/gpt-a", **asked: Any) -> str:
    payload = {"messages": [("human", "hi")], "structured": False, "schema": None}
    payload.update({"settings": {}, "effort": None, **asked})
    return _request_digest(
        SimpleNamespace(adapter="langchain", mode="direct", payload=payload, model=model)
    )


def test_a_langchain_request_is_told_by_its_model_its_settings_and_its_effort() -> None:
    """LangChain shows none of the three in the request, so Kedi hands them over with it. (The
    crash tests above change a setting on LangChain; no second LangChain model runs offline.)"""
    same = _langchain()
    assert _langchain() == same
    assert _langchain("openai/gpt-b") != same
    assert _langchain(effort="high") != same
    assert _langchain(settings={"temperature": 0.9}) != same
    assert _langchain(settings={"stop": []}) == same  # a setting that says nothing


def test_requests_that_spell_none_differently_are_one_request() -> None:
    """A fallback model's Pydantic AI request has ``[]`` where the first model's has ``None``."""

    def digest(parameters: dict[str, Any], settings: Any, model: str = "openai:gpt-a") -> str:
        payload = {"messages": [], "parameters": parameters, "settings": settings}
        return _request_digest(
            SimpleNamespace(adapter="pydantic", mode="agent", payload=payload, model=model)
        )

    first = digest({"instruction_parts": None, "allow_text_output": True}, None)
    assert digest({"instruction_parts": [], "allow_text_output": True}, {}) == first
    assert digest({"instruction_parts": [], "allow_text_output": False}, {}) != first
    assert (
        digest({"instruction_parts": None, "allow_text_output": True}, None, "test:test") != first
    )


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("engine", ["", "0"])
def test_assignments_replay_over_the_values_they_were_made_over(
    harness: Harness, adapter: str, engine: str
) -> None:
    """A loop adds to one variable, and a statement assigns over a model's answer. On resume
    every assignment finds its variable as it found it the first time, with the parallel engine
    (where an answer is a promise) and with the sequential one."""
    env = {"KEDI_PARALLEL": engine} if engine else {}
    crashed = harness.run(adapter, "accumulator", MODE="direct", CRASH="fruit", **env)
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "accumulator", MODE="direct", PHASE="resume", **env)
    assert resumed.outcome.get("result") == "HI / 6 / fig-Oslo-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_writes_two_tool_calls_made_together_never_replay_in_another_order(
    harness: Harness, adapter: str
) -> None:
    """One model response calls a procedure tool twice; both calls append to one list and assign
    one variable. Whichever order they wrote in, a resume writes in that order again."""
    crashed = harness.run(adapter, "two_notes", CRASH="fruit")
    assert crashed.returncode == 17
    order = [row["tool"] for row in harness.events("run", "effect")]
    assert sorted(order) == ["a", "b"]
    resumed = harness.run(adapter, "two_notes", PHASE="resume")
    same_order = f'["{order[0]}","{order[1]}"] / {order[-1]} / fig-Oslo-resume'
    assert resumed.outcome.get("result") == same_order, resumed.outcome
