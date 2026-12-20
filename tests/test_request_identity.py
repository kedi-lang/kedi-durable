"""A recorded answer replays only for the request it answered: written for the same model, with
the same settings. A fallback model that served a request does not change what it was written for.
"""

from __future__ import annotations

import pytest
from conftest import Harness

ADAPTERS = ["pydantic", "langchain"]
MODES = ["direct", "agent"]


@pytest.mark.parametrize("mode", MODES)
def test_a_request_written_for_another_model_is_not_answered_from_the_record(
    harness: Harness, mode: str
) -> None:
    """``> model:`` is computed, and gives another model on resume. The answer the first model
    gave is not replayed for it, and nothing is sent: the run stops."""
    crashed = harness.run("pydantic", "model_changes", MODE=mode, CRASH="after_a")
    assert crashed.returncode == 17
    resumed = harness.run(
        "pydantic", "model_changes", MODE=mode, PHASE="resume", OPENAI_API_KEY="sk-not-a-real-key"
    )
    assert "Divergence" in resumed.outcome.get("error", ""), resumed.outcome
    assert "replayed" not in resumed.outcome


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("mode", MODES)
def test_a_request_with_other_settings_is_not_answered_from_the_record(
    harness: Harness, adapter: str, mode: str
) -> None:
    """A computed ``temperature`` differs on resume. LangChain sets it on the model object, where
    the request does not show it; Kedi hands it over with the request."""
    crashed = harness.run(adapter, "setting_changes", MODE=mode, CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "setting_changes", MODE=mode, PHASE="resume")
    assert "Divergence" in resumed.outcome.get("error", ""), resumed.outcome
    assert harness.requests("resume") == []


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
