"""Crash a real Kedi run at chosen points, resume it, and count what was sent again.

The base program makes three model requests (hi, a tool call, the final typed answer) and one tool
effect. Each test runs it in a subprocess that dies at a crash point, then resumes the same run ID.
"""

from __future__ import annotations

import subprocess
import sys
import time

import pytest
from conftest import HARNESS, Harness

ADAPTERS = ["pydantic", "langchain"]
RESULT = "hi / sunny / 21"


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize(
    ("crash", "live_on_resume", "effects", "warns"),
    [
        ("tool_before_effect", ["final"], 1, True),
        ("tool_after_effect", ["final"], 2, True),
        ("after_tool_checkpoint", ["final"], 1, False),
        ("between_calls", ["tool_call", "final"], 1, False),
    ],
)
def test_a_crashed_run_resumes_sending_only_what_it_had_not_finished(
    harness: Harness, adapter: str, crash: str, live_on_resume: list[str], effects: int, warns: bool
) -> None:
    crashed = harness.run(adapter, "base", CRASH=crash)
    assert crashed.returncode == 17 and not crashed.outcome
    resumed = harness.run(adapter, "base", PHASE="resume")
    assert resumed.outcome.get("result") == RESULT, resumed.outcome
    assert resumed.outcome["resumed"] is True
    assert harness.requests("resume") == live_on_resume
    assert len(harness.effects()) == effects
    assert ("started in an earlier attempt and never finished" in resumed.stderr) is warns


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_finished_run_replays_everything(harness: Harness, adapter: str) -> None:
    first = harness.run(adapter, "base")
    assert first.outcome["result"] == RESULT
    assert first.outcome["hook_left_installed"] is False  # Kedi's hook is detached after a run
    again = harness.run(adapter, "base", PHASE="again")
    assert again.outcome["result"] == RESULT
    assert again.outcome["live"] == 0 and harness.requests("again") == []
    assert len(harness.effects()) == 1


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_direct_mode_requests_are_units_too(harness: Harness, adapter: str) -> None:
    crashed = harness.run(adapter, "plain", MODE="direct", CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "plain", MODE="direct", PHASE="resume")
    assert resumed.outcome.get("result") == "hi / fig-Oslo-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_ask_without_a_terminal_stops_at_an_interrupted_mutating_tool(
    harness: Harness, adapter: str
) -> None:
    env = {"TOOL_RISK": "mutating"}
    harness.run(adapter, "base_allow", CRASH="tool_before_effect", **env)
    asked = harness.run(adapter, "base_allow", PHASE="ask", POLICY="ask", **env)
    assert "UnknownOutcome" in asked.outcome.get("error", ""), asked.outcome
    assert harness.effects() == []
    # The run now records ask; a resume without a policy keeps it.
    kept = harness.run(adapter, "base_allow", PHASE="kept", **env)
    assert "UnknownOutcome" in kept.outcome.get("error", ""), kept.outcome
    rerun = harness.run(adapter, "base_allow", PHASE="rerun", POLICY="rerun", **env)
    assert rerun.outcome.get("result") == RESULT
    assert len(harness.effects()) == 1


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_an_interrupted_read_only_tool_runs_again_even_under_ask(
    harness: Harness, adapter: str
) -> None:
    """P1: Kedi passes the tool's risk, and a read-only tool runs again with an info line."""
    harness.run(adapter, "base", CRASH="tool_before_effect")
    resumed = harness.run(adapter, "base", PHASE="resume", POLICY="ask")
    assert resumed.outcome.get("result") == RESULT, resumed.outcome
    assert "it is read-only, running it again" in resumed.stderr
    assert len(harness.effects()) == 1


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_an_edited_program_stops_a_strict_resume(harness: Harness, adapter: str) -> None:
    harness.run(adapter, "base", CRASH="after_tool_checkpoint")
    edited = harness.run(adapter, "edit", PHASE="edited")
    assert "ProgramChanged" in edited.outcome.get("error", ""), edited.outcome
    assert harness.requests("edited") == []


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_lenient_resume_runs_only_the_changed_requests_live(
    harness: Harness, adapter: str
) -> None:
    harness.run(adapter, "base")
    edited = harness.run(adapter, "edit", PHASE="edited", DIVERGENCE="lenient", GO_BACK="1")
    assert edited.outcome.get("result") == RESULT, edited.outcome
    # "Say hi" is unchanged and replays; the Izmir question and what follows it run live.
    assert harness.requests("edited") == ["tool_call", "final"]
    assert [e["city"] for e in harness.effects()] == ["Ankara", "Izmir"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_comment_above_the_finished_steps_leaves_them_as_they_are(
    harness: Harness, adapter: str
) -> None:
    """A step is named by the text of its statement, not by its place in the file."""
    harness.run(adapter, "base")
    strict = harness.run(adapter, "shifted", PHASE="strict")
    assert "ProgramChanged" in strict.outcome.get("error", "")
    lenient = harness.run(adapter, "shifted", PHASE="lenient", DIVERGENCE="lenient")
    assert lenient.outcome.get("result") == RESULT, lenient.outcome
    assert harness.requests("lenient") == [] and len(harness.effects()) == 1


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_step_above_the_finished_ones_runs_them_again_once_somebody_says_so(
    harness: Harness, adapter: str
) -> None:
    """They know nothing of what it did."""
    harness.run(adapter, "base")
    asked = harness.run(adapter, "inserted", PHASE="asked", DIVERGENCE="lenient")
    assert "--go-back" in asked.outcome.get("error", ""), asked.outcome
    assert harness.requests("asked") == [] and len(harness.effects()) == 1
    agreed = harness.run(adapter, "inserted", PHASE="agreed", DIVERGENCE="lenient", GO_BACK="1")
    assert agreed.outcome.get("result") == RESULT, agreed.outcome
    assert harness.requests("agreed") == ["hi", "tool_call", "final"]
    assert len(harness.effects()) == 2


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_clock_read_by_python_replays_the_value_it_read(harness: Harness, adapter: str) -> None:
    """A prompt reads the clock through Python. The Python unit replays the first attempt's time,
    so the recorded request matches and the run resumes instead of diverging."""
    harness.run(adapter, "clock", MODE="direct", CRASH="fruit")
    resumed = harness.run(adapter, "clock", MODE="direct", PHASE="resume")
    assert resumed.outcome.get("result") == "hi / fig-Oslo-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_request_that_changes_between_attempts_is_a_divergence(
    harness: Harness, adapter: str
) -> None:
    """The prelude runs on every attempt. A prompt that reads a prelude value set from the
    environment differs on resume, and a strict run stops before sending it."""
    harness.run(adapter, "prelude_value", MODE="direct", CRASH="fruit")
    resumed = harness.run(adapter, "prelude_value", MODE="direct", PHASE="resume")
    assert "Divergence" in resumed.outcome.get("error", ""), resumed.outcome
    assert harness.requests("resume") == []


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_two_sites_with_the_same_prompt_keep_their_own_answers(
    harness: Harness, adapter: str
) -> None:
    """x and y send byte-identical requests in parallel. y dies in flight; on resume x keeps its
    recorded answer and only y runs live. A key by request content would hand y x's answer."""
    crashed = harness.run(adapter, "parallel_same", MODE="direct", CRASH="parallel_same_y")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "parallel_same", MODE="direct", PHASE="resume")
    x, y = resumed.outcome["result"].split(" / ")
    assert x.startswith("apple-run-") and y.startswith("apple-resume-"), resumed.outcome
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_loop_iterations_of_one_site_are_numbered(harness: Harness, adapter: str) -> None:
    crashed = harness.run(adapter, "loop", MODE="direct", CRASH="loop_second")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "loop", MODE="direct", PHASE="resume")
    assert resumed.outcome.get("result") == "fig-Oslo-run / fig-Lima-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("mode", ["direct", "agent"])
def test_a_retried_request_does_not_shift_later_keys(
    harness: Harness, adapter: str, mode: str
) -> None:
    """The first Oslo request fails with a retryable 503 and Kedi retries it. The failed attempt
    leaves no record, so it must not use up an occurrence number at that site."""
    crashed = harness.run(adapter, "loop", MODE=mode, CRASH="loop_second", FAIL_ONCE="1")
    assert crashed.returncode == 17 and harness.events("run", "transient")
    resumed = harness.run(adapter, "loop", MODE=mode, PHASE="resume")
    assert resumed.outcome.get("result") == "fig-Oslo-run / fig-Lima-resume", resumed.outcome
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_two_tool_calls_from_one_response_are_keyed_by_their_call_ids(
    harness: Harness, adapter: str
) -> None:
    crashed = harness.run(adapter, "two_tools", CRASH="second_tool")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "two_tools", PHASE="resume")
    assert resumed.outcome.get("result") == "both recorded", resumed.outcome
    ids = [e["id"] for e in harness.effects()]
    assert ids.count(1) == 1, ids  # finished before the crash: replayed, not run again
    assert ids.count(2) == 2, ids  # in flight at the crash: run again, with a warning
    assert 'record({"id": 2, "usage": "a"})' in resumed.stderr


def test_a_second_process_on_a_running_run_fails_fast(harness: Harness) -> None:
    import os

    from conftest import SRC

    env = {**os.environ, "PYTHONPATH": str(SRC), "SLOW": "20", "MODE": "direct", "PHASE": "owner"}
    owner = subprocess.Popen(
        [sys.executable, str(HARNESS), "pydantic", "plain", str(harness.state), "r1"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 60
        while not harness.events("owner", "slow"):
            assert time.monotonic() < deadline and owner.poll() is None
            time.sleep(0.1)
        started = time.monotonic()
        second = harness.run("pydantic", "plain", MODE="direct", PHASE="second")
        assert "RunInUse" in second.outcome.get("error", ""), second.outcome
        assert time.monotonic() - started < 30
        assert harness.requests("second") == []
    finally:
        owner.kill()
        owner.wait()


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_recorded_keys_carry_the_kedi_call_path(harness: Harness, adapter: str) -> None:
    from kedi_durable.store import Journal

    assert harness.run(adapter, "base").outcome["result"] == RESULT
    with Journal(harness.state / "journal.sqlite", fullfsync=False) as journal:
        keys = list(journal.units("r1"))
    requests = [key for key in keys if not key.startswith("python:")]
    assert len(requests) == 4
    for key in requests:
        path = key.split(":", 1)[1]
        assert "raw invoke" in path, key  # the Kedi statement that made the request
    python = [key for key in keys if key.startswith("python:")]
    assert len(python) == 2 and all("python_inline" in key for key in python), python


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("mode", ["direct", "agent"])
def test_a_resume_does_not_reset_the_request_budget(
    harness: Harness, adapter: str, mode: str
) -> None:
    """P1 test 5: with request_limit 2, a, b and c cannot all run. The run dies while b is in
    flight; on resume a is replayed and still counts, b runs live, and c is refused."""
    crashed = harness.run(adapter, "budget", MODE=mode, CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "budget", MODE=mode, PHASE="resume")
    assert "result" not in resumed.outcome, resumed.outcome
    assert (
        "budget" in resumed.outcome.get("error", "").lower()
        or "limit" in resumed.outcome.get("error", "").lower()
    ), resumed.outcome
    assert harness.requests("resume") == ["fruit"]  # b only; c is refused before it is sent


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_a_tool_error_the_model_read_replays_and_the_tool_does_not_run_again(
    harness: Harness, adapter: str
) -> None:
    """The tool raises `LookupError`; the model reads the error and the run goes on. Pydantic AI
    hands the error back as an exception, which a resume used to take for an unfinished call."""
    crashed = harness.run(adapter, "failing_tool", CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, "failing_tool", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert [e["phase"] for e in harness.effects() if e["tool"] == "flaky"] == ["run"]
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
@pytest.mark.parametrize(
    ("variant", "handler", "saved"),
    [("approval_allowed", "approve", "true"), ("approval_denied", "refuse", "false")],
)
def test_an_approval_handlers_decision_replays_and_is_not_asked_again(
    harness: Harness, adapter: str, variant: str, handler: str, saved: str
) -> None:
    """A Python approval handler allows (or denies) the agent's mutating tool call. On resume its
    decision replays: the handler is not asked again, and the tool does not run again."""
    crashed = harness.run(adapter, variant, CRASH="fruit")
    assert crashed.returncode == 17
    resumed = harness.run(adapter, variant, PHASE="resume")
    assert resumed.outcome.get("result") == f"fig-Oslo-resume / report saved: {saved}", (
        resumed.outcome
    )
    effects = [(e["phase"], e["tool"]) for e in harness.effects()]
    assert (("run", handler) in effects) and ("resume", handler) not in effects, effects
    assert ("resume", "file_report") not in effects


SAVED = "fig-Oslo-resume / report saved: true"


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
@pytest.mark.parametrize(
    ("variant", "crash", "handler", "tool", "result"),
    [
        ("approval_allowed", "in_approval", "approve", "file_report", SAVED),
        ("hooked", "in_hook", "prompt_hook", "lookup", "21 / fig-Oslo-resume"),
    ],
)
def test_a_run_killed_inside_a_handler_asks_it_again_even_under_ask(
    harness: Harness, adapter: str, variant: str, crash: str, handler: str, tool: str, result: str
) -> None:
    """An approval handler or a user_prompt_submit hook is Kedi's step, not a tool. A run killed
    inside one resumes under `ask` with no terminal: the handler runs again, and the tool once."""
    crashed = harness.run(adapter, variant, CRASH=crash)
    assert crashed.returncode == 17
    resumed = harness.run(adapter, variant, PHASE="resume", POLICY="ask")
    assert resumed.outcome.get("result") == result, resumed.outcome
    effects = [(e["phase"], e["tool"]) for e in harness.effects()]
    assert ("run", handler) in effects and ("resume", handler) in effects, effects
    assert [e for e in effects if e[1] == tool] == [("resume", tool)], effects


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_hook_results_replay_and_their_handlers_do_not_run_again(
    harness: Harness, adapter: str
) -> None:
    """A user_prompt_submit hook sees every prompt, and a pre_tool_use hook edits the tool's
    arguments. On resume neither runs again, and the replayed call keeps the edit."""
    crashed = harness.run(adapter, "hooked", CRASH="fruit")
    assert crashed.returncode == 17
    first = [(e["tool"], e.get("city")) for e in harness.effects()]
    assert ("lookup", "ANKARA") in first and ("tool_hook", None) in first
    assert ("after_hook", None) in first
    resumed = harness.run(adapter, "hooked", PHASE="resume")
    assert resumed.outcome.get("result") == "21 / fig-Oslo-resume", resumed.outcome
    assert [e for e in harness.effects() if e["phase"] == "resume"] == []
    assert harness.requests("resume") == ["fruit"]


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
@pytest.mark.parametrize(
    ("variant", "result", "resume_requests"),
    [
        ("guarded", "21 / fig-Oslo-resume", ["fruit", "judge"]),
        ("judged_approval", "fig-Oslo-resume / report saved: true", ["fruit"]),
    ],
)
def test_judges_that_guard_or_approve_replay_and_are_not_asked_again(
    harness: Harness, adapter: str, variant: str, result: str, resume_requests: list[str]
) -> None:
    """A judge (asking the program's model) rates a tool call, its result and an output
    (guards), or decides an approval. On resume no judge is asked again: only the unfinished
    request is sent, and the judge of that request's own output."""
    crashed = harness.run(adapter, variant, CRASH="fruit")
    assert crashed.returncode == 17
    assert "judge" in harness.requests("run")
    resumed = harness.run(adapter, variant, PHASE="resume")
    assert resumed.outcome.get("result") == result, resumed.outcome
    assert harness.requests("resume") == resume_requests
    assert [e for e in harness.effects() if e["phase"] == "resume"] == []


@pytest.mark.parametrize("adapter", ["pydantic", "langchain"])
def test_the_attempts_a_real_tool_call_made_count_on_resume(harness: Harness, adapter: str) -> None:
    """A tool call times out once and succeeds on its body retry: two attempts, the whole budget.
    An uninterrupted run stops at the next tool call; so does the resume, since the replayed call
    charges its two attempts."""
    crashed = harness.run(adapter, "attempt_budget", CRASH="fruit")
    assert crashed.returncode == 17
    assert [e["tool"] for e in harness.effects()] == ["retry_once", "retry_once"]
    resumed = harness.run(adapter, "attempt_budget", PHASE="resume")
    assert "tool_attempt" in resumed.outcome.get("error", ""), resumed.outcome
    assert [e for e in harness.effects() if e["phase"] == "resume"] == []
